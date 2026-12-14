// Package engine 提供面向生产环境的多语言并发翻译引擎。
//
// 职责划分：
//   - 懒加载并缓存各语种对对应的 *model.Translator（不可变权重 + sync.Pool Workspace）；
//   - 通过 internal/hub 自动完成直连或两跳英语 Pivot 路由（及可选自动下载）；
//   - 通过 internal/splitter 将长文本分句，并借助常驻无锁 Worker Pool、LPT（最长优先）调度
//     与贪心自动微批（TranslateBatchGreedy）实现高吞吐多核并行推理。
//
// 并发不变量：
//   - Engine 对外全部方法均为 goroutine-safe；
//   - 读取已缓存模型仅需持有 mu.RLock()，模型磁盘加载与网络下载由独立的 loadMu 串行化
//     （Double-Checked Locking），避免冷启动加载阻塞其他已缓存语种的并发推理；
//   - 所有推理任务统一提交至常驻 WorkerPool，避免按请求创建 goroutine 的开销与嵌套扇出死锁。
package engine

import (
	"fmt"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/AvrovaDonz2026/bergamot-go/internal/hub"
	"github.com/AvrovaDonz2026/bergamot-go/internal/kernels"
	"github.com/AvrovaDonz2026/bergamot-go/internal/marian"
	"github.com/AvrovaDonz2026/bergamot-go/internal/model"
	"github.com/AvrovaDonz2026/bergamot-go/internal/shortlist"
	"github.com/AvrovaDonz2026/bergamot-go/internal/splitter"
	"github.com/AvrovaDonz2026/bergamot-go/internal/spm"
)

const defaultBatchSize = 4

// Config 定义多语言翻译引擎的运行配置。
type Config struct {
	ModelsDir    string // 本地模型根目录（包含各语种对子目录）
	BackendName  string // 计算后端："auto"、"avx512"、"avx2"、"neon" 或 "generic"
	BeamSize     int    // 解码束宽（<=1 时采用 Greedy 解码）
	UseShortlist bool   // 是否启用词表裁剪（BinaryShortlist）
	AutoDownload bool   // 本地缺失语种对时是否自动从 HuggingFace 镜像下载
	Workers      int    // 常驻 Worker goroutine 数量（<=0 默认使用 runtime.NumCPU()）
	BatchSize    int    // 单 Worker 贪心微批大小（0 默认 4；1 或负数禁用微批）
}

// Result 封装一次翻译请求的译文、路由路径、统计计数与端到端耗时。
type Result struct {
	Text      string        // 重组后的完整译文
	Route     []string      // 实际经过的模型链路，如 ["zh-Hans-en", "en-de"]
	Sentences int           // 切分后的片段数量
	SrcTokens int           // 首跳源端总 token 数（含 EOS）
	DstTokens int           // 末跳目标端总 token 数
	Latency   time.Duration // 推理阶段耗时（不含冷启动模型加载时间）
}

// Engine 是并发安全的多语言翻译引擎，支持模型懒加载缓存、直连/两跳英语 Pivot 路由、
// 可选自动下载、常驻 Worker Pool、LPT 长度排序调度以及贪心微批推理。
type Engine struct {
	cfg     Config
	backend kernels.Backend
	pool    *WorkerPool

	// 锁层级约定：若需同时持有两把锁，必须先获取 loadMu，再获取 mu，严禁反向加锁以防死锁。
	mu          sync.RWMutex                 // 保护 translators 缓存表，高频读路径仅用 RLock
	translators map[string]*model.Translator // key 为规范语种对名（如 "en-de"）或模型路径
	loadMu      sync.Mutex                   // 串行化模型加载/下载，不阻塞已缓存语种的并发读请求
}

// New 根据给定配置创建并初始化 Engine，完成 SIMD 计算后端选择、默认值归一化与常驻 WorkerPool 启动。
func New(cfg Config) (*Engine, error) {
	if cfg.BeamSize <= 0 {
		cfg.BeamSize = 1
	}
	if cfg.Workers <= 0 {
		cfg.Workers = runtime.NumCPU()
	}
	if cfg.Workers < 1 {
		cfg.Workers = 1
	}
	if cfg.BatchSize == 0 {
		cfg.BatchSize = defaultBatchSize
	} else if cfg.BatchSize < 0 {
		cfg.BatchSize = 1
	}
	if cfg.BackendName == "" {
		cfg.BackendName = "auto"
	}

	var backend kernels.Backend
	if cfg.BackendName == "auto" {
		backend = kernels.Default
	} else {
		var err error
		backend, err = kernels.SelectBackend(cfg.BackendName)
		if err != nil {
			return nil, fmt.Errorf("engine: select backend %q: %w", cfg.BackendName, err)
		}
	}

	return &Engine{
		cfg:         cfg,
		backend:     backend,
		pool:        NewWorkerPool(cfg.Workers),
		translators: make(map[string]*model.Translator),
	}, nil
}

// Close 关闭底层常驻 WorkerPool 并释放后台 worker goroutine。可安全重复调用。
func (e *Engine) Close() {
	if e.pool != nil {
		e.pool.Close()
	}
}

// Backend 返回当前生效的 SIMD/Generic 矩阵乘计算后端。
func (e *Engine) Backend() kernels.Backend {
	return e.backend
}

// Workers 返回当前配置的常驻 Worker 数量。
func (e *Engine) Workers() int {
	return e.cfg.Workers
}

// BatchSize 返回当前生效的微批大小（<=1 表示已禁用微批）。
func (e *Engine) BatchSize() int {
	return e.cfg.BatchSize
}

// Translate 将 text 从 srcLang 翻译为 tgtLang。
// 当输入包含多个句子或段落时，自动按跳采用 LPT 调度与贪心微批提交到常驻 Worker Pool 并行推理；
// 当本地无直连模型时，自动经英语 Pivot（src -> en -> tgt）串联翻译。
func (e *Engine) Translate(srcLang, tgtLang, text string) (*Result, error) {
	start := time.Now()

	src := hub.NormalizeLang(srcLang)
	tgt := hub.NormalizeLang(tgtLang)
	if src == "" || tgt == "" {
		return nil, fmt.Errorf("engine: invalid language pair (%q -> %q)", srcLang, tgtLang)
	}
	if src == tgt || strings.TrimSpace(text) == "" {
		return &Result{
			Text:    text,
			Latency: time.Since(start),
		}, nil
	}

	translators, routeNames, err := e.resolveTranslators(src, tgt)
	if err != nil {
		return nil, err
	}

	inferStart := time.Now()
	return e.translateSingleWithRoute(translators, routeNames, text, inferStart), nil
}

// TranslateBatch 在同一语种对上并发翻译多条输入文本。
// 将所有输入文本的分句展平后统一按跳进行 LPT 长度排序与贪心微批调度，
// 使动态聚合后的短句 HTTP 请求也能充分利用 TranslateBatchGreedy 矩阵乘并行度且无嵌套提交死锁。
func (e *Engine) TranslateBatch(srcLang, tgtLang string, texts []string) ([]*Result, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	if len(texts) == 1 {
		res, err := e.Translate(srcLang, tgtLang, texts[0])
		if err != nil {
			return nil, err
		}
		return []*Result{res}, nil
	}

	src := hub.NormalizeLang(srcLang)
	tgt := hub.NormalizeLang(tgtLang)
	if src == "" || tgt == "" {
		return nil, fmt.Errorf("engine: invalid language pair (%q -> %q)", srcLang, tgtLang)
	}

	if src == tgt {
		results := make([]*Result, len(texts))
		for i, t := range texts {
			results[i] = &Result{Text: t}
		}
		return results, nil
	}

	translators, routeNames, err := e.resolveTranslators(src, tgt)
	if err != nil {
		return nil, err
	}

	inferStart := time.Now()

	segLists := make([][]splitter.Segment, len(texts))
	offsets := make([]int, len(texts))
	totalSegs := 0
	for i, text := range texts {
		offsets[i] = totalSegs
		if strings.TrimSpace(text) == "" {
			continue
		}
		segs := splitter.Split(text)
		segLists[i] = segs
		totalSegs += len(segs)
	}

	if totalSegs == 0 {
		dur := time.Since(inferStart)
		results := make([]*Result, len(texts))
		for i, text := range texts {
			results[i] = &Result{
				Text:    text,
				Route:   routeNames,
				Latency: dur,
			}
		}
		return results, nil
	}

	flatTexts := make([]string, totalSegs)
	for i, segs := range segLists {
		base := offsets[i]
		for j, seg := range segs {
			flatTexts[base+j] = seg.Text
		}
	}

	translated, srcCounts, dstCounts := e.translateSentences(translators, flatTexts)
	dur := time.Since(inferStart)

	results := make([]*Result, len(texts))
	for i, text := range texts {
		segs := segLists[i]
		if len(segs) == 0 {
			results[i] = &Result{
				Text:    text,
				Route:   routeNames,
				Latency: dur,
			}
			continue
		}
		base := offsets[i]
		end := base + len(segs)
		var totalSrc, totalDst int
		for k := base; k < end; k++ {
			totalSrc += srcCounts[k]
			totalDst += dstCounts[k]
		}
		results[i] = &Result{
			Text:      splitter.Join(segs, translated[base:end]),
			Route:     routeNames,
			Sentences: len(segs),
			SrcTokens: totalSrc,
			DstTokens: totalDst,
			Latency:   dur,
		}
	}

	return results, nil
}

func (e *Engine) translateSingleWithRoute(translators []*model.Translator, routeNames []string, text string, start time.Time) *Result {
	if strings.TrimSpace(text) == "" {
		return &Result{
			Text:    text,
			Route:   routeNames,
			Latency: time.Since(start),
		}
	}

	segments := splitter.Split(text)
	if len(segments) == 0 {
		return &Result{
			Text:    text,
			Route:   routeNames,
			Latency: time.Since(start),
		}
	}

	segTexts := make([]string, len(segments))
	for i, seg := range segments {
		segTexts[i] = seg.Text
	}

	translated, srcCounts, dstCounts := e.translateSentences(translators, segTexts)

	var totalSrc, totalDst int
	for i := range segments {
		totalSrc += srcCounts[i]
		totalDst += dstCounts[i]
	}

	return &Result{
		Text:      splitter.Join(segments, translated),
		Route:     routeNames,
		Sentences: len(segments),
		SrcTokens: totalSrc,
		DstTokens: totalDst,
		Latency:   time.Since(start),
	}
}

// translateSentences 按模型跳顺序翻译整批句子，每跳内部独立进行 LPT 长度排序与可选微批调度，
// 并始终将输出还原到原始句子索引顺序。
func (e *Engine) translateSentences(translators []*model.Translator, inputs []string) ([]string, []int, []int) {
	cur := inputs
	var firstSrcCounts []int
	var lastDstCounts []int

	for hop, tr := range translators {
		nextTexts, srcCounts, dstCounts := e.translateHop(tr, cur)
		cur = nextTexts
		if hop == 0 {
			firstSrcCounts = srcCounts
		}
		if hop == len(translators)-1 {
			lastDstCounts = dstCounts
		}
	}

	if firstSrcCounts == nil {
		firstSrcCounts = make([]int, len(inputs))
	}
	if lastDstCounts == nil {
		lastDstCounts = make([]int, len(inputs))
	}
	return cur, firstSrcCounts, lastDstCounts
}

// translateHop 在单个模型跳上执行 LPT（最长句优先）调度与贪心微批并行推理。
func (e *Engine) translateHop(tr *model.Translator, inputs []string) ([]string, []int, []int) {
	n := len(inputs)
	outputs := make([]string, n)
	srcCounts := make([]int, n)
	dstCounts := make([]int, n)

	active := make([]int, 0, n)
	for i, s := range inputs {
		if strings.TrimSpace(s) == "" {
			outputs[i] = s
			continue
		}
		active = append(active, i)
	}

	S := len(active)
	if S == 0 {
		return outputs, srcCounts, dstCounts
	}

	opts := model.DefaultTranslateOptions()
	opts.BeamSize = e.cfg.BeamSize
	opts.UseShortlist = e.cfg.UseShortlist && tr.Shortlist != nil

	if S == 1 {
		idx := active[0]
		res := tr.Translate(inputs[idx], opts)
		outputs[idx] = res.Text
		srcCounts[idx] = len(res.SrcTokens)
		dstCounts[idx] = len(res.DstTokens)
		return outputs, srcCounts, dstCounts
	}

	// LPT（Longest Processing Time First）：按字符长度降序排列（长度相同时按原索引升序），
	// 让最长句最先启动以消除尾部木桶效应，同时使同一微批内的句子长度高度接近以减少 padding 浪费。
	lengths := make([]int, n)
	for _, idx := range active {
		lengths[idx] = utf8.RuneCountInString(inputs[idx])
	}
	sort.Slice(active, func(i, j int) bool {
		li, lj := lengths[active[i]], lengths[active[j]]
		if li != lj {
			return li > lj
		}
		return active[i] < active[j]
	})

	W := e.cfg.Workers
	if W < 1 {
		W = 1
	}

	// 计算自适应微批大小：min(cfg.BatchSize, ceil(S / W))，
	// 既让所有 W 个 Worker 保持满载，又让每个 Worker 通过 TranslateBatchGreedy 摊销权重带宽。
	mbSize := 1
	if opts.BeamSize <= 1 && e.cfg.BatchSize > 1 && S >= 2 {
		ceilDiv := (S + W - 1) / W
		mbSize = e.cfg.BatchSize
		if ceilDiv < mbSize {
			mbSize = ceilDiv
		}
	}

	if mbSize > 1 {
		numChunks := (S + mbSize - 1) / mbSize
		runChunk := func(chunk []int) {
			if len(chunk) == 1 {
				idx := chunk[0]
				res := tr.Translate(inputs[idx], opts)
				outputs[idx] = res.Text
				srcCounts[idx] = len(res.SrcTokens)
				dstCounts[idx] = len(res.DstTokens)
				return
			}
			batchTexts := make([]string, len(chunk))
			for j, idx := range chunk {
				batchTexts[j] = inputs[idx]
			}
			batchRes := tr.TranslateBatchGreedy(batchTexts, opts)
			for j, idx := range chunk {
				if j < len(batchRes) {
					outputs[idx] = batchRes[j].Text
					srcCounts[idx] = len(batchRes[j].SrcTokens)
					dstCounts[idx] = len(batchRes[j].DstTokens)
				}
			}
		}

		if W <= 1 || numChunks == 1 {
			for start := 0; start < S; start += mbSize {
				end := start + mbSize
				if end > S {
					end = S
				}
				runChunk(active[start:end])
			}
			return outputs, srcCounts, dstCounts
		}

		var wg sync.WaitGroup
		wg.Add(numChunks)
		for start := 0; start < S; start += mbSize {
			end := start + mbSize
			if end > S {
				end = S
			}
			chunk := active[start:end]
			task := func() {
				defer wg.Done()
				runChunk(chunk)
			}
			if !e.pool.Submit(task) {
				task()
			}
		}
		wg.Wait()
		return outputs, srcCounts, dstCounts
	}

	// 非微批路径：按 LPT 顺序将单句任务派发至常驻 Worker Pool。
	if W <= 1 {
		for _, idx := range active {
			res := tr.Translate(inputs[idx], opts)
			outputs[idx] = res.Text
			srcCounts[idx] = len(res.SrcTokens)
			dstCounts[idx] = len(res.DstTokens)
		}
		return outputs, srcCounts, dstCounts
	}

	var wg sync.WaitGroup
	wg.Add(S)
	for _, idx := range active {
		origIdx := idx
		task := func() {
			defer wg.Done()
			res := tr.Translate(inputs[origIdx], opts)
			outputs[origIdx] = res.Text
			srcCounts[origIdx] = len(res.SrcTokens)
			dstCounts[origIdx] = len(res.DstTokens)
		}
		if !e.pool.Submit(task) {
			task()
		}
	}
	wg.Wait()
	return outputs, srcCounts, dstCounts
}

func (e *Engine) resolveTranslators(src, tgt string) ([]*model.Translator, []string, error) {
	route, err := hub.ResolveRoute(e.cfg.ModelsDir, src, tgt)
	if err != nil && e.cfg.AutoDownload {
		route, err = e.downloadRoute(src, tgt)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("engine: resolve route %s -> %s: %w", src, tgt, err)
	}
	if len(route) == 0 {
		return nil, nil, fmt.Errorf("engine: empty route for %s -> %s", src, tgt)
	}

	translators := make([]*model.Translator, len(route))
	routeNames := make([]string, len(route))
	for i, pf := range route {
		tr, err := e.getOrLoadTranslator(pf)
		if err != nil {
			return nil, nil, err
		}
		translators[i] = tr
		routeNames[i] = pf.Pair
	}
	return translators, routeNames, nil
}

func (e *Engine) downloadRoute(src, tgt string) ([]*hub.PairFiles, error) {
	e.loadMu.Lock()
	defer e.loadMu.Unlock()

	// 二次检查：防止并发请求重复触发同一语种对的网络下载。
	if route, err := hub.ResolveRoute(e.cfg.ModelsDir, src, tgt); err == nil && len(route) > 0 {
		return route, nil
	}

	// 优先尝试下载直连模型。
	if pf, err := hub.DownloadPair(e.cfg.ModelsDir, src, tgt); err == nil {
		return []*hub.PairFiles{pf}, nil
	}

	// 非英语语种对回退为两跳英语 Pivot：分别补齐 src->en 与 en->tgt。
	if src == "en" || tgt == "en" {
		return nil, fmt.Errorf("failed to download direct pair %s -> %s", src, tgt)
	}

	leg1, err := hub.DiscoverPair(e.cfg.ModelsDir, src, "en")
	if err != nil {
		leg1, err = hub.DownloadPair(e.cfg.ModelsDir, src, "en")
		if err != nil {
			return nil, fmt.Errorf("download pivot leg 1 (%s -> en): %w", src, err)
		}
	}

	leg2, err := hub.DiscoverPair(e.cfg.ModelsDir, "en", tgt)
	if err != nil {
		leg2, err = hub.DownloadPair(e.cfg.ModelsDir, "en", tgt)
		if err != nil {
			return nil, fmt.Errorf("download pivot leg 2 (en -> %s): %w", tgt, err)
		}
	}

	return []*hub.PairFiles{leg1, leg2}, nil
}

func (e *Engine) getOrLoadTranslator(pf *hub.PairFiles) (*model.Translator, error) {
	key := pf.Pair
	if key == "" {
		key = pf.ModelPath
	}

	// 快速路径：仅持读锁查询缓存，零阻塞。
	e.mu.RLock()
	if tr, ok := e.translators[key]; ok {
		e.mu.RUnlock()
		return tr, nil
	}
	e.mu.RUnlock()

	// 慢速路径：通过 loadMu 串行化同一时刻的磁盘读取与权重打包，避免惊群效应。
	e.loadMu.Lock()
	defer e.loadMu.Unlock()

	// Double-Check：获取 loadMu 后复查缓存。
	e.mu.RLock()
	if tr, ok := e.translators[key]; ok {
		e.mu.RUnlock()
		return tr, nil
	}
	e.mu.RUnlock()

	mf, err := marian.Load(pf.ModelPath)
	if err != nil {
		return nil, fmt.Errorf("engine: load model %q: %w", pf.ModelPath, err)
	}

	m, err := model.New(mf, e.backend)
	if err != nil {
		return nil, fmt.Errorf("engine: init model %q: %w", pf.ModelPath, err)
	}

	srcTok, err := spm.Load(pf.SrcVocabPath)
	if err != nil {
		return nil, fmt.Errorf("engine: load src vocab %q: %w", pf.SrcVocabPath, err)
	}

	trgTok := srcTok
	if pf.TrgVocabPath != "" && pf.TrgVocabPath != pf.SrcVocabPath {
		trgTok, err = spm.Load(pf.TrgVocabPath)
		if err != nil {
			return nil, fmt.Errorf("engine: load trg vocab %q: %w", pf.TrgVocabPath, err)
		}
	}

	var sl *shortlist.Shortlist
	if e.cfg.UseShortlist && pf.ShortlistPath != "" {
		sl, err = shortlist.Load(pf.ShortlistPath)
		if err != nil {
			return nil, fmt.Errorf("engine: load shortlist %q: %w", pf.ShortlistPath, err)
		}
	}

	tr := model.NewTranslatorSplit(m, srcTok, trgTok, sl)

	e.mu.Lock()
	e.translators[key] = tr
	e.mu.Unlock()

	return tr, nil
}
