// Package engine 提供面向生产环境的多语言并发翻译引擎。
//
// 职责划分：
//   - 懒加载并缓存各语种对对应的 *model.Translator（不可变权重 + sync.Pool Workspace）；
//   - 通过 internal/hub 自动完成直连或两跳英语 Pivot 路由（及可选自动下载）；
//   - 通过 internal/splitter 将长文本分句，并借助句级/批级 Worker Pool 实现多核并行推理。
//
// 并发不变量：
//   - Engine 对外全部方法均为 goroutine-safe；
//   - 读取已缓存模型仅需持有 mu.RLock()，模型磁盘加载与网络下载由独立的 loadMu 串行化
//     （Double-Checked Locking），避免冷启动加载阻塞其他已缓存语种的并发推理；
//   - 单句推理在单个 goroutine 内同步执行，通过模型内部 sync.Pool 隔离临时张量缓冲，
//     避免单句内细粒度并发带来的锁竞争与 L1/L2 cache 抖动。
package engine

import (
	"fmt"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"bergamot-go/internal/hub"
	"bergamot-go/internal/kernels"
	"bergamot-go/internal/marian"
	"bergamot-go/internal/model"
	"bergamot-go/internal/shortlist"
	"bergamot-go/internal/splitter"
	"bergamot-go/internal/spm"
)

// Config 定义多语言翻译引擎的运行配置。
type Config struct {
	ModelsDir    string // 本地模型根目录（包含各语种对子目录）
	BackendName  string // 计算后端："auto"、"avx512"、"avx2"、"neon" 或 "generic"
	BeamSize     int    // 解码束宽（<=1 时采用 Greedy 解码）
	UseShortlist bool   // 是否启用词表裁剪（BinaryShortlist）
	AutoDownload bool   // 本地缺失语种对时是否自动从 HuggingFace 镜像下载
	Workers      int    // 并发 Worker goroutine 数量（<=0 默认使用 runtime.NumCPU()）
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
// 可选自动下载以及句级/批级多核 Worker Pool 扇出调度。
type Engine struct {
	cfg     Config
	backend kernels.Backend

	// 锁层级约定：若需同时持有两把锁，必须先获取 loadMu，再获取 mu，严禁反向加锁以防死锁。
	mu          sync.RWMutex                 // 保护 translators 缓存表，高频读路径仅用 RLock
	translators map[string]*model.Translator // key 为规范语种对名（如 "en-de"）或模型路径
	loadMu      sync.Mutex                   // 串行化模型加载/下载，不阻塞已缓存语种的并发读请求
}

// New 根据给定配置创建并初始化 Engine，完成 SIMD 计算后端选择与默认值归一化。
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
		translators: make(map[string]*model.Translator),
	}, nil
}

// Backend 返回当前生效的 SIMD/Generic 矩阵乘计算后端。
func (e *Engine) Backend() kernels.Backend {
	return e.backend
}

// Workers 返回当前配置的并发 Worker 数量。
func (e *Engine) Workers() int {
	return e.cfg.Workers
}

// Translate 将 text 从 srcLang 翻译为 tgtLang。
// 当输入包含多个句子或段落时，自动按句级扇出到 Worker Pool 并行推理；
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
	return e.translateWithRoute(translators, routeNames, text, true, inferStart), nil
}

// TranslateBatch 在同一语种对上并发翻译多条输入文本。
// 外层按文本级分配给 Worker Pool，内层关闭句级并发（parallelSentences=false），
// 避免嵌套扇出导致 goroutine 过度订阅。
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

	results := make([]*Result, len(texts))
	nWorkers := e.cfg.Workers
	if nWorkers > len(texts) {
		nWorkers = len(texts)
	}

	if nWorkers <= 1 {
		for i, t := range texts {
			results[i] = e.translateWithRoute(translators, routeNames, t, false, time.Now())
		}
		return results, nil
	}

	// 使用无锁 atomic.Int64 计数器实现动态负载均衡，消除长短句耗时差异造成的尾部木桶效应。
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(nWorkers)
	for w := 0; w < nWorkers; w++ {
		go func() {
			defer wg.Done()
			for {
				idx := int(next.Add(1) - 1)
				if idx >= len(texts) {
					return
				}
				results[idx] = e.translateWithRoute(translators, routeNames, texts[idx], false, time.Now())
			}
		}()
	}
	wg.Wait()

	return results, nil
}

func (e *Engine) translateWithRoute(translators []*model.Translator, routeNames []string, text string, parallelSentences bool, start time.Time) *Result {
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

	translated := make([]string, len(segments))
	srcCounts := make([]int, len(segments))
	dstCounts := make([]int, len(segments))

	// 每个 Worker 仅写入自身领到的 idx 槽位，切片按索引天然无数据竞争。
	translateSegment := func(segText string) (string, int, int) {
		if strings.TrimSpace(segText) == "" {
			return segText, 0, 0
		}
		cur := segText
		var srcToks, dstToks int
		for i, tr := range translators {
			opts := model.DefaultTranslateOptions()
			opts.BeamSize = e.cfg.BeamSize
			opts.UseShortlist = e.cfg.UseShortlist && tr.Shortlist != nil
			res := tr.Translate(cur, opts)
			cur = res.Text
			if i == 0 {
				srcToks = len(res.SrcTokens)
			}
			if i == len(translators)-1 {
				dstToks = len(res.DstTokens)
			}
		}
		return cur, srcToks, dstToks
	}

	if !parallelSentences || len(segments) == 1 || e.cfg.Workers <= 1 {
		for i, seg := range segments {
			translated[i], srcCounts[i], dstCounts[i] = translateSegment(seg.Text)
		}
	} else {
		nWorkers := e.cfg.Workers
		if nWorkers > len(segments) {
			nWorkers = len(segments)
		}
		var next atomic.Int64
		var wg sync.WaitGroup
		wg.Add(nWorkers)
		for w := 0; w < nWorkers; w++ {
			go func() {
				defer wg.Done()
				for {
					idx := int(next.Add(1) - 1)
					if idx >= len(segments) {
						return
					}
					translated[idx], srcCounts[idx], dstCounts[idx] = translateSegment(segments[idx].Text)
				}
			}()
		}
		wg.Wait()
	}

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
