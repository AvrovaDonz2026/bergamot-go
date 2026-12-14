// Command translate 是 bergamot-go 的统一命令行与 HTTP JSON 翻译入口。
//
// 支持三种运行模式：
//  1. HTTP 服务模式（-serve :8080）：暴露 GET /health 与 POST /translate JSON 接口，
//     底层通过 DynamicBatcher + 常驻 WorkerPool 实现并发请求动态聚合、多语种懒加载、英语 Pivot 路由与微批并行。
//  2. 多语言 CLI 模式（-models-dir + -from + -to）：自动发现或按需下载模型，支持单条文本或 stdin 流式翻译。
//  3. 单模型 CLI 模式（-model + -vocab 或 -srcvocab/-trgvocab）：直接加载指定 Marian 权重，适合调试与微基准测试。
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/AvrovaDonz2026/bergamot-go/internal/engine"
	"github.com/AvrovaDonz2026/bergamot-go/internal/hub"
	"github.com/AvrovaDonz2026/bergamot-go/internal/kernels"
	"github.com/AvrovaDonz2026/bergamot-go/internal/marian"
	"github.com/AvrovaDonz2026/bergamot-go/internal/model"
	"github.com/AvrovaDonz2026/bergamot-go/internal/shortlist"
	"github.com/AvrovaDonz2026/bergamot-go/internal/spm"
)

func main() {
	// 单模型直连模式参数
	modelPath := flag.String("model", "", "path to Marian intgemm model .bin file")
	vocabPath := flag.String("vocab", "", "path to shared SentencePiece .spm vocab file")
	srcVocabPath := flag.String("srcvocab", "", "path to source SentencePiece .spm vocab file (split-vocab mode)")
	trgVocabPath := flag.String("trgvocab", "", "path to target SentencePiece .spm vocab file (split-vocab mode)")
	shortlistPath := flag.String("shortlist", "", "path to lexical shortlist .bin file (optional)")
	noShortlist := flag.Bool("no-shortlist", false, "disable lexical shortlist even if available")
	backendName := flag.String("backend", "auto", "GEMM backend: auto, avx512, avx2, neon, generic")
	beamSize := flag.Int("beam", 1, "beam size (1 = greedy)")
	text := flag.String("text", "", "text to translate (reads lines from stdin if omitted)")
	bench := flag.Bool("bench", false, "print load time, latency, and tokens/sec to stderr")

	// 多语言引擎与 HTTP 服务模式参数
	modelsDir := flag.String("models-dir", "", "directory containing language pair models")
	fromLang := flag.String("from", "", "source language code (e.g. en, zh, de, fr)")
	toLang := flag.String("to", "", "target language code (e.g. en, zh, de, fr)")
	autoDownload := flag.Bool("download", false, "auto-download missing model pairs into -models-dir")
	workers := flag.Int("workers", 0, "number of concurrent worker goroutines (<=0 defaults to NumCPU)")
	batchSize := flag.Int("batch-size", 4, "intra-worker greedy micro-batch size (<=1 disables micro-batching)")
	maxBatch := flag.Int("max-batch", 8, "HTTP dynamic batcher max requests per batch")
	batchWait := flag.Duration("batch-wait", 2*time.Millisecond, "HTTP dynamic batcher max wait duration")
	serveAddr := flag.String("serve", "", "listen address for HTTP JSON server (e.g. :8080)")

	flag.Parse()

	effectiveBatchSize := *batchSize
	if effectiveBatchSize <= 1 {
		effectiveBatchSize = 1
	}

	// 模式 1：HTTP JSON 翻译服务
	if *serveAddr != "" {
		dir := *modelsDir
		if dir == "" {
			dir = "models"
		}
		runServer(*serveAddr, engine.Config{
			ModelsDir:    dir,
			BackendName:  *backendName,
			BeamSize:     *beamSize,
			UseShortlist: !*noShortlist,
			AutoDownload: *autoDownload,
			Workers:      *workers,
			BatchSize:    effectiveBatchSize,
		}, *maxBatch, *batchWait)
		return
	}

	// 模式 2：多语言自动路由 CLI
	if *modelPath == "" && (*modelsDir != "" || *fromLang != "" || *toLang != "") {
		if *fromLang == "" || *toLang == "" {
			fmt.Fprintln(os.Stderr, "usage (multi-lang): translate -models-dir <dir> -from <lang> -to <lang> [-download] [-workers N] [-batch-size 4] [-backend auto|avx512|avx2|neon|generic] [-beam 1] [-text \"...\"] [-bench]")
			os.Exit(2)
		}
		dir := *modelsDir
		if dir == "" {
			dir = "models"
		}
		runEngineCLI(engine.Config{
			ModelsDir:    dir,
			BackendName:  *backendName,
			BeamSize:     *beamSize,
			UseShortlist: !*noShortlist,
			AutoDownload: *autoDownload,
			Workers:      *workers,
			BatchSize:    effectiveBatchSize,
		}, *fromLang, *toLang, *text, *bench)
		return
	}

	// 模式 3：单模型直连 CLI（同时兼容联合词表与分离词表）
	srcVocab := *srcVocabPath
	trgVocab := *trgVocabPath
	if srcVocab == "" {
		srcVocab = *vocabPath
	}
	if trgVocab == "" {
		trgVocab = *vocabPath
	}
	if *modelPath == "" || srcVocab == "" || trgVocab == "" {
		fmt.Fprintln(os.Stderr, "usage:")
		fmt.Fprintln(os.Stderr, "  single-model: translate -model <model.bin> (-vocab <vocab.spm> | -srcvocab <src.spm> -trgvocab <trg.spm>) [-shortlist <lex.bin>] [-no-shortlist] [-backend auto|avx512|avx2|neon|generic] [-beam 1] [-text \"...\"] [-bench]")
		fmt.Fprintln(os.Stderr, "  multi-lang:   translate -models-dir <dir> -from <lang> -to <lang> [-download] [-workers N] [-batch-size 4] [-text \"...\"] [-bench]")
		fmt.Fprintln(os.Stderr, "  http server:  translate -serve :8080 -models-dir <dir> [-download] [-workers N] [-batch-size 4] [-max-batch 8] [-batch-wait 2ms] [-backend auto]")
		os.Exit(2)
	}

	runSingleModel(*modelPath, srcVocab, trgVocab, *shortlistPath, *noShortlist, *backendName, *beamSize, *text, *bench)
}

// runSingleModel 直接加载指定的单对模型与词表文件并执行命令行翻译。
func runSingleModel(modelPath, srcVocab, trgVocab, shortlistPath string, noShortlist bool, backendName string, beamSize int, text string, bench bool) {
	var backend kernels.Backend
	if backendName == "" || backendName == "auto" {
		backend = kernels.Default
	} else {
		var err error
		backend, err = kernels.SelectBackend(backendName)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error selecting backend %q: %v\n", backendName, err)
			os.Exit(1)
		}
	}

	loadStart := time.Now()
	mf, err := marian.Load(modelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error loading model %q: %v\n", modelPath, err)
		os.Exit(1)
	}

	m, err := model.New(mf, backend)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error initializing model: %v\n", err)
		os.Exit(1)
	}

	srcTok, err := spm.Load(srcVocab)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error loading src vocab %q: %v\n", srcVocab, err)
		os.Exit(1)
	}

	trgTok := srcTok
	if trgVocab != srcVocab {
		trgTok, err = spm.Load(trgVocab)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error loading trg vocab %q: %v\n", trgVocab, err)
			os.Exit(1)
		}
	}

	var sl *shortlist.Shortlist
	if shortlistPath != "" && !noShortlist {
		sl, err = shortlist.Load(shortlistPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error loading shortlist %q: %v\n", shortlistPath, err)
			os.Exit(1)
		}
	}
	loadDur := time.Since(loadStart)

	tr := model.NewTranslatorSplit(m, srcTok, trgTok, sl)
	opts := model.DefaultTranslateOptions()
	opts.BeamSize = beamSize
	opts.UseShortlist = !noShortlist && sl != nil

	if bench {
		fmt.Fprintf(os.Stderr, "[bench] loaded model (enc=%d dec=%d dim=%d ffn=%d heads=%d src_vocab=%d trg_vocab=%d) backend=%s shortlist=%v in %v\n",
			m.EncDepth, m.DecDepth, m.DimEmb, m.DimFFN, m.Heads, m.SrcVocabSize, m.TrgVocabSize, backend.Name(), opts.UseShortlist, loadDur.Round(time.Millisecond))
	}

	if text != "" {
		start := time.Now()
		res := tr.Translate(text, opts)
		dur := time.Since(start)
		fmt.Println(res.Text)
		if bench {
			tokPerSec := 0.0
			if dur.Seconds() > 0 {
				tokPerSec = float64(len(res.DstTokens)) / dur.Seconds()
			}
			fmt.Fprintf(os.Stderr, "[bench] src_tokens=%d dst_tokens=%d latency=%v throughput=%.2f tok/s score=%.4f\n",
				len(res.SrcTokens), len(res.DstTokens), dur.Round(time.Microsecond), tokPerSec, res.Score)
		}
		return
	}

	// 未指定 -text 时按行流式读取 stdin（单行缓冲上限 4 MiB）。
	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	var totalSrc, totalDst, lines int
	var totalDur time.Duration

	for scanner.Scan() {
		line := scanner.Text()
		if strings.TrimSpace(line) == "" {
			fmt.Println()
			continue
		}
		start := time.Now()
		res := tr.Translate(line, opts)
		dur := time.Since(start)

		fmt.Println(res.Text)
		lines++
		totalSrc += len(res.SrcTokens)
		totalDst += len(res.DstTokens)
		totalDur += dur
	}
	if err := scanner.Err(); err != nil {
		fmt.Fprintf(os.Stderr, "error reading stdin: %v\n", err)
		os.Exit(1)
	}

	if bench && lines > 0 {
		tokPerSec := 0.0
		if totalDur.Seconds() > 0 {
			tokPerSec = float64(totalDst) / totalDur.Seconds()
		}
		fmt.Fprintf(os.Stderr, "[bench] lines=%d src_tokens=%d dst_tokens=%d total_latency=%v throughput=%.2f tok/s\n",
			lines, totalSrc, totalDst, totalDur.Round(time.Microsecond), tokPerSec)
	}
}

// runEngineCLI 使用多语言 engine.Engine 执行自动路由（含两跳 Pivot）与分句并行 CLI 翻译。
func runEngineCLI(cfg engine.Config, fromLang, toLang, text string, bench bool) {
	eng, err := engine.New(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error initializing engine: %v\n", err)
		os.Exit(1)
	}
	defer eng.Close()

	if text != "" {
		res, err := eng.Translate(fromLang, toLang, text)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error translating: %v\n", err)
			os.Exit(1)
		}
		fmt.Println(res.Text)
		if bench {
			tokPerSec := 0.0
			if res.Latency.Seconds() > 0 {
				tokPerSec = float64(res.DstTokens) / res.Latency.Seconds()
			}
			fmt.Fprintf(os.Stderr, "[bench] route=%v sentences=%d src_tokens=%d dst_tokens=%d latency=%v throughput=%.2f tok/s backend=%s workers=%d batch_size=%d\n",
				res.Route, res.Sentences, res.SrcTokens, res.DstTokens, res.Latency.Round(time.Microsecond), tokPerSec, eng.Backend().Name(), eng.Workers(), eng.BatchSize())
		}
		return
	}

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	var totalSrc, totalDst, lines int
	var totalDur time.Duration
	var lastRoute []string

	for scanner.Scan() {
		line := scanner.Text()
		if strings.TrimSpace(line) == "" {
			fmt.Println()
			continue
		}
		res, err := eng.Translate(fromLang, toLang, line)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error translating line %d: %v\n", lines+1, err)
			os.Exit(1)
		}
		fmt.Println(res.Text)
		lines++
		totalSrc += res.SrcTokens
		totalDst += res.DstTokens
		totalDur += res.Latency
		lastRoute = res.Route
	}
	if err := scanner.Err(); err != nil {
		fmt.Fprintf(os.Stderr, "error reading stdin: %v\n", err)
		os.Exit(1)
	}

	if bench && lines > 0 {
		tokPerSec := 0.0
		if totalDur.Seconds() > 0 {
			tokPerSec = float64(totalDst) / totalDur.Seconds()
		}
		fmt.Fprintf(os.Stderr, "[bench] route=%v lines=%d src_tokens=%d dst_tokens=%d total_latency=%v throughput=%.2f tok/s backend=%s workers=%d batch_size=%d\n",
			lastRoute, lines, totalSrc, totalDst, totalDur.Round(time.Microsecond), tokPerSec, eng.Backend().Name(), eng.Workers(), eng.BatchSize())
	}
}

type translateRequest struct {
	From string `json:"from"`
	To   string `json:"to"`
	Text string `json:"text"`
}

type translateResponse struct {
	Text      string   `json:"text"`
	Route     []string `json:"route"`
	Sentences int      `json:"sentences"`
	SrcTokens int      `json:"src_tokens"`
	DstTokens int      `json:"dst_tokens"`
	LatencyMS float64  `json:"latency_ms"`
	TokPerSec float64  `json:"tok_per_sec"`
}

type healthResponse struct {
	Status      string   `json:"status"`
	Backend     string   `json:"backend"`
	Workers     int      `json:"workers"`
	BatchSize   int      `json:"batch_size"`
	MaxBatch    int      `json:"max_batch"`
	BatchWaitMS float64  `json:"batch_wait_ms"`
	ModelsDir   string   `json:"models_dir"`
	LocalPairs  []string `json:"local_pairs,omitempty"`
}

type errorResponse struct {
	Error string `json:"error"`
}

// runServer 启动纯 Go HTTP JSON 翻译服务，经由 DynamicBatcher 动态聚合高并发请求并调度至常驻 WorkerPool。
// 请求体大小限制为 10 MiB，并配置 ReadHeaderTimeout 防止慢速头攻击。
func runServer(addr string, cfg engine.Config, maxBatch int, batchWait time.Duration) {
	eng, err := engine.New(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error initializing engine: %v\n", err)
		os.Exit(1)
	}
	defer eng.Close()

	batcher := engine.NewDynamicBatcher(eng, maxBatch, batchWait)
	defer batcher.Close()

	mux := http.NewServeMux()

	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
			return
		}
		var pairs []string
		if local, err := hub.ListLocalPairs(cfg.ModelsDir); err == nil {
			pairs = make([]string, 0, len(local))
			for _, pf := range local {
				pairs = append(pairs, pf.Pair)
			}
		}
		writeJSON(w, http.StatusOK, healthResponse{
			Status:      "ok",
			Backend:     eng.Backend().Name(),
			Workers:     eng.Workers(),
			BatchSize:   eng.BatchSize(),
			MaxBatch:    batcher.MaxBatch(),
			BatchWaitMS: float64(batcher.BatchWait().Microseconds()) / 1000.0,
			ModelsDir:   cfg.ModelsDir,
			LocalPairs:  pairs,
		})
	})

	mux.HandleFunc("/translate", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
			return
		}
		defer r.Body.Close()

		var req translateRequest
		// 限制单次 HTTP 请求体最大 10 MiB，防止恶意超大负载耗尽内存。
		dec := json.NewDecoder(io.LimitReader(r.Body, 10<<20))
		if err := dec.Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, errorResponse{Error: fmt.Sprintf("invalid JSON: %v", err)})
			return
		}
		if strings.TrimSpace(req.From) == "" || strings.TrimSpace(req.To) == "" {
			writeJSON(w, http.StatusBadRequest, errorResponse{Error: "fields 'from' and 'to' are required"})
			return
		}

		res, err := batcher.Translate(req.From, req.To, req.Text)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, errorResponse{Error: err.Error()})
			return
		}

		latencyMS := float64(res.Latency.Microseconds()) / 1000.0
		tokPerSec := 0.0
		if res.Latency.Seconds() > 0 {
			tokPerSec = float64(res.DstTokens) / res.Latency.Seconds()
		}

		writeJSON(w, http.StatusOK, translateResponse{
			Text:      res.Text,
			Route:     res.Route,
			Sentences: res.Sentences,
			SrcTokens: res.SrcTokens,
			DstTokens: res.DstTokens,
			LatencyMS: latencyMS,
			TokPerSec: tokPerSec,
		})
	})

	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}

	fmt.Fprintf(os.Stderr, "bergamot-go server listening on %s (models_dir=%s, backend=%s, workers=%d, batch_size=%d, max_batch=%d, batch_wait=%v, auto_download=%v)\n",
		addr, cfg.ModelsDir, eng.Backend().Name(), eng.Workers(), eng.BatchSize(), batcher.MaxBatch(), batcher.BatchWait(), cfg.AutoDownload)

	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		fmt.Fprintf(os.Stderr, "server error: %v\n", err)
		os.Exit(1)
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
