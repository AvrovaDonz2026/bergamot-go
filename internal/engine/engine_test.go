package engine

import (
	"fmt"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/AvrovaDonz2026/bergamot-go/internal/testmodel"
)

// wordOverlap 计算两段译文的词级重合率（Jaccard），用于验证联合短名单微批译文与单句基线高度语义一致且无错位。
func wordOverlap(a, b string) float64 {
	toSet := func(s string) map[string]struct{} {
		m := make(map[string]struct{})
		for _, tok := range strings.Fields(strings.ToLower(s)) {
			tok = strings.Trim(tok, ".,!?;:\"'()[]")
			if tok != "" {
				m[tok] = struct{}{}
			}
		}
		return m
	}
	sa, sb := toSet(a), toSet(b)
	if len(sa) == 0 && len(sb) == 0 {
		return 1.0
	}
	inter := 0
	for k := range sa {
		if _, ok := sb[k]; ok {
			inter++
		}
	}
	union := len(sa) + len(sb) - inter
	if union == 0 {
		return 0
	}
	return float64(inter) / float64(union)
}

var bench16Sentences = []string{
	"Machine translation on local CPUs enables private, low-latency multilingual workflows without relying on external cloud servers.",
	"Short sentence.",
	"Modern neural network inference engines combine quantized integer matrix multiplication with cache-friendly memory layouts to achieve high throughput.",
	"Hello world!",
	"By sorting sentences from longest to shortest before scheduling, worker threads avoid tail-latency stragglers and pack micro-batches with minimal padding overhead.",
	"Go provides lightweight goroutines and lock-free channel primitives.",
	"When multiple HTTP clients send translation requests concurrently, a dynamic request batcher coalesces requests for the same language pair within a short time window.",
	"The weather is nice today.",
	"Persistent worker pools eliminate per-request goroutine creation overhead and keep CPU caches warm across consecutive inference calls.",
	"Open-source translation models continue to improve in quality and speed.",
	"SentencePiece tokenization converts raw Unicode text into compact subword units that generalize well across rare words and morphological variations.",
	"Thanks for your help.",
	"Lexical shortlists narrow the final vocabulary projection matrix to the most likely target tokens for each source sentence, significantly accelerating decoding.",
	"Please check the documentation.",
	"Two-hop pivoting through English allows translating between language pairs that do not have a direct model trained on parallel corpora.",
	"System performance scales smoothly across multiple processor cores when memory contention and dynamic allocations are carefully minimized.",
}

const multiParagraphEnDoc = "Short intro. " +
	"Machine translation on local CPUs enables private, low-latency multilingual workflows without relying on external cloud servers. " +
	"By sorting sentences from longest to shortest before scheduling, worker threads avoid tail-latency stragglers and pack micro-batches with minimal padding overhead.\n\n" +
	"Hello world! " +
	"Persistent worker pools eliminate per-request goroutine creation overhead and keep CPU caches warm across consecutive inference calls. " +
	"Lexical shortlists narrow the final vocabulary projection matrix to the most likely target tokens for each source sentence."

const multiParagraphZhDoc = "你好世界。" +
	"本地神经网络机器翻译可以在不依赖云端服务器的情况下保护用户隐私并提供极低延迟的多语言体验。" +
	"通过按句子长度降序调度并结合贪心微批推理，多核处理器可以显著提升长文档的整体吞吐量。\n\n" +
	"今天天气很好。" +
	"动态请求批处理器能够将同一语种对的并发请求自动聚合，从而在高并发服务场景下进一步摊销模型权重访存带宽。"

func TestWorkerPool(t *testing.T) {
	pool := NewWorkerPool(4)
	if pool.Workers() != 4 {
		t.Fatalf("Workers() = %d, want 4", pool.Workers())
	}

	const nTasks = 64
	var completed atomic.Int64
	var wg sync.WaitGroup
	wg.Add(nTasks)
	for i := 0; i < nTasks; i++ {
		if !pool.Submit(func() {
			defer wg.Done()
			completed.Add(1)
		}) {
			t.Fatalf("Submit(%d) returned false before Close", i)
		}
	}
	wg.Wait()

	if got := completed.Load(); got != nTasks {
		t.Fatalf("completed = %d, want %d", got, nTasks)
	}

	// Close 应幂等且关闭后 Submit 返回 false。
	pool.Close()
	pool.Close()
	if pool.Submit(func() {}) {
		t.Fatal("Submit returned true after Close")
	}
}

func TestEngineEnDeMultiParagraphMicroBatch(t *testing.T) {
	modelsDir := testmodel.Path(t, "")

	seqEng, err := New(Config{
		ModelsDir:    modelsDir,
		BackendName:  "auto",
		BeamSize:     1,
		UseShortlist: true,
		Workers:      1,
		BatchSize:    1,
	})
	if err != nil {
		t.Fatalf("New(seq) failed: %v", err)
	}
	defer seqEng.Close()

	lptOnlyEng, err := New(Config{
		ModelsDir:    modelsDir,
		BackendName:  "auto",
		BeamSize:     1,
		UseShortlist: true,
		Workers:      runtime.NumCPU(),
		BatchSize:    1,
	})
	if err != nil {
		t.Fatalf("New(lptOnly) failed: %v", err)
	}
	defer lptOnlyEng.Close()

	microBatchEng, err := New(Config{
		ModelsDir:    modelsDir,
		BackendName:  "auto",
		BeamSize:     1,
		UseShortlist: true,
		Workers:      runtime.NumCPU(),
		BatchSize:    4,
	})
	if err != nil {
		t.Fatalf("New(microBatch) failed: %v", err)
	}
	defer microBatchEng.Close()

	want, err := seqEng.Translate("en", "de", multiParagraphEnDoc)
	if err != nil {
		t.Fatalf("seqEng.Translate(en->de) failed: %v", err)
	}
	gotLPT, err := lptOnlyEng.Translate("en", "de", multiParagraphEnDoc)
	if err != nil {
		t.Fatalf("lptOnlyEng.Translate(en->de) failed: %v", err)
	}
	gotMB, err := microBatchEng.Translate("en", "de", multiParagraphEnDoc)
	if err != nil {
		t.Fatalf("microBatchEng.Translate(en->de) failed: %v", err)
	}

	// LPT 多核单句路径应与顺序基线逐字符完全一致（验证顺序还原无错位）。
	if gotLPT.Text != want.Text {
		t.Fatalf("en->de LPT output differs from sequential baseline:\ngot:  %q\nwant: %q", gotLPT.Text, want.Text)
	}

	// LPT + 联合短名单微批路径应保留全部段落与句序，并与基线高度一致。
	if gotMB.Text == "" || gotMB.Sentences != want.Sentences || gotMB.SrcTokens != want.SrcTokens || gotMB.DstTokens == 0 {
		t.Fatalf("unexpected micro-batch result: got=%+v want=%+v", gotMB, want)
	}
	if len(gotMB.Route) != 1 {
		t.Fatalf("expected direct 1-hop route for en->de, got %v", gotMB.Route)
	}

	gotParas := strings.Split(gotMB.Text, "\n\n")
	wantParas := strings.Split(want.Text, "\n\n")
	if len(gotParas) != len(wantParas) {
		t.Fatalf("paragraph count mismatch: got %d, want %d", len(gotParas), len(wantParas))
	}
	for i := range wantParas {
		ov := wordOverlap(gotParas[i], wantParas[i])
		if ov < 0.55 {
			t.Errorf("en->de paragraph %d overlap too low (%.2f):\ngot:  %q\nwant: %q", i, ov, gotParas[i], wantParas[i])
		}
	}

	t.Logf("en->de seq (%d sents, %d dst tok, %v): %s", want.Sentences, want.DstTokens, want.Latency, want.Text)
	t.Logf("en->de mb4 (%d sents, %d dst tok, %v, overlap=%.2f): %s",
		gotMB.Sentences, gotMB.DstTokens, gotMB.Latency, wordOverlap(gotMB.Text, want.Text), gotMB.Text)
}

func TestEngineZhDePivotMicroBatch(t *testing.T) {
	modelsDir := testmodel.Path(t, "")

	seqEng, err := New(Config{
		ModelsDir:    modelsDir,
		BackendName:  "auto",
		BeamSize:     1,
		UseShortlist: true,
		Workers:      1,
		BatchSize:    1,
	})
	if err != nil {
		t.Fatalf("New(seq) failed: %v", err)
	}
	defer seqEng.Close()

	lptOnlyEng, err := New(Config{
		ModelsDir:    modelsDir,
		BackendName:  "auto",
		BeamSize:     1,
		UseShortlist: true,
		Workers:      runtime.NumCPU(),
		BatchSize:    1,
	})
	if err != nil {
		t.Fatalf("New(lptOnly) failed: %v", err)
	}
	defer lptOnlyEng.Close()

	microBatchEng, err := New(Config{
		ModelsDir:    modelsDir,
		BackendName:  "auto",
		BeamSize:     1,
		UseShortlist: true,
		Workers:      runtime.NumCPU(),
		BatchSize:    4,
	})
	if err != nil {
		t.Fatalf("New(microBatch) failed: %v", err)
	}
	defer microBatchEng.Close()

	want, err := seqEng.Translate("zh", "de", multiParagraphZhDoc)
	if err != nil {
		t.Fatalf("seqEng.Translate(zh->de) failed: %v", err)
	}
	gotLPT, err := lptOnlyEng.Translate("zh", "de", multiParagraphZhDoc)
	if err != nil {
		t.Fatalf("lptOnlyEng.Translate(zh->de) failed: %v", err)
	}
	gotMB, err := microBatchEng.Translate("zh", "de", multiParagraphZhDoc)
	if err != nil {
		t.Fatalf("microBatchEng.Translate(zh->de) failed: %v", err)
	}

	if gotLPT.Text != want.Text {
		t.Fatalf("zh->de pivot LPT output differs from sequential baseline:\ngot:  %q\nwant: %q", gotLPT.Text, want.Text)
	}
	if len(gotMB.Route) != 2 {
		t.Fatalf("expected 2-hop pivot route for zh->de, got %v", gotMB.Route)
	}
	if gotMB.Text == "" || gotMB.Sentences != want.Sentences || gotMB.SrcTokens != want.SrcTokens || gotMB.DstTokens == 0 {
		t.Fatalf("unexpected pivot micro-batch result: got=%+v want=%+v", gotMB, want)
	}

	gotParas := strings.Split(gotMB.Text, "\n\n")
	wantParas := strings.Split(want.Text, "\n\n")
	if len(gotParas) != len(wantParas) {
		t.Fatalf("pivot paragraph count mismatch: got %d, want %d", len(gotParas), len(wantParas))
	}
	for i := range wantParas {
		ov := wordOverlap(gotParas[i], wantParas[i])
		if ov < 0.50 {
			t.Errorf("zh->de pivot paragraph %d overlap too low (%.2f):\ngot:  %q\nwant: %q", i, ov, gotParas[i], wantParas[i])
		}
	}

	t.Logf("zh->de pivot route=%v seq (%d dst tok, %v): %s", want.Route, want.DstTokens, want.Latency, want.Text)
	t.Logf("zh->de pivot route=%v mb4 (%d dst tok, %v, overlap=%.2f): %s",
		gotMB.Route, gotMB.DstTokens, gotMB.Latency, wordOverlap(gotMB.Text, want.Text), gotMB.Text)
}

func TestDynamicBatcherConcurrent16(t *testing.T) {
	modelsDir := testmodel.Path(t, "")

	eng, err := New(Config{
		ModelsDir:    modelsDir,
		BackendName:  "auto",
		BeamSize:     1,
		UseShortlist: true,
		Workers:      runtime.NumCPU(),
		BatchSize:    4,
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	defer eng.Close()

	// 先逐句算出单句参考译文并完成模型预热。
	expected := make([]string, len(bench16Sentences))
	for i, s := range bench16Sentences {
		res, err := eng.Translate("en", "de", s)
		if err != nil {
			t.Fatalf("reference Translate(%d) failed: %v", i, err)
		}
		if res.Text == "" {
			t.Fatalf("reference Translate(%d) returned empty text", i)
		}
		expected[i] = res.Text
	}

	batcher := NewDynamicBatcher(eng, 8, 2*time.Millisecond)
	defer batcher.Close()

	const nConc = 16
	results := make([]*Result, nConc)
	errs := make([]error, nConc)

	startBarrier := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(nConc)
	for i := 0; i < nConc; i++ {
		idx := i
		go func() {
			defer wg.Done()
			<-startBarrier
			results[idx], errs[idx] = batcher.Translate("en", "de", bench16Sentences[idx])
		}()
	}

	t0 := time.Now()
	close(startBarrier)
	wg.Wait()
	elapsed := time.Since(t0)

	var totalDst int
	exactMatches := 0
	for i := 0; i < nConc; i++ {
		if errs[i] != nil {
			t.Fatalf("goroutine %d failed: %v", i, errs[i])
		}
		if results[i] == nil || results[i].Text == "" {
			t.Fatalf("goroutine %d returned empty result", i)
		}
		if results[i].Text == expected[i] {
			exactMatches++
		} else {
			ov := wordOverlap(results[i].Text, expected[i])
			if ov < 0.50 {
				t.Errorf("goroutine %d translation mismatch (overlap=%.2f):\ngot:  %q\nwant: %q",
					i, ov, results[i].Text, expected[i])
			}
		}
		totalDst += results[i].DstTokens
	}

	tokPerSec := float64(totalDst) / elapsed.Seconds()
	t.Logf("DynamicBatcher 16 concurrent requests: exact=%d/%d total_dst_tokens=%d elapsed=%v throughput=%.2f tok/s",
		exactMatches, nConc, totalDst, elapsed.Round(time.Microsecond), tokPerSec)
}

func BenchmarkDocument16Sentences(b *testing.B) {
	modelsDir := testmodel.Path(b, "")
	doc := strings.Join(bench16Sentences, " ")
	numCPU := runtime.NumCPU()

	configs := []struct {
		name      string
		workers   int
		batchSize int
	}{
		{name: "workers=1_batchSize=1", workers: 1, batchSize: 1},
		{name: "workers=2_batchSize=1", workers: 2, batchSize: 1},
		{name: "workers=2_batchSize=2", workers: 2, batchSize: 2},
		{name: "workers=2_batchSize=4", workers: 2, batchSize: 4},
		{name: "workers=2_batchSize=8", workers: 2, batchSize: 8},
		{name: fmt.Sprintf("workers=%d_batchSize=1", numCPU), workers: numCPU, batchSize: 1},
		{name: fmt.Sprintf("workers=%d_batchSize=2", numCPU), workers: numCPU, batchSize: 2},
		{name: fmt.Sprintf("workers=%d_batchSize=4", numCPU), workers: numCPU, batchSize: 4},
		{name: fmt.Sprintf("workers=%d_batchSize=8", numCPU), workers: numCPU, batchSize: 8},
	}

	for _, tc := range configs {
		b.Run(tc.name, func(b *testing.B) {
			eng, err := New(Config{
				ModelsDir:    modelsDir,
				BackendName:  "auto",
				BeamSize:     1,
				UseShortlist: true,
				Workers:      tc.workers,
				BatchSize:    tc.batchSize,
			})
			if err != nil {
				b.Fatalf("New failed: %v", err)
			}
			defer eng.Close()

			// 预热模型加载与 Workspace 池。
			warm, err := eng.Translate("en", "de", doc)
			if err != nil {
				b.Fatalf("warmup Translate failed: %v", err)
			}
			if warm.Text == "" || warm.DstTokens == 0 {
				b.Fatalf("unexpected warmup result: %+v", warm)
			}

			var totalDstTokens int64
			var totalSentences int64

			b.ResetTimer()
			start := time.Now()
			for i := 0; i < b.N; i++ {
				res, err := eng.Translate("en", "de", doc)
				if err != nil {
					b.Fatalf("Translate failed: %v", err)
				}
				totalDstTokens += int64(res.DstTokens)
				totalSentences += int64(res.Sentences)
			}
			elapsed := time.Since(start)
			b.StopTimer()

			if elapsed.Seconds() > 0 {
				b.ReportMetric(float64(totalDstTokens)/elapsed.Seconds(), "tok/s")
				b.ReportMetric(float64(totalSentences)/elapsed.Seconds(), "sent/s")
			}
		})
	}
}
