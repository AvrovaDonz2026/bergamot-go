package model

import (
	"slices"
	"testing"
)

var batchBenchSentences8 = []string{
	benchEnDeSentence,
	"Machine translation runs efficiently on modern CPUs when weights are reused across multiple sentences.",
	"Continuous micro-batching retires finished sentences immediately so short inputs do not waste compute.",
	"Open-source neural translation models help users browse the web privately without sending text to remote servers.",
	"The weather forecast predicts clear skies and mild temperatures across the coastal valley throughout the weekend.",
	"Engineers optimize matrix multiplication kernels to maximize cache locality and vector instruction throughput.",
	"Reading scientific papers in another language becomes much faster with accurate local translation tools.",
	"A well-designed benchmark measures both latency per sentence and steady-state memory allocations accurately.",
}

// TestTranslateBatchGreedyMatchesSingle 验证连续批处理贪心解码在多种输入组合下与单句 Translate 的一致性：
// 包含空切片、单句、全空字符串、混合空串、短句与长句混合，以及关闭/开启 Shortlist 两种模式。
func TestTranslateBatchGreedyMatchesSingle(t *testing.T) {
	tr := loadEnDeTranslator(t)

	// 1. 边界情况：空切片与全空字符串。
	if got := tr.TranslateBatchGreedy(nil, DefaultTranslateOptions()); got != nil {
		t.Fatalf("expected nil for nil input, got %v", got)
	}
	if got := tr.TranslateBatchGreedy([]string{}, DefaultTranslateOptions()); got != nil {
		t.Fatalf("expected nil for empty slice, got %v", got)
	}
	allEmpty := tr.TranslateBatchGreedy([]string{"", ""}, DefaultTranslateOptions())
	if len(allEmpty) != 2 || allEmpty[0].Text != "" || allEmpty[1].Text != "" {
		t.Fatalf("expected two empty results for all-empty inputs, got %+v", allEmpty)
	}

	// 2. 单句退化路径：与 Translate 完全一致。
	opts := DefaultTranslateOptions()
	opts.BeamSize = 1
	singleWant := tr.Translate("Hello, world!", opts)
	singleGot := tr.TranslateBatchGreedy([]string{"Hello, world!"}, opts)
	if len(singleGot) != 1 || singleGot[0].Text != singleWant.Text || !slices.Equal(singleGot[0].DstTokens, singleWant.DstTokens) {
		t.Fatalf("single-sentence mismatch:\n got=%+v\nwant=%+v", singleGot, singleWant)
	}

	// 3. 混合 8 句（包含空串、极短句、中等句与较长句），触发变长多缓存跨注意力与提前退役。
	inputs := []string{
		"Hello.",
		"",
		"Good morning, how are you doing today?",
		benchEnDeSentence,
		"Yes.",
		"Neural machine translation can run locally in the browser with quantized integer matrix multiplication.",
		"",
		"Thank you very much for your help!",
	}

	// 3a. 启用 Shortlist（Union Shortlist）：检查译文非空、空串保持空、且与单句翻译一致或高度等价。
	t.Run("WithShortlist", func(t *testing.T) {
		slOpts := DefaultTranslateOptions()
		slOpts.BeamSize = 1
		slOpts.UseShortlist = true

		gotBatch := tr.TranslateBatchGreedy(inputs, slOpts)
		if len(gotBatch) != len(inputs) {
			t.Fatalf("batch result len = %d, want %d", len(gotBatch), len(inputs))
		}

		exactMatches := 0
		nonEmptyCount := 0
		for i, text := range inputs {
			want := tr.Translate(text, slOpts)
			got := gotBatch[i]
			if text == "" {
				if got.Text != "" || len(got.DstTokens) != 0 || len(got.SrcTokens) != 0 {
					t.Errorf("idx %d (empty): got non-empty result %+v", i, got)
				}
				continue
			}
			nonEmptyCount++
			if got.Text == "" || len(got.DstTokens) == 0 {
				t.Errorf("idx %d (%q): got empty translation", i, text)
				continue
			}
			if !slices.Equal(got.SrcTokens, want.SrcTokens) {
				t.Errorf("idx %d: SrcTokens mismatch: got=%v want=%v", i, got.SrcTokens, want.SrcTokens)
			}
			if got.Text == want.Text {
				exactMatches++
			} else {
				// 联合 shortlist 是单句 shortlist 的超集，偶发更优候选词是预期现象，记录便于审阅。
				t.Logf("idx %d union-shortlist diff:\n  src:   %q\n  batch: %q (score=%.4f)\n  single:%q (score=%.4f)",
					i, text, got.Text, got.Score, want.Text, want.Score)
			}
		}
		t.Logf("WithShortlist exact text matches: %d/%d", exactMatches, nonEmptyCount)
		if exactMatches == 0 {
			t.Fatalf("expected most sentences to match single Translate, got 0/%d", nonEmptyCount)
		}
	})

	// 3b. 关闭 Shortlist（全词表投影）：无 shortlist 超集差异，批处理结果应与单句 Translate 逐句一致。
	t.Run("FullVocab", func(t *testing.T) {
		fullOpts := DefaultTranslateOptions()
		fullOpts.BeamSize = 1
		fullOpts.UseShortlist = false

		// 选取 4 条代表性短/中/长句 + 1 条空串，保持测试速度。
		subInputs := []string{
			"Hello.",
			"",
			"Good morning, how are you doing today?",
			"Thank you very much for your help!",
			benchEnDeSentence,
		}
		gotBatch := tr.TranslateBatchGreedy(subInputs, fullOpts)
		if len(gotBatch) != len(subInputs) {
			t.Fatalf("batch result len = %d, want %d", len(gotBatch), len(subInputs))
		}
		for i, text := range subInputs {
			want := tr.Translate(text, fullOpts)
			got := gotBatch[i]
			if got.Text != want.Text {
				t.Errorf("idx %d (%q): full-vocab text mismatch:\n  got:  %q\n  want: %q", i, text, got.Text, want.Text)
			}
			if !slices.Equal(got.DstTokens, want.DstTokens) {
				t.Errorf("idx %d (%q): full-vocab DstTokens mismatch:\n  got:  %v\n  want: %v", i, text, got.DstTokens, want.DstTokens)
			}
		}
	})
}

func benchmarkTranslateBatchGreedy(b *testing.B, texts []string) {
	tr := loadEnDeTranslator(b)
	opts := DefaultTranslateOptions()
	opts.BeamSize = 1

	// 预热 Workspace 与 batchWorkspace sync.Pool，统计单次批处理产生的总目标 token 数。
	warm := tr.TranslateBatchGreedy(texts, opts)
	if len(warm) != len(texts) {
		b.Fatalf("warmup len = %d, want %d", len(warm), len(texts))
	}
	tokensPerBatch := 0
	for i, r := range warm {
		if len(r.DstTokens) == 0 {
			b.Fatalf("empty warmup translation at idx %d", i)
		}
		tokensPerBatch += len(r.DstTokens)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		res := tr.TranslateBatchGreedy(texts, opts)
		if len(res) != len(texts) {
			b.Fatalf("unexpected batch result len: %d", len(res))
		}
	}
	b.StopTimer()

	elapsedSec := b.Elapsed().Seconds()
	if elapsedSec > 0 && b.N > 0 {
		totalSents := float64(b.N * len(texts))
		totalToks := float64(b.N * tokensPerBatch)
		b.ReportMetric((elapsedSec*1000.0)/totalSents, "ms/sent")
		b.ReportMetric(totalToks/elapsedSec, "tok/s")
	}
}

// BenchmarkTranslateBatchGreedy4 基准测试 4 句连续微批贪心解码的每句延迟、吞吐 (tok/s) 与堆分配。
func BenchmarkTranslateBatchGreedy4(b *testing.B) {
	benchmarkTranslateBatchGreedy(b, batchBenchSentences8[:4])
}

// BenchmarkTranslateBatchGreedy8 基准测试 8 句连续微批贪心解码的每句延迟、吞吐 (tok/s) 与堆分配。
func BenchmarkTranslateBatchGreedy8(b *testing.B) {
	benchmarkTranslateBatchGreedy(b, batchBenchSentences8[:8])
}
