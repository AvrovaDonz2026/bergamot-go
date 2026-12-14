package model

import (
	"os"
	"path/filepath"
	"sync"
	"testing"

	"bergamot-go/internal/kernels"
	"bergamot-go/internal/marian"
	"bergamot-go/internal/shortlist"
	"bergamot-go/internal/spm"
)

const benchEnDeSentence = "The quick brown fox jumps over the lazy dog while translating modern web pages locally on CPU."

func resolveEnDeDir() string {
	candidates := []string{
		"../model_data/ende",
		"../../../model_data/ende",
		"/working_dir/c_90fae79fbe925f18/model_data/ende",
	}
	for _, dir := range candidates {
		if _, err := os.Stat(filepath.Join(dir, "model.ende.intgemm.alphas.bin")); err == nil {
			return dir
		}
	}
	return ""
}

func loadEnDeTranslator(tb testing.TB) *Translator {
	tb.Helper()
	dir := resolveEnDeDir()
	if dir == "" {
		tb.Skip("skipping: model_data/ende not found")
	}

	mf, err := marian.Load(filepath.Join(dir, "model.ende.intgemm.alphas.bin"))
	if err != nil {
		tb.Fatalf("marian.Load failed: %v", err)
	}
	m, err := New(mf, kernels.Default)
	if err != nil {
		tb.Fatalf("model.New failed: %v", err)
	}
	tok, err := spm.Load(filepath.Join(dir, "vocab.ende.spm"))
	if err != nil {
		tb.Fatalf("spm.Load failed: %v", err)
	}
	sl, err := shortlist.Load(filepath.Join(dir, "lex.50.50.ende.s2t.bin"))
	if err != nil {
		tb.Fatalf("shortlist.Load failed: %v", err)
	}
	return NewTranslator(m, tok, sl)
}

// TestTranslateBeam4Concurrent 验证池化 Beam Search 在多 goroutine 并发调用下的结果一致性与内存隔离性。
func TestTranslateBeam4Concurrent(t *testing.T) {
	tr := loadEnDeTranslator(t)
	opts := DefaultTranslateOptions()
	opts.BeamSize = 4

	want := tr.Translate(benchEnDeSentence, opts)
	if want.Text == "" || len(want.DstTokens) == 0 {
		t.Fatal("empty reference translation")
	}

	const workers = 4
	const iters = 3
	var wg sync.WaitGroup
	errs := make(chan string, workers*iters)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < iters; i++ {
				got := tr.Translate(benchEnDeSentence, opts)
				if got.Text != want.Text {
					errs <- "text mismatch: got=" + got.Text + " want=" + want.Text
					return
				}
				if len(got.DstTokens) != len(want.DstTokens) {
					errs <- "token length mismatch"
					return
				}
				for j := range want.DstTokens {
					if got.DstTokens[j] != want.DstTokens[j] {
						errs <- "token mismatch"
						return
					}
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for msg := range errs {
		t.Fatal(msg)
	}
}

// BenchmarkTranslateEnDeGreedy 基准测试 en->de 贪心 (beam=1) 端到端翻译延迟与热路径堆分配。
func BenchmarkTranslateEnDeGreedy(b *testing.B) {
	tr := loadEnDeTranslator(b)
	opts := DefaultTranslateOptions()
	opts.BeamSize = 1

	// 预热 Workspace sync.Pool 缓冲以测量稳态热路径分配。
	warm := tr.Translate(benchEnDeSentence, opts)
	if warm.Text == "" {
		b.Fatal("empty warmup translation")
	}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		res := tr.Translate(benchEnDeSentence, opts)
		if len(res.DstTokens) == 0 {
			b.Fatal("empty translation")
		}
	}
}

// BenchmarkTranslateEnDeBeam4 基准测试 en->de 批处理 Beam Search (beam=4) 端到端翻译延迟与热路径堆分配。
func BenchmarkTranslateEnDeBeam4(b *testing.B) {
	tr := loadEnDeTranslator(b)
	opts := DefaultTranslateOptions()
	opts.BeamSize = 4

	warm := tr.Translate(benchEnDeSentence, opts)
	if warm.Text == "" {
		b.Fatal("empty warmup translation")
	}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		res := tr.Translate(benchEnDeSentence, opts)
		if len(res.DstTokens) == 0 {
			b.Fatal("empty translation")
		}
	}
}
