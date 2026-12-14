package model

import (
	"math"
	"strings"
	"testing"

	"bergamot-go/internal/kernels"
	"bergamot-go/internal/marian"
	"bergamot-go/internal/shortlist"
	"bergamot-go/internal/spm"
)

const (
	testEnDeModel     = "/working_dir/c_90fae79fbe925f18/model_data/ende/model.ende.intgemm.alphas.bin"
	testEnDeVocab     = "/working_dir/c_90fae79fbe925f18/model_data/ende/vocab.ende.spm"
	testEnDeShortlist = "/working_dir/c_90fae79fbe925f18/model_data/ende/lex.50.50.ende.s2t.bin"

	testZhEnModel     = "/working_dir/c_90fae79fbe925f18/model_data/zh-Hans-en/model.zhen.intgemm.alphas.bin"
	testZhEnVocab     = "/working_dir/c_90fae79fbe925f18/model_data/zh-Hans-en/vocab.zhen.spm"
	testZhEnShortlist = "/working_dir/c_90fae79fbe925f18/model_data/zh-Hans-en/lex.50.50.zhen.s2t.bin"
)

// TestDecoderStepBatchMatchesSingle 验证 DecoderStepBatch (M = 4) 与逐假设调用 DecoderStep (M = 1)
// 在输出 logits 与更新后的 SSRU 状态上数值等价。
func TestDecoderStepBatchMatchesSingle(t *testing.T) {
	mf, err := marian.Load(testEnDeModel)
	if err != nil {
		t.Fatalf("marian.Load failed: %v", err)
	}
	m, err := New(mf, kernels.Default)
	if err != nil {
		t.Fatalf("model.New failed: %v", err)
	}
	tok, err := spm.Load(testEnDeVocab)
	if err != nil {
		t.Fatalf("spm.Load failed: %v", err)
	}
	sl, err := shortlist.Load(testEnDeShortlist)
	if err != nil {
		t.Fatalf("shortlist.Load failed: %v", err)
	}

	srcTokens := append(tok.Encode("The quick brown fox jumps over the lazy dog."), tok.EOSID())
	encOut := m.Encode(srcTokens)
	cache := m.PrepareEncoderCache(encOut, len(srcTokens))
	activeIdx := sl.Filter(srcTokens)

	const B = 4
	singleStates := make([]*DecoderState, B)
	batchStates := make([]*DecoderState, B)
	for b := 0; b < B; b++ {
		singleStates[b] = m.NewDecoderState()
		// 构造不同的初始 SSRU 状态以测试各 beam 间互不串扰。
		for li := range singleStates[b].SSRU {
			for j := range singleStates[b].SSRU[li] {
				singleStates[b].SSRU[li][j] = float32((b+1)*((li+j)%7)-3) * 0.05
			}
		}
		batchStates[b] = singleStates[b].Clone()
	}

	prevTokens := []int32{activeIdx[1], activeIdx[2], activeIdx[3], activeIdx[4]}
	sc := m.NewDecoderScratch(len(srcTokens))
	ws := m.AcquireWorkspace()
	defer m.ReleaseWorkspace(ws)

	vocabOut := len(activeIdx)
	batchLogits := m.DecoderStepBatch(batchStates, prevTokens, 1, cache, activeIdx, ws)
	if len(batchLogits) != B*vocabOut {
		t.Fatalf("batchLogits len = %d, want %d", len(batchLogits), B*vocabOut)
	}

	singleLogits := make([]float32, vocabOut)
	var maxLogitDiff, maxStateDiff float64
	for b := 0; b < B; b++ {
		m.DecoderStep(cache, singleStates[b], sc, prevTokens[b], 1, activeIdx, singleLogits)
		row := batchLogits[b*vocabOut : (b+1)*vocabOut]
		for i := 0; i < vocabOut; i++ {
			diff := math.Abs(float64(row[i] - singleLogits[i]))
			if diff > maxLogitDiff {
				maxLogitDiff = diff
			}
		}
		for li := range singleStates[b].SSRU {
			for j := range singleStates[b].SSRU[li] {
				diff := math.Abs(float64(batchStates[b].SSRU[li][j] - singleStates[b].SSRU[li][j]))
				if diff > maxStateDiff {
					maxStateDiff = diff
				}
			}
		}
	}

	t.Logf("Backend=%s B=%d vocabOut=%d maxLogitDiff=%g maxStateDiff=%g",
		m.Backend.Name(), B, vocabOut, maxLogitDiff, maxStateDiff)
	if maxLogitDiff > 1e-4 {
		t.Errorf("maxLogitDiff = %g > 1e-4", maxLogitDiff)
	}
	if maxStateDiff > 1e-5 {
		t.Errorf("maxStateDiff = %g > 1e-5", maxStateDiff)
	}
}

// TestTranslateZhEnBeam4WithNMTNFKC 验证 zh->en 模型在 beam=4 批处理解码与 nmt_nfkc 归一化下的译文质量。
func TestTranslateZhEnBeam4WithNMTNFKC(t *testing.T) {
	mf, err := marian.Load(testZhEnModel)
	if err != nil {
		t.Fatalf("marian.Load failed: %v", err)
	}
	m, err := New(mf, kernels.Default)
	if err != nil {
		t.Fatalf("model.New failed: %v", err)
	}
	tok, err := spm.Load(testZhEnVocab)
	if err != nil {
		t.Fatalf("spm.Load failed: %v", err)
	}
	sl, err := shortlist.Load(testZhEnShortlist)
	if err != nil {
		t.Fatalf("shortlist.Load failed: %v", err)
	}

	tr := NewTranslator(m, tok, sl)
	opts := DefaultTranslateOptions()
	opts.BeamSize = 4

	res := tr.Translate("你好，世界！", opts)
	t.Logf("zh->en beam=4: %q -> %q (score=%.4f)", "你好，世界！", res.Text, res.Score)
	if strings.Contains(res.Text, "／") || strings.Contains(res.Text, "\uFE01") {
		t.Errorf("unexpected garbled fullwidth punctuation in translation: %q", res.Text)
	}
	if !strings.Contains(strings.ToLower(res.Text), "hello") || !strings.Contains(strings.ToLower(res.Text), "world") {
		t.Errorf("unexpected translation for 你好，世界！: %q", res.Text)
	}
}
