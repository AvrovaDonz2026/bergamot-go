package marian

import (
	"math"
	"testing"

	"github.com/AvrovaDonz2026/bergamot-go/internal/testmodel"
)

func TestLoadRealModel(t *testing.T) {
	testModelPath := testmodel.Path(t, "ende/model.ende.intgemm.alphas.bin")
	mf, err := Load(testModelPath)
	if err != nil {
		t.Fatalf("Load(%q) failed: %v", testModelPath, err)
	}

	if got := len(mf.Tensors); got != 253 {
		t.Errorf("tensor count = %d, want 253", got)
	}

	cfg := mf.Config
	if cfg.EncDepth != 6 {
		t.Errorf("EncDepth = %d, want 6", cfg.EncDepth)
	}
	if cfg.DecDepth != 4 {
		t.Errorf("DecDepth = %d, want 4", cfg.DecDepth)
	}
	if cfg.DimEmb != 384 {
		t.Errorf("DimEmb = %d, want 384", cfg.DimEmb)
	}
	if cfg.DimFFN != 1536 {
		t.Errorf("DimFFN = %d, want 1536", cfg.DimFFN)
	}
	if cfg.Heads != 8 {
		t.Errorf("Heads = %d, want 8", cfg.Heads)
	}
	if cfg.VocabSize != 32000 {
		t.Errorf("VocabSize = %d, want 32000", cfg.VocabSize)
	}
	if cfg.DecCell != "ssru" {
		t.Errorf("DecCell = %q, want %q", cfg.DecCell, "ssru")
	}
	if cfg.FFNActivation != "relu" {
		t.Errorf("FFNActivation = %q, want %q", cfg.FFNActivation, "relu")
	}
	if cfg.Postprocess != "dan" {
		t.Errorf("Postprocess = %q, want %q", cfg.Postprocess, "dan")
	}
	if !cfg.TiedEmbeddingsAll {
		t.Errorf("TiedEmbeddingsAll = false, want true")
	}
	if cfg.OutputOmitBias {
		t.Errorf("OutputOmitBias = true, want false")
	}

	// Verify Wemb (0x4101)
	wemb, ok := mf.Tensors["Wemb"]
	if !ok {
		t.Fatalf("missing Wemb tensor")
	}
	if wemb.DType != DTypeIntGemm8 {
		t.Errorf("Wemb DType = 0x%x, want 0x%x", wemb.DType, DTypeIntGemm8)
	}
	if len(wemb.Shape) != 2 || wemb.Shape[0] != 32000 || wemb.Shape[1] != 384 {
		t.Errorf("Wemb Shape = %v, want [32000 384]", wemb.Shape)
	}
	if len(wemb.Int8Data) != 32000*384 {
		t.Errorf("len(Wemb.Int8Data) = %d, want %d", len(wemb.Int8Data), 32000*384)
	}
	if math.Abs(float64(wemb.QuantMult)-99.110748) > 1e-3 {
		t.Errorf("Wemb.QuantMult = %v, want ~99.110748", wemb.QuantMult)
	}

	// Verify Wemb_QuantMultA (quirky 0x4101 with shape [1,1], dataLen=256)
	wembQMA := mf.GetQuantMultA("Wemb")
	if math.Abs(float64(wembQMA)-16.690351) > 1e-3 {
		t.Errorf("GetQuantMultA(Wemb) = %v, want ~16.690351", wembQMA)
	}

	// Verify standard 0x0404 QuantMultA
	wkQMA := mf.GetQuantMultA("decoder_l1_context_Wk")
	if math.Abs(float64(wkQMA)-28.432386) > 1e-3 {
		t.Errorf("GetQuantMultA(decoder_l1_context_Wk) = %v, want ~28.432386", wkQMA)
	}

	// Verify missing QuantMultA returns 0
	if got := mf.GetQuantMultA("does_not_exist"); got != 0 {
		t.Errorf("GetQuantMultA(does_not_exist) = %v, want 0", got)
	}

	// Verify float32 tensor
	logitB, ok := mf.Tensors["decoder_ff_logit_out_b"]
	if !ok {
		t.Fatalf("missing decoder_ff_logit_out_b")
	}
	if logitB.DType != DTypeFloat32 || len(logitB.FloatData) != 32000 {
		t.Errorf("decoder_ff_logit_out_b dtype=0x%x len=%d, want 0x0404 len=32000", logitB.DType, len(logitB.FloatData))
	}

	t.Logf("Loaded Marian model: %d tensors, config=%+v, Wemb.QuantMult=%.6f, Wemb_QuantMultA=%.6f",
		len(mf.Tensors), cfg, wemb.QuantMult, wembQMA)
}
