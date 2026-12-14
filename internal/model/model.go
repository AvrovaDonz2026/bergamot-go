// Package model 实现 Marian/Bergamot Transformer Encoder + SSRU Decoder 推理引擎。
// 涵盖量化权重打包、Split Sinusoidal 位置编码、sync.Pool Workspace 生命周期管理、
// 贪心解码与批处理 (M = B) Beam Search 解码。
package model

import (
	"fmt"
	"math"
	"sync"

	"github.com/AvrovaDonz2026/bergamot-go/internal/kernels"
	"github.com/AvrovaDonz2026/bergamot-go/internal/marian"
)

const (
	layerNormEps  float32 = 1e-5
	maxPrecompPos int     = 1024
)

func pad64(k int) int {
	return (k + 63) &^ 63
}

// Linear 封装打包后的 INT8 线性投影权重、可选 float32 偏置与静态激活量化乘子 QuantMultA。
type Linear struct {
	W          *kernels.PackedMatrix
	Bias       []float32
	InDim      int
	OutDim     int
	QuantMultA float32 // >0 时使用静态激活量化；==0 时回退动态 per-row 量化
}

// EmbeddingTable 保存词嵌入查找表（支持 int8 量化或 float32 存储），Scale 已预乘 sqrt(DimEmb)。
type EmbeddingTable struct {
	Int8      []int8
	Float     []float32
	Scale     float32 // int8 时为 sqrt(DimEmb) / QuantMult；float32 时为 sqrt(DimEmb)
	VocabSize int
}

// quantScratch 保存 INT8 GEMM 所需的 64 字节对齐激活量化临时缓冲区。
type quantScratch struct {
	qBuf   []int8
	scales []float32
}

func (s *quantScratch) ensure(m, k int) {
	need := m * pad64(k)
	if len(s.qBuf) < need {
		s.qBuf = kernels.Align64Int8(need)
	}
	if len(s.scales) < m {
		s.scales = make([]float32, m)
	}
}

func (l *Linear) forward(backend kernels.Backend, dst, src []float32, m int, sc *quantScratch) {
	sc.ensure(m, l.InDim)
	q := sc.qBuf[:m*pad64(l.InDim)]
	scales := sc.scales[:m]
	backend.QuantizeF32(q, scales, src[:m*l.InDim], m, l.InDim, l.QuantMultA)
	backend.MatMulI8(dst[:m*l.OutDim], q, scales, l.W, l.Bias, m)
}

func (l *Linear) forwardShortlist(backend kernels.Backend, dst, src []float32, activeIdx []int32, m int, sc *quantScratch) {
	sc.ensure(m, l.InDim)
	q := sc.qBuf[:m*pad64(l.InDim)]
	scales := sc.scales[:m]
	backend.QuantizeF32(q, scales, src[:m*l.InDim], m, l.InDim, l.QuantMultA)
	backend.MatMulI8Shortlist(dst[:m*len(activeIdx)], q, scales, l.W, l.Bias, activeIdx, m)
}

// EncoderLayer 保存单层 Post-Norm Transformer 编码器权重（多头自注意力 + FFN）。
type EncoderLayer struct {
	Wq, Wk, Wv, Wo Linear
	SelfLnScale    []float32
	SelfLnBias     []float32

	W1, W2     Linear
	FFNLnScale []float32
	FFNLnBias  []float32
}

// DecoderLayer 保存单层 Marian SSRU + Cross-Attention + FFN 解码器权重。
type DecoderLayer struct {
	RnnW, RnnWf Linear
	RnnLnScale  []float32
	RnnLnBias   []float32

	CtxWq, CtxWk, CtxWv, CtxWo Linear
	CtxLnScale                 []float32
	CtxLnBias                  []float32

	W1, W2     Linear
	FFNLnScale []float32
	FFNLnBias  []float32
}

// Model 是只读、goroutine 安全的 Marian/Bergamot Transformer + SSRU 推理模型。
// 所有可变推理缓冲均通过内置 wsPool (sync.Pool) 按调用隔离借还。
type Model struct {
	EncDepth       int
	DecDepth       int
	DimEmb         int
	DimFFN         int
	Heads          int
	HeadDim        int
	VocabSize      int // 目标词表大小（保留字段用于向后兼容）
	SrcVocabSize   int
	TrgVocabSize   int
	DecCell        string
	FFNActivation  string
	Postprocess    string
	OutputOmitBias bool

	Backend kernels.Backend

	SrcEmb EmbeddingTable
	TrgEmb EmbeddingTable

	// 向后兼容字段（镜像自 TrgEmb / 共享 Wemb）。
	WembInt8  []int8
	WembFloat []float32
	WembScale float32

	OutProj Linear
	PosEnc  []float32 // 预计算的 [maxPrecompPos * DimEmb] Split Sinusoidal 位置编码表

	EncLayers []EncoderLayer
	DecLayers []DecoderLayer

	wsPool sync.Pool
}

// New 将解析后的 marian.ModelFile 权重打包为指定计算后端的 Model 实例。
// 同时兼容全共享词表 (tied-embeddings-all: Wemb) 与分离词表
// (encoder_Wemb、decoder_Wemb 以及可选的独立输出矩阵 decoder_ff_logit_out_W)。
func New(mf *marian.ModelFile, backend kernels.Backend) (*Model, error) {
	if mf == nil {
		return nil, fmt.Errorf("model: nil ModelFile")
	}
	if backend == nil {
		backend = kernels.Default
	}

	cfg := mf.Config
	if cfg.DimEmb <= 0 || cfg.DimFFN <= 0 || cfg.Heads <= 0 {
		return nil, fmt.Errorf("model: invalid dimensions (emb=%d, ffn=%d, heads=%d)",
			cfg.DimEmb, cfg.DimFFN, cfg.Heads)
	}
	if cfg.DimEmb%cfg.Heads != 0 {
		return nil, fmt.Errorf("model: DimEmb (%d) not divisible by Heads (%d)", cfg.DimEmb, cfg.Heads)
	}
	if cfg.EncDepth <= 0 || cfg.DecDepth <= 0 {
		return nil, fmt.Errorf("model: invalid depth (enc=%d, dec=%d)", cfg.EncDepth, cfg.DecDepth)
	}

	dim := cfg.DimEmb
	ffn := cfg.DimFFN

	// 解析 tied vs. untied 词嵌入矩阵与源/目标词表大小。
	var srcEmb, trgEmb EmbeddingTable
	var outWeightName string
	var err error

	if _, hasWemb := mf.Tensors["Wemb"]; hasWemb {
		srcEmb, err = loadEmbedding(mf, "Wemb", dim, cfg.VocabSize)
		if err != nil {
			return nil, fmt.Errorf("model: %w", err)
		}
		trgEmb = srcEmb
		outWeightName = "Wemb"
	} else {
		srcEmb, err = loadEmbedding(mf, "encoder_Wemb", dim, cfg.VocabSize)
		if err != nil {
			return nil, fmt.Errorf("model: %w", err)
		}
		trgEmb, err = loadEmbedding(mf, "decoder_Wemb", dim, cfg.VocabSize)
		if err != nil {
			return nil, fmt.Errorf("model: %w", err)
		}
		if _, hasOutW := mf.Tensors["decoder_ff_logit_out_W"]; hasOutW {
			outWeightName = "decoder_ff_logit_out_W"
		} else {
			// tied-embeddings: true（解码器输入嵌入与输出投影共享 decoder_Wemb）
			outWeightName = "decoder_Wemb"
		}
	}

	if srcEmb.VocabSize <= 0 || trgEmb.VocabSize <= 0 {
		return nil, fmt.Errorf("model: invalid vocab sizes (src=%d, trg=%d)", srcEmb.VocabSize, trgEmb.VocabSize)
	}

	m := &Model{
		EncDepth:       cfg.EncDepth,
		DecDepth:       cfg.DecDepth,
		DimEmb:         dim,
		DimFFN:         ffn,
		Heads:          cfg.Heads,
		HeadDim:        dim / cfg.Heads,
		VocabSize:      trgEmb.VocabSize,
		SrcVocabSize:   srcEmb.VocabSize,
		TrgVocabSize:   trgEmb.VocabSize,
		DecCell:        cfg.DecCell,
		FFNActivation:  cfg.FFNActivation,
		Postprocess:    cfg.Postprocess,
		OutputOmitBias: cfg.OutputOmitBias,
		Backend:        backend,
		SrcEmb:         srcEmb,
		TrgEmb:         trgEmb,
		WembInt8:       trgEmb.Int8,
		WembFloat:      trgEmb.Float,
		WembScale:      trgEmb.Scale,
		EncLayers:      make([]EncoderLayer, cfg.EncDepth),
		DecLayers:      make([]DecoderLayer, cfg.DecDepth),
	}

	outBiasName := ""
	if !cfg.OutputOmitBias {
		if _, hasBias := mf.Tensors["decoder_ff_logit_out_b"]; hasBias {
			outBiasName = "decoder_ff_logit_out_b"
		}
	}

	// 检测输出投影权重是否以转置形态 [DimEmb, TrgVocabSize] 存储而非 [TrgVocabSize, DimEmb]。
	outTransposed := false
	if outT, ok := mf.Tensors[outWeightName]; ok && len(outT.Shape) == 2 {
		if outT.Shape[0] == dim && outT.Shape[1] == m.TrgVocabSize && dim != m.TrgVocabSize {
			outTransposed = true
		}
	}
	m.OutProj, err = packLinear(mf, backend, outWeightName, outBiasName, dim, m.TrgVocabSize, outTransposed)
	if err != nil {
		return nil, fmt.Errorf("model: output projection: %w", err)
	}

	// 编码器层：1..EncDepth
	for i := 0; i < cfg.EncDepth; i++ {
		l := i + 1
		el := &m.EncLayers[i]
		if el.Wq, err = packLinear(mf, backend, fmt.Sprintf("encoder_l%d_self_Wq", l), fmt.Sprintf("encoder_l%d_self_bq", l), dim, dim, false); err != nil {
			return nil, err
		}
		if el.Wk, err = packLinear(mf, backend, fmt.Sprintf("encoder_l%d_self_Wk", l), fmt.Sprintf("encoder_l%d_self_bk", l), dim, dim, false); err != nil {
			return nil, err
		}
		if el.Wv, err = packLinear(mf, backend, fmt.Sprintf("encoder_l%d_self_Wv", l), fmt.Sprintf("encoder_l%d_self_bv", l), dim, dim, false); err != nil {
			return nil, err
		}
		if el.Wo, err = packLinear(mf, backend, fmt.Sprintf("encoder_l%d_self_Wo", l), fmt.Sprintf("encoder_l%d_self_bo", l), dim, dim, false); err != nil {
			return nil, err
		}
		if el.SelfLnScale, err = getFloatTensor(mf, fmt.Sprintf("encoder_l%d_self_Wo_ln_scale", l), dim); err != nil {
			return nil, err
		}
		if el.SelfLnBias, err = getFloatTensor(mf, fmt.Sprintf("encoder_l%d_self_Wo_ln_bias", l), dim); err != nil {
			return nil, err
		}

		if el.W1, err = packLinear(mf, backend, fmt.Sprintf("encoder_l%d_ffn_W1", l), fmt.Sprintf("encoder_l%d_ffn_b1", l), dim, ffn, false); err != nil {
			return nil, err
		}
		if el.W2, err = packLinear(mf, backend, fmt.Sprintf("encoder_l%d_ffn_W2", l), fmt.Sprintf("encoder_l%d_ffn_b2", l), ffn, dim, false); err != nil {
			return nil, err
		}
		if el.FFNLnScale, err = getFloatTensor(mf, fmt.Sprintf("encoder_l%d_ffn_ffn_ln_scale", l), dim); err != nil {
			return nil, err
		}
		if el.FFNLnBias, err = getFloatTensor(mf, fmt.Sprintf("encoder_l%d_ffn_ffn_ln_bias", l), dim); err != nil {
			return nil, err
		}
	}

	// 解码器层：1..DecDepth
	for i := 0; i < cfg.DecDepth; i++ {
		l := i + 1
		dl := &m.DecLayers[i]

		// SSRU
		if dl.RnnW, err = packLinear(mf, backend, fmt.Sprintf("decoder_l%d_rnn_W", l), "", dim, dim, false); err != nil {
			return nil, err
		}
		if dl.RnnWf, err = packLinear(mf, backend, fmt.Sprintf("decoder_l%d_rnn_Wf", l), fmt.Sprintf("decoder_l%d_rnn_bf", l), dim, dim, false); err != nil {
			return nil, err
		}
		if dl.RnnLnScale, err = getFloatTensor(mf, fmt.Sprintf("decoder_l%d_rnn_ffn_ln_scale", l), dim); err != nil {
			return nil, err
		}
		if dl.RnnLnBias, err = getFloatTensor(mf, fmt.Sprintf("decoder_l%d_rnn_ffn_ln_bias", l), dim); err != nil {
			return nil, err
		}

		// Cross-Attention
		if dl.CtxWq, err = packLinear(mf, backend, fmt.Sprintf("decoder_l%d_context_Wq", l), fmt.Sprintf("decoder_l%d_context_bq", l), dim, dim, false); err != nil {
			return nil, err
		}
		if dl.CtxWk, err = packLinear(mf, backend, fmt.Sprintf("decoder_l%d_context_Wk", l), fmt.Sprintf("decoder_l%d_context_bk", l), dim, dim, false); err != nil {
			return nil, err
		}
		if dl.CtxWv, err = packLinear(mf, backend, fmt.Sprintf("decoder_l%d_context_Wv", l), fmt.Sprintf("decoder_l%d_context_bv", l), dim, dim, false); err != nil {
			return nil, err
		}
		if dl.CtxWo, err = packLinear(mf, backend, fmt.Sprintf("decoder_l%d_context_Wo", l), fmt.Sprintf("decoder_l%d_context_bo", l), dim, dim, false); err != nil {
			return nil, err
		}
		if dl.CtxLnScale, err = getFloatTensor(mf, fmt.Sprintf("decoder_l%d_context_Wo_ln_scale", l), dim); err != nil {
			return nil, err
		}
		if dl.CtxLnBias, err = getFloatTensor(mf, fmt.Sprintf("decoder_l%d_context_Wo_ln_bias", l), dim); err != nil {
			return nil, err
		}

		// FFN
		if dl.W1, err = packLinear(mf, backend, fmt.Sprintf("decoder_l%d_ffn_W1", l), fmt.Sprintf("decoder_l%d_ffn_b1", l), dim, ffn, false); err != nil {
			return nil, err
		}
		if dl.W2, err = packLinear(mf, backend, fmt.Sprintf("decoder_l%d_ffn_W2", l), fmt.Sprintf("decoder_l%d_ffn_b2", l), ffn, dim, false); err != nil {
			return nil, err
		}
		if dl.FFNLnScale, err = getFloatTensor(mf, fmt.Sprintf("decoder_l%d_ffn_ffn_ln_scale", l), dim); err != nil {
			return nil, err
		}
		if dl.FFNLnBias, err = getFloatTensor(mf, fmt.Sprintf("decoder_l%d_ffn_ffn_ln_bias", l), dim); err != nil {
			return nil, err
		}
	}

	m.PosEnc = buildSinusoidalPosEnc(maxPrecompPos, dim)
	m.wsPool.New = func() any {
		return m.newWorkspace()
	}
	return m, nil
}

func loadEmbedding(mf *marian.ModelFile, name string, dim, fallbackVocab int) (EmbeddingTable, error) {
	t, ok := mf.Tensors[name]
	if !ok {
		return EmbeddingTable{}, fmt.Errorf("missing tensor %q", name)
	}

	vocab := 0
	if len(t.Shape) >= 2 && t.Shape[0] > 0 {
		vocab = t.Shape[0]
		if t.Shape[1] > 0 && t.Shape[1] != dim {
			return EmbeddingTable{}, fmt.Errorf("tensor %q shape %v incompatible with DimEmb=%d", name, t.Shape, dim)
		}
	} else if len(t.Int8Data) > 0 && len(t.Int8Data)%dim == 0 {
		vocab = len(t.Int8Data) / dim
	} else if len(t.FloatData) > 0 && len(t.FloatData)%dim == 0 {
		vocab = len(t.FloatData) / dim
	} else {
		vocab = fallbackVocab
	}

	if vocab <= 0 {
		return EmbeddingTable{}, fmt.Errorf("tensor %q has invalid vocab size %d", name, vocab)
	}

	embSqrt := float32(math.Sqrt(float64(dim)))
	if len(t.Int8Data) > 0 {
		if len(t.Int8Data) != vocab*dim {
			return EmbeddingTable{}, fmt.Errorf("tensor %q int8 length %d != vocab*dim (%d)", name, len(t.Int8Data), vocab*dim)
		}
		if t.QuantMult == 0 {
			return EmbeddingTable{}, fmt.Errorf("tensor %q has zero QuantMult", name)
		}
		return EmbeddingTable{
			Int8:      t.Int8Data,
			Scale:     embSqrt / t.QuantMult,
			VocabSize: vocab,
		}, nil
	}
	if len(t.FloatData) > 0 {
		if len(t.FloatData) != vocab*dim {
			return EmbeddingTable{}, fmt.Errorf("tensor %q float length %d != vocab*dim (%d)", name, len(t.FloatData), vocab*dim)
		}
		return EmbeddingTable{
			Float:     t.FloatData,
			Scale:     embSqrt,
			VocabSize: vocab,
		}, nil
	}
	return EmbeddingTable{}, fmt.Errorf("tensor %q has no int8 or float data", name)
}

func packLinear(mf *marian.ModelFile, backend kernels.Backend, weightName, biasName string, inDim, outDim int, transposed bool) (Linear, error) {
	wt, ok := mf.Tensors[weightName]
	if !ok {
		return Linear{}, fmt.Errorf("missing tensor %q", weightName)
	}
	if len(wt.Int8Data) != inDim*outDim {
		return Linear{}, fmt.Errorf("tensor %q int8 length %d != %d*%d", weightName, len(wt.Int8Data), inDim, outDim)
	}

	// Backend.PackWeights 约定：
	//   transposed == true  -> 输入为 [K, N] = [inDim, outDim]，打包时转置为 [N, KPadded]
	//   transposed == false -> 输入已是 [N, K] = [outDim, inDim]，按行 64B 对齐填充
	rows, cols := outDim, inDim
	if transposed {
		rows, cols = inDim, outDim
	}
	packed := backend.PackWeights(wt.Int8Data, rows, cols, transposed, wt.QuantMult)

	var bias []float32
	if biasName != "" {
		var err error
		bias, err = getFloatTensor(mf, biasName, outDim)
		if err != nil {
			return Linear{}, err
		}
	}

	return Linear{
		W:          packed,
		Bias:       bias,
		InDim:      inDim,
		OutDim:     outDim,
		QuantMultA: mf.GetQuantMultA(weightName),
	}, nil
}

func getFloatTensor(mf *marian.ModelFile, name string, expectedLen int) ([]float32, error) {
	t, ok := mf.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("missing tensor %q", name)
	}
	if len(t.FloatData) != expectedLen {
		return nil, fmt.Errorf("tensor %q float length %d != %d", name, len(t.FloatData), expectedLen)
	}
	return t.FloatData, nil
}

// buildSinusoidalPosEnc 生成 Marian 专用的 Split Sinusoidal 位置编码（非交错布局）：
//   - 前半段 [0 .. dim/2-1]   存放 sin(pos * invTimescale[i])
//   - 后半段 [dim/2 .. dim-1] 存放 cos(pos * invTimescale[i])
//   - 频率衰减：invTimescale[i] = exp(-i * log(10000) / (dim/2 - 1))
func buildSinusoidalPosEnc(maxPos, dim int) []float32 {
	pe := make([]float32, maxPos*dim)
	half := dim / 2
	invTimescales := make([]float64, half)
	var logInc float64
	if half > 1 {
		logInc = math.Log(10000.0) / float64(half-1)
	}
	for i := 0; i < half; i++ {
		invTimescales[i] = math.Exp(float64(i) * -logInc)
	}
	for pos := 0; pos < maxPos; pos++ {
		p := float64(pos)
		row := pe[pos*dim : (pos+1)*dim]
		for i := 0; i < half; i++ {
			angle := p * invTimescales[i]
			row[i] = float32(math.Sin(angle))
			row[i+half] = float32(math.Cos(angle))
		}
	}
	return pe
}

func (m *Model) addPosEnc(dst []float32, pos int) {
	dim := m.DimEmb
	if pos < maxPrecompPos {
		pe := m.PosEnc[pos*dim : (pos+1)*dim]
		for i := 0; i < dim; i++ {
			dst[i] += pe[i]
		}
		return
	}
	half := dim / 2
	var logInc float64
	if half > 1 {
		logInc = math.Log(10000.0) / float64(half-1)
	}
	p := float64(pos)
	for i := 0; i < half; i++ {
		angle := p * math.Exp(float64(i)*-logInc)
		dst[i] += float32(math.Sin(angle))
		dst[i+half] += float32(math.Cos(angle))
	}
}

func (m *Model) embedFromTable(dst []float32, emb *EmbeddingTable, tok int32, pos int) {
	dim := m.DimEmb
	if tok < 0 || int(tok) >= emb.VocabSize {
		m.embedZero(dst, pos)
		return
	}
	off := int(tok) * dim
	scale := emb.Scale
	if emb.Int8 != nil {
		row := emb.Int8[off : off+dim]
		for i := 0; i < dim; i++ {
			dst[i] = float32(row[i]) * scale
		}
	} else {
		row := emb.Float[off : off+dim]
		for i := 0; i < dim; i++ {
			dst[i] = row[i] * scale
		}
	}
	m.addPosEnc(dst, pos)
}

// embedSrcToken 将缩放后的源语词向量与位置编码相加写入 dst。
func (m *Model) embedSrcToken(dst []float32, tok int32, pos int) {
	m.embedFromTable(dst, &m.SrcEmb, tok, pos)
}

// embedTrgToken 将缩放后的目标语词向量与位置编码相加写入 dst。
func (m *Model) embedTrgToken(dst []float32, tok int32, pos int) {
	m.embedFromTable(dst, &m.TrgEmb, tok, pos)
}

// embedToken 将缩放后的目标语词向量与位置编码相加写入 dst。
func (m *Model) embedToken(dst []float32, tok int32, pos int) {
	m.embedTrgToken(dst, tok, pos)
}

// embedZero 写入全零向量 + 位置 pos 的正弦位置编码（用于 Marian 解码器 step == 0 起始输入）。
func (m *Model) embedZero(dst []float32, pos int) {
	dim := m.DimEmb
	if pos < maxPrecompPos {
		copy(dst[:dim], m.PosEnc[pos*dim:(pos+1)*dim])
		return
	}
	for i := 0; i < dim; i++ {
		dst[i] = 0
	}
	m.addPosEnc(dst, pos)
}

func (m *Model) applyActivation(x []float32) {
	switch m.FFNActivation {
	case "swish":
		for i, v := range x {
			x[i] = v * kernels.FastSigmoidF32(v)
		}
	default:
		kernels.ReLUInPlace(x)
	}
}
