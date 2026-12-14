package model

import (
	"math"

	"bergamot-go/internal/kernels"
)

// EncoderCache 保存每个解码层预先投影好的跨注意力 K/V 矩阵（每句仅计算一次）。
type EncoderCache struct {
	SrcLen int
	K      [][]float32 // [DecDepth][SrcLen * DimEmb]
	V      [][]float32 // [DecDepth][SrcLen * DimEmb]
}

// PrepareEncoderCache 将编码器输出一次性投影为各解码层的跨注意力 K 与 V。
func (m *Model) PrepareEncoderCache(encOut []float32, srcLen int) *EncoderCache {
	d := m.DimEmb
	cache := &EncoderCache{
		SrcLen: srcLen,
		K:      make([][]float32, m.DecDepth),
		V:      make([][]float32, m.DecDepth),
	}

	var qsc quantScratch
	qsc.ensure(srcLen, d)

	for li := range m.DecLayers {
		layer := &m.DecLayers[li]
		k := make([]float32, srcLen*d)
		v := make([]float32, srcLen*d)
		layer.CtxWk.forward(m.Backend, k, encOut, srcLen, &qsc)
		layer.CtxWv.forward(m.Backend, v, encOut, srcLen, &qsc)
		cache.K[li] = k
		cache.V[li] = v
	}

	return cache
}

// prepareEncoderCacheWithWorkspace 复用 ws 中的连续 K/V slab 与量化缓冲投影跨注意力键值，
// 消除每句翻译的堆分配。
func (m *Model) prepareEncoderCacheWithWorkspace(encOut []float32, srcLen int, ws *Workspace) *EncoderCache {
	d := m.DimEmb
	ws.ensureCache(m.DecDepth, srcLen, d)
	ws.enc.qsc.ensure(srcLen, d)

	for li := range m.DecLayers {
		layer := &m.DecLayers[li]
		layer.CtxWk.forward(m.Backend, ws.cache.K[li], encOut, srcLen, &ws.enc.qsc)
		layer.CtxWv.forward(m.Backend, ws.cache.V[li], encOut, srcLen, &ws.enc.qsc)
	}

	return &ws.cache
}

// DecoderState 保存各解码层的 SSRU 循环单元隐藏状态 c_{t-1}。
type DecoderState struct {
	SSRU [][]float32 // [DecDepth][DimEmb]
}

// NewDecoderState 分配 t = 0 时刻的全零 SSRU 状态（使用单一连续 slab 存放全部解码层）。
func (m *Model) NewDecoderState() *DecoderState {
	d := m.DimEmb
	slab := make([]float32, m.DecDepth*d)
	ssru := make([][]float32, m.DecDepth)
	for i := range ssru {
		ssru[i] = slab[i*d : (i+1)*d]
	}
	return &DecoderState{SSRU: ssru}
}

// Clone 深拷贝 DecoderState，用于 beam search 分叉时为同源候选假设分配独立状态。
func (s *DecoderState) Clone() *DecoderState {
	n := len(s.SSRU)
	if n == 0 {
		return &DecoderState{}
	}
	d := len(s.SSRU[0])
	slab := make([]float32, n*d)
	ssru := make([][]float32, n)
	for i, c := range s.SSRU {
		cp := slab[i*d : (i+1)*d]
		copy(cp, c)
		ssru[i] = cp
	}
	return &DecoderState{SSRU: ssru}
}

// DecoderScratch 保存单步/批处理解码的可复用激活缓冲区，避免解码循环中的临时堆分配。
type DecoderScratch struct {
	x       []float32 // [B * DimEmb]
	y       []float32 // [B * DimEmb]
	fGate   []float32 // [B * DimEmb]
	xProj   []float32 // [B * DimEmb]
	q       []float32 // [B * DimEmb]
	attnOut []float32 // [B * DimEmb]
	proj    []float32 // [B * DimEmb]
	ffnHid  []float32 // [B * DimFFN]
	scores  []float32 // [SrcLen]
	qsc     quantScratch
}

// ensure 确保 DecoderScratch 足以容纳 batch 大小 b 与源序列长度 s 的中间激活。
func (sc *DecoderScratch) ensure(b, s, d, ffn int) {
	if b < 1 {
		b = 1
	}
	if s < 1 {
		s = 1
	}
	bd := b * d
	bffn := b * ffn
	sc.x = ensureF32(sc.x, bd)
	sc.y = ensureF32(sc.y, bd)
	sc.fGate = ensureF32(sc.fGate, bd)
	sc.xProj = ensureF32(sc.xProj, bd)
	sc.q = ensureF32(sc.q, bd)
	sc.attnOut = ensureF32(sc.attnOut, bd)
	sc.proj = ensureF32(sc.proj, bd)
	sc.ffnHid = ensureF32(sc.ffnHid, bffn)
	sc.scores = ensureF32(sc.scores, s)

	maxIn := d
	if ffn > maxIn {
		maxIn = ffn
	}
	sc.qsc.ensure(b, maxIn)
}

// NewDecoderScratch 为长度 srcLen 的源句分配可复用的单步解码缓冲区。
func (m *Model) NewDecoderScratch(srcLen int) *DecoderScratch {
	sc := &DecoderScratch{}
	sc.ensure(1, srcLen, m.DimEmb, m.DimFFN)
	return sc
}

// DecoderStep 执行单假设 (M = 1) 在时间步 step 的自回归解码前向计算：
// 原地更新 state 中的 SSRU 状态 c_t，并将输出 logits 写入 logits
// （若 activeIdx 非空则长度为 len(activeIdx)，否则为 TrgVocabSize）。
func (m *Model) DecoderStep(
	cache *EncoderCache,
	state *DecoderState,
	sc *DecoderScratch,
	prevToken int32,
	step int,
	activeIdx []int32,
	logits []float32,
) {
	d := m.DimEmb
	h := m.Heads
	dh := m.HeadDim
	s := cache.SrcLen
	invSqrtDh := float32(1.0 / math.Sqrt(float64(dh)))

	sc.ensure(1, s, d, m.DimFFN)
	x := sc.x[:d]
	y := sc.y[:d]
	fGate := sc.fGate[:d]
	xProj := sc.xProj[:d]
	q := sc.q[:d]
	attnOut := sc.attnOut[:d]
	proj := sc.proj[:d]
	ffnHid := sc.ffnHid[:m.DimFFN]
	scores := sc.scores[:s]

	// Marian 解码器在 step == 0 时输入全零词向量 + pos_enc(0)。
	if step == 0 {
		m.embedZero(x, 0)
	} else {
		m.embedTrgToken(x, prevToken, step)
	}

	for li := range m.DecLayers {
		layer := &m.DecLayers[li]

		// 1. SSRU (Simple Recurrent Unit) 子层递推方程：
		//    f_t    = sigmoid(x_t @ W_f + b_f)       // 遗忘门
		//    x_proj = x_t @ W                        // 线性投影（无偏置）
		//    c_t    = f_t ⊙ c_{t-1} + (1 - f_t) ⊙ x_proj
		//    h_t    = ReLU(c_t)
		//    y_t    = LayerNorm(h_t + x_t, rnn_ffn_ln_scale, rnn_ffn_ln_bias)
		layer.RnnWf.forward(m.Backend, fGate, x, 1, &sc.qsc)
		layer.RnnW.forward(m.Backend, xProj, x, 1, &sc.qsc)

		c := state.SSRU[li]
		for i := 0; i < d; i++ {
			f := kernels.FastSigmoidF32(fGate[i])
			ci := f*c[i] + (1.0-f)*xProj[i]
			c[i] = ci
			ht := ci
			if ht < 0 {
				ht = 0
			}
			y[i] = ht + x[i]
		}
		kernels.LayerNorm(x, y, layer.RnnLnScale, layer.RnnLnBias, d, layerNormEps)

		// 2. 跨注意力子层（复用 EncoderCache 中预计算的 K 与 V）：
		layer.CtxWq.forward(m.Backend, q, x, 1, &sc.qsc)
		kMat := cache.K[li]
		vMat := cache.V[li]
		clear(attnOut)

		for head := 0; head < h; head++ {
			hOff := head * dh
			qh := q[hOff : hOff+dh]
			for j := 0; j < s; j++ {
				kj := kMat[j*d+hOff : j*d+hOff+dh]
				scores[j] = kernels.DotF32(qh, kj) * invSqrtDh
			}
			kernels.SoftmaxInPlace(scores)

			outH := attnOut[hOff : hOff+dh]
			for j := 0; j < s; j++ {
				vj := vMat[j*d+hOff : j*d+hOff+dh]
				kernels.AxpyF32(outH, vj, scores[j])
			}
		}

		layer.CtxWo.forward(m.Backend, proj, attnOut, 1, &sc.qsc)
		for i := 0; i < d; i++ {
			proj[i] += x[i]
		}
		kernels.LayerNorm(x, proj, layer.CtxLnScale, layer.CtxLnBias, d, layerNormEps)

		// 3. FFN 子层：W1 -> ReLU/Swish -> W2 + 残差 + Post-LayerNorm
		layer.W1.forward(m.Backend, ffnHid, x, 1, &sc.qsc)
		m.applyActivation(ffnHid)
		layer.W2.forward(m.Backend, proj, ffnHid, 1, &sc.qsc)
		for i := 0; i < d; i++ {
			proj[i] += x[i]
		}
		kernels.LayerNorm(x, proj, layer.FFNLnScale, layer.FFNLnBias, d, layerNormEps)
	}

	// 4. 输出词表投影（优先走 lexical shortlist 稀疏子集）。
	if len(activeIdx) > 0 {
		m.OutProj.forwardShortlist(m.Backend, logits[:len(activeIdx)], x, activeIdx, 1, &sc.qsc)
	} else {
		m.OutProj.forward(m.Backend, logits[:m.TrgVocabSize], x, 1, &sc.qsc)
	}
}

// DecoderStepBatch 将 B = len(beams) 个活跃假设打包为矩阵批量 (M = B) 执行单步解码前向计算，
// 使每层权重仅从内存读取一次并命中 4×4 (AVX-512 / NEON) 与 2×4 (AVX2) INT8 GEMM 微内核：
//   - 批量投影 SSRU W_f / W (M = B)，按 beam 原地更新各自 SSRU 状态 c_t；
//   - 批量投影 Cross-Attention W_q (M = B)，对共享 cache.K/V 逐 beam 计算多头注意力，再批量投影 W_o (M = B)；
//   - 批量计算 FFN W1 -> ReLU/Swish -> W2 (M = B)；
//   - 批量计算输出投影 OutProj (M = B，支持 shortlist 或全词表)。
//
// 返回值切片指向 ws.logits[:B*vocabOut]（按行主序排列，第 b 个假设位于 [b*vocabOut : (b+1)*vocabOut]）。
func (m *Model) DecoderStepBatch(
	beams []*DecoderState,
	prevTokens []int32,
	step int,
	cache *EncoderCache,
	shortlist []int32,
	ws *Workspace,
) []float32 {
	B := len(beams)
	if B == 0 {
		return nil
	}
	if ws == nil {
		ws = m.newWorkspace()
	}

	d := m.DimEmb
	h := m.Heads
	dh := m.HeadDim
	ffn := m.DimFFN
	s := cache.SrcLen
	invSqrtDh := float32(1.0 / math.Sqrt(float64(dh)))

	sc := ws.decScratch
	sc.ensure(B, s, d, ffn)

	bd := B * d
	x := sc.x[:bd]
	y := sc.y[:bd]
	fGate := sc.fGate[:bd]
	xProj := sc.xProj[:bd]
	q := sc.q[:bd]
	attnOut := sc.attnOut[:bd]
	proj := sc.proj[:bd]
	ffnHid := sc.ffnHid[:B*ffn]
	scores := sc.scores[:s]

	// 1. 构造 [B, DimEmb] 输入嵌入 + 正弦位置编码。
	for b := 0; b < B; b++ {
		xb := x[b*d : (b+1)*d]
		if step == 0 {
			m.embedZero(xb, 0)
		} else {
			m.embedTrgToken(xb, prevTokens[b], step)
		}
	}

	for li := range m.DecLayers {
		layer := &m.DecLayers[li]

		// 1. 批量 SSRU 子层 (M = B)：
		//    f_t    = sigmoid(x_t @ W_f + b_f)
		//    x_proj = x_t @ W
		//    c_t    = f_t ⊙ c_{t-1} + (1 - f_t) ⊙ x_proj
		//    h_t    = ReLU(c_t),  y_t = LayerNorm(h_t + x_t)
		layer.RnnWf.forward(m.Backend, fGate, x, B, &sc.qsc)
		layer.RnnW.forward(m.Backend, xProj, x, B, &sc.qsc)

		for b := 0; b < B; b++ {
			off := b * d
			c := beams[b].SSRU[li]
			fg := fGate[off : off+d]
			xp := xProj[off : off+d]
			xb := x[off : off+d]
			yb := y[off : off+d]
			for i := 0; i < d; i++ {
				f := kernels.FastSigmoidF32(fg[i])
				ci := f*c[i] + (1.0-f)*xp[i]
				c[i] = ci
				ht := ci
				if ht < 0 {
					ht = 0
				}
				yb[i] = ht + xb[i]
			}
		}
		kernels.LayerNorm(x, y, layer.RnnLnScale, layer.RnnLnBias, d, layerNormEps)

		// 2. 批量 Cross-Attention 子层：Wq/Wo 使用 M = B 批处理，注意力权重对共享 cache.K/V 逐 beam 计算。
		layer.CtxWq.forward(m.Backend, q, x, B, &sc.qsc)
		kMat := cache.K[li]
		vMat := cache.V[li]
		clear(attnOut)

		for b := 0; b < B; b++ {
			bOff := b * d
			qb := q[bOff : bOff+d]
			ab := attnOut[bOff : bOff+d]
			for head := 0; head < h; head++ {
				hOff := head * dh
				qh := qb[hOff : hOff+dh]
				for j := 0; j < s; j++ {
					kj := kMat[j*d+hOff : j*d+hOff+dh]
					scores[j] = kernels.DotF32(qh, kj) * invSqrtDh
				}
				kernels.SoftmaxInPlace(scores)

				outH := ab[hOff : hOff+dh]
				for j := 0; j < s; j++ {
					vj := vMat[j*d+hOff : j*d+hOff+dh]
					kernels.AxpyF32(outH, vj, scores[j])
				}
			}
		}

		layer.CtxWo.forward(m.Backend, proj, attnOut, B, &sc.qsc)
		for i := 0; i < bd; i++ {
			proj[i] += x[i]
		}
		kernels.LayerNorm(x, proj, layer.CtxLnScale, layer.CtxLnBias, d, layerNormEps)

		// 3. 批量 FFN 子层 (M = B)：W1 -> ReLU/Swish -> W2 + 残差 + Post-LayerNorm。
		layer.W1.forward(m.Backend, ffnHid, x, B, &sc.qsc)
		m.applyActivation(ffnHid)
		layer.W2.forward(m.Backend, proj, ffnHid, B, &sc.qsc)
		for i := 0; i < bd; i++ {
			proj[i] += x[i]
		}
		kernels.LayerNorm(x, proj, layer.FFNLnScale, layer.FFNLnBias, d, layerNormEps)
	}

	// 4. 批量输出词表投影 (M = B)：命中 4×4 / 2×4 微内核。
	vocabOut := m.TrgVocabSize
	if len(shortlist) > 0 {
		vocabOut = len(shortlist)
	}
	logits := ws.ensureLogits(B * vocabOut)
	if len(shortlist) > 0 {
		m.OutProj.forwardShortlist(m.Backend, logits, x, shortlist, B, &sc.qsc)
	} else {
		m.OutProj.forward(m.Backend, logits, x, B, &sc.qsc)
	}
	return logits
}
