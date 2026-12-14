package model

import (
	"math"

	"bergamot-go/internal/kernels"
)

// Encode 对源 token 序列执行完整的 Post-Norm Transformer 编码器前向计算，
// 返回新分配的扁平 float32 张量，形状为 [len(srcTokens), DimEmb]。
func (m *Model) Encode(srcTokens []int32) []float32 {
	if len(srcTokens) == 0 {
		return nil
	}
	ws := m.AcquireWorkspace()
	defer m.ReleaseWorkspace(ws)

	x := m.encodeWithWorkspace(srcTokens, ws)
	out := make([]float32, len(x))
	copy(out, x)
	return out
}

// encodeWithWorkspace 复用 ws.enc 池化缓冲运行编码器，返回指向 ws.enc.x[:len(srcTokens)*DimEmb] 的切片。
// 注意：返回值与 ws 共享底层内存，仅可在 ReleaseWorkspace 之前使用。
func (m *Model) encodeWithWorkspace(srcTokens []int32, ws *Workspace) []float32 {
	s := len(srcTokens)
	if s == 0 {
		return nil
	}

	d := m.DimEmb
	h := m.Heads
	dh := m.HeadDim
	ffn := m.DimFFN
	invSqrtDh := float32(1.0 / math.Sqrt(float64(dh)))

	es := &ws.enc
	es.ensure(s, d, ffn)

	sd := s * d
	x := es.x[:sd]
	q := es.q[:sd]
	k := es.k[:sd]
	v := es.v[:sd]
	attnOut := es.attnOut[:sd]
	proj := es.proj[:sd]
	ffnHid := es.ffnHid[:s*ffn]
	scores := es.scores[:s]
	qsc := &es.qsc

	// 1. 源词嵌入 * sqrt(DimEmb) + Split Sinusoidal 位置编码。
	for t, tok := range srcTokens {
		m.embedSrcToken(x[t*d:(t+1)*d], tok, t)
	}

	for li := range m.EncLayers {
		layer := &m.EncLayers[li]

		// 2. 多头自注意力线性投影：(S, D) -> (S, D)，整句 M = S 批量命中 GEMM 微内核。
		layer.Wq.forward(m.Backend, q, x, s, qsc)
		layer.Wk.forward(m.Backend, k, x, s, qsc)
		layer.Wv.forward(m.Backend, v, x, s, qsc)

		clear(attnOut)
		for head := 0; head < h; head++ {
			hOff := head * dh
			for i := 0; i < s; i++ {
				qi := q[i*d+hOff : i*d+hOff+dh]
				for j := 0; j < s; j++ {
					kj := k[j*d+hOff : j*d+hOff+dh]
					scores[j] = kernels.DotF32(qi, kj) * invSqrtDh
				}
				kernels.SoftmaxInPlace(scores)

				outI := attnOut[i*d+hOff : i*d+hOff+dh]
				for j := 0; j < s; j++ {
					vj := v[j*d+hOff : j*d+hOff+dh]
					kernels.AxpyF32(outI, vj, scores[j])
				}
			}
		}

		// 3. 输出投影 + 残差连接 + Post-LayerNorm (Marian "dan")。
		layer.Wo.forward(m.Backend, proj, attnOut, s, qsc)
		for i := range proj {
			proj[i] += x[i]
		}
		kernels.LayerNorm(x, proj, layer.SelfLnScale, layer.SelfLnBias, d, layerNormEps)

		// 4. FFN 子层：W1 -> ReLU/Swish -> W2 + 残差连接 + Post-LayerNorm (Marian "dan")。
		layer.W1.forward(m.Backend, ffnHid, x, s, qsc)
		m.applyActivation(ffnHid)
		layer.W2.forward(m.Backend, proj, ffnHid, s, qsc)
		for i := range proj {
			proj[i] += x[i]
		}
		kernels.LayerNorm(x, proj, layer.FFNLnScale, layer.FFNLnBias, d, layerNormEps)
	}

	return x
}
