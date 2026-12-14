//go:build arm64

package kernels

import "math"

//go:noescape
func reluF32NEON(x *float32, n int)

//go:noescape
func layerNormRowNEON(dst, src, scale, bias *float32, dim int, eps float32)

//go:noescape
func qktScaleNEON(scores, q, k *float32, seqLen, headDim, kStride int, scale float32)

//go:noescape
func pvAccumNEON(out, scores, v *float32, seqLen, headDim, vStride int)

//go:noescape
func softmaxNEON(x *float32, n int)

//go:noescape
func maxAndSumExpNEON(x *float32, n int) (maxVal, sumExp float32)

//go:noescape
func subScalarNEON(x *float32, n int, val float32)

//go:noescape
func ssruUpdateNEON(h, c, gate, xProj *float32, n int)

// ReLUInPlace 对切片 x 执行原位 ReLU 激活（max(0, x)）。
// 在 arm64 平台直接调用 ARMv8.0 基准 NEON 内核（4 路展开 16 floats/iter）。
func ReLUInPlace(x []float32) {
	n := len(x)
	if n == 0 {
		return
	}
	reluF32NEON(&x[0], n)
}

// LayerNorm 对 src 中每一行长度为 dim 的向量执行层归一化并写入 dst（支持多行及原位 dst==src）。
// 当 scale 与 bias 均非 nil 且长度足够时，调用三遍融合 ARMv8.0 基准 NEON 单行内核；
// 若 scale 或 bias 为 nil，则回退至 layerNormGeneric。
func LayerNorm(dst, src, scale, bias []float32, dim int, eps float32) {
	if dim <= 0 || len(src) == 0 {
		return
	}
	rows := len(src) / dim
	if rows <= 0 || len(dst) < rows*dim {
		return
	}

	if scale != nil && bias != nil && len(scale) >= dim && len(bias) >= dim {
		scalePtr := &scale[0]
		biasPtr := &bias[0]
		for r := 0; r < rows; r++ {
			base := r * dim
			layerNormRowNEON(&dst[base], &src[base], scalePtr, biasPtr, dim, eps)
		}
		return
	}

	layerNormGeneric(dst, src, scale, bias, dim, eps)
}

// SoftmaxInPlace 对切片 x 执行数值稳定的原位 Softmax。
// 在 arm64 平台直接调用 ARMv8.0 基准 NEON 内核（4-wide FastExpF32 + 4 路展开归约/归一化）。
func SoftmaxInPlace(x []float32) {
	n := len(x)
	if n == 0 {
		return
	}
	softmaxNEON(&x[0], n)
}

// LogSoftmaxInPlace 对切片 x 执行数值稳定的原位 Log-Softmax：
// x[i] = x[i] - (max(x) + log(sum(exp(x - max(x)))))。
// 在 arm64 平台通过只读 NEON maxAndSumExpNEON 与 4 路展开 subScalarNEON 加速。
func LogSoftmaxInPlace(x []float32) {
	n := len(x)
	if n == 0 {
		return
	}
	maxVal, sumExp := maxAndSumExpNEON(&x[0], n)
	logZ := maxVal + float32(math.Log(float64(sumExp)))
	subScalarNEON(&x[0], n, logZ)
}

// SSRUUpdate 执行一步 SSRU 门控循环状态更新：
// f = sigmoid(gate[i]), c[i] = f*c[i] + (1-f)*xProj[i], h[i] = max(c[i], 0)。
// 在 arm64 平台直接调用 ARMv8.0 基准 NEON 融合内核。
func SSRUUpdate(h, c, gate, xProj []float32) {
	n := len(h)
	if len(c) < n {
		n = len(c)
	}
	if len(gate) < n {
		n = len(gate)
	}
	if len(xProj) < n {
		n = len(xProj)
	}
	if n == 0 {
		return
	}
	ssruUpdateNEON(&h[0], &c[0], &gate[0], &xProj[0], n)
}

// qktScale 计算 scores[t] = Dot(q[:headDim], k[t*kStride : t*kStride+headDim]) * scale (t=0..seqLen-1)。
// 当 headDim == 48 或 64 时调用单次汇编驻留 Q 的 NEON 融合内核，其余 headDim 回退至 qktScaleGeneric。
func qktScale(scores, q, k []float32, seqLen, headDim, kStride int, scale float32) {
	if seqLen <= 0 || headDim <= 0 {
		return
	}
	if headDim == 48 || headDim == 64 {
		qktScaleNEON(&scores[0], &q[0], &k[0], seqLen, headDim, kStride, scale)
		return
	}
	qktScaleGeneric(scores, q, k, seqLen, headDim, kStride, scale)
}

// pvAccum 计算 out[:headDim] = sum_{t=0..seqLen-1} scores[t] * v[t*vStride : t*vStride+headDim]。
// 当 headDim == 48 或 64 时调用单次汇编寄存器累加的 NEON 融合内核，其余 headDim 回退至 pvAccumGeneric。
func pvAccum(out, scores, v []float32, seqLen, headDim, vStride int) {
	if seqLen <= 0 || headDim <= 0 {
		return
	}
	if headDim == 48 || headDim == 64 {
		pvAccumNEON(&out[0], &scores[0], &v[0], seqLen, headDim, vStride)
		return
	}
	pvAccumGeneric(out, scores, v, seqLen, headDim, vStride)
}
