//go:build amd64

package kernels

import "math"

//go:noescape
func reluF32AVX512(x *float32, n int)

//go:noescape
func reluF32AVX2(x *float32, n int)

//go:noescape
func layerNormRowAVX512(dst, src, scale, bias *float32, dim int, eps float32)

//go:noescape
func layerNormRowAVX2(dst, src, scale, bias *float32, dim int, eps float32)

//go:noescape
func softmaxAVX512(x *float32, n int)

//go:noescape
func softmaxAVX2(x *float32, n int)

//go:noescape
func maxAndSumExpAVX512(x *float32, n int) (maxVal, sumExp float32)

//go:noescape
func maxAndSumExpAVX2(x *float32, n int) (maxVal, sumExp float32)

//go:noescape
func subScalarAVX512(x *float32, n int, c float32)

//go:noescape
func subScalarAVX2(x *float32, n int, c float32)

//go:noescape
func qktScaleAVX512(scores, q, k *float32, seqLen, headDim, kStride int, scale float32)

//go:noescape
func qktScaleAVX2(scores, q, k *float32, seqLen, headDim, kStride int, scale float32)

//go:noescape
func pvAccumAVX512(out, scores, v *float32, seqLen, headDim, vStride int)

//go:noescape
func pvAccumAVX2(out, scores, v *float32, seqLen, headDim, vStride int)

//go:noescape
func ssruUpdateAVX512(h, c, gate, xProj *float32, n int)

//go:noescape
func ssruUpdateAVX2(h, c, gate, xProj *float32, n int)

// ReLUInPlace 对切片 x 执行原位 ReLU 激活（max(0, x)）。
// 在 amd64 平台根据 CPU 特性自动分派至 AVX-512F（16 floats/iter）、AVX2（8 floats/iter）或标量回退。
func ReLUInPlace(x []float32) {
	n := len(x)
	if n == 0 {
		return
	}
	if useAVX512F32 {
		reluF32AVX512(&x[0], n)
		return
	}
	if useAVX2F32 {
		reluF32AVX2(&x[0], n)
		return
	}
	reluInPlaceGeneric(x)
}

// SoftmaxInPlace 对切片 x 执行数值稳定的原位 Softmax。
// 在 amd64 平台根据 CPU 特性自动分派至 AVX-512F（16 floats/iter）、AVX2+FMA（8 floats/iter）或标量回退。
func SoftmaxInPlace(x []float32) {
	n := len(x)
	if n == 0 {
		return
	}
	if useAVX512F32 {
		softmaxAVX512(&x[0], n)
		return
	}
	if useAVX2F32 {
		softmaxAVX2(&x[0], n)
		return
	}
	softmaxInPlaceGeneric(x)
}

// LogSoftmaxInPlace 对切片 x 执行数值稳定的原位 LogSoftmax。
// 在 amd64 平台通过 SIMD 两遍规约（max + sum(exp(x-max))，不回写 exp）与单次标量 math.Log，
// 再执行 SIMD 减标量 logZ，分派至 AVX-512F、AVX2+FMA 或标量回退。
func LogSoftmaxInPlace(x []float32) {
	n := len(x)
	if n == 0 {
		return
	}
	if useAVX512F32 {
		maxVal, sumExp := maxAndSumExpAVX512(&x[0], n)
		logZ := float32(float64(maxVal) + math.Log(float64(sumExp)))
		subScalarAVX512(&x[0], n, logZ)
		return
	}
	if useAVX2F32 {
		maxVal, sumExp := maxAndSumExpAVX2(&x[0], n)
		logZ := float32(float64(maxVal) + math.Log(float64(sumExp)))
		subScalarAVX2(&x[0], n, logZ)
		return
	}
	logSoftmaxInPlaceGeneric(x)
}

func qktScale(scores, q, k []float32, seqLen, headDim, kStride int, scale float32) {
	if seqLen <= 0 || headDim <= 0 {
		return
	}
	if useAVX512F32 {
		qktScaleAVX512(&scores[0], &q[0], &k[0], seqLen, headDim, kStride, scale)
		return
	}
	if useAVX2F32 {
		qktScaleAVX2(&scores[0], &q[0], &k[0], seqLen, headDim, kStride, scale)
		return
	}
	qktScaleGeneric(scores, q, k, seqLen, headDim, kStride, scale)
}

func pvAccum(out, scores, v []float32, seqLen, headDim, vStride int) {
	if seqLen <= 0 || headDim <= 0 {
		return
	}
	if useAVX512F32 {
		pvAccumAVX512(&out[0], &scores[0], &v[0], seqLen, headDim, vStride)
		return
	}
	if useAVX2F32 {
		pvAccumAVX2(&out[0], &scores[0], &v[0], seqLen, headDim, vStride)
		return
	}
	pvAccumGeneric(out, scores, v, seqLen, headDim, vStride)
}

// SSRUUpdate 执行融合 SSRU 状态更新：
// f = sigmoid(gate[i]), c[i] = f*c[i] + (1-f)*xProj[i], h[i] = max(c[i], 0)。
// 在 amd64 平台根据 CPU 特性自动分派至 AVX-512F（16 floats/iter）、AVX2+FMA（8 floats/iter）或标量回退。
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
	if useAVX512F32 {
		ssruUpdateAVX512(&h[0], &c[0], &gate[0], &xProj[0], n)
		return
	}
	if useAVX2F32 {
		ssruUpdateAVX2(&h[0], &c[0], &gate[0], &xProj[0], n)
		return
	}
	ssruUpdateGeneric(h[:n], c[:n], gate[:n], xProj[:n])
}

// LayerNorm 对 src 中每一行长度为 dim 的向量执行层归一化并写入 dst（支持多行及原位 dst==src）。
// 当 scale 与 bias 均非 nil 且长度足够时，按 CPU 特性自动分派至 AVX-512F 或 AVX2+FMA 融合行内核；
// 若 scale 或 bias 为 nil，或 CPU 不支持 AVX2+FMA，则回退至 layerNormGeneric。
func LayerNorm(dst, src, scale, bias []float32, dim int, eps float32) {
	if dim <= 0 || len(src) == 0 {
		return
	}
	rows := len(src) / dim
	if rows <= 0 || len(dst) < rows*dim {
		return
	}

	if scale != nil && bias != nil && len(scale) >= dim && len(bias) >= dim {
		if useAVX512F32 {
			scalePtr := &scale[0]
			biasPtr := &bias[0]
			for r := 0; r < rows; r++ {
				base := r * dim
				layerNormRowAVX512(&dst[base], &src[base], scalePtr, biasPtr, dim, eps)
			}
			return
		}
		if useAVX2F32 {
			scalePtr := &scale[0]
			biasPtr := &bias[0]
			for r := 0; r < rows; r++ {
				base := r * dim
				layerNormRowAVX2(&dst[base], &src[base], scalePtr, biasPtr, dim, eps)
			}
			return
		}
	}

	layerNormGeneric(dst, src, scale, bias, dim, eps)
}
