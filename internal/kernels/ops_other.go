//go:build !amd64 && !arm64

package kernels

// LayerNorm 对 src 中每一行长度为 dim 的向量执行层归一化并写入 dst（支持多行及原位 dst==src）。
// scale 与 bias 均可为 nil。非 amd64/arm64 平台回退至跨平台 4 路展开 + SIMD DotF32 实现。
func LayerNorm(dst, src, scale, bias []float32, dim int, eps float32) {
	layerNormGeneric(dst, src, scale, bias, dim, eps)
}

// ReLUInPlace 对切片 x 执行原位 ReLU 激活（max(0, x)）。
func ReLUInPlace(x []float32) {
	reluInPlaceGeneric(x)
}

// SoftmaxInPlace 对切片 x 执行数值稳定的原位 Softmax。
func SoftmaxInPlace(x []float32) {
	softmaxInPlaceGeneric(x)
}

// LogSoftmaxInPlace 对切片 x 执行数值稳定的原位 LogSoftmax。
func LogSoftmaxInPlace(x []float32) {
	logSoftmaxInPlaceGeneric(x)
}

// SSRUUpdate 执行融合 SSRU 状态更新：
// f = sigmoid(gate[i]), c[i] = f*c[i] + (1-f)*xProj[i], h[i] = max(c[i], 0)。
func SSRUUpdate(h, c, gate, xProj []float32) {
	ssruUpdateGeneric(h, c, gate, xProj)
}

func qktScale(scores, q, k []float32, seqLen, headDim, kStride int, scale float32) {
	qktScaleGeneric(scores, q, k, seqLen, headDim, kStride, scale)
}

func pvAccum(out, scores, v []float32, seqLen, headDim, vStride int) {
	pvAccumGeneric(out, scores, v, seqLen, headDim, vStride)
}
