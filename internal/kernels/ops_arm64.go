//go:build arm64

package kernels

//go:noescape
func reluF32NEON(x *float32, n int)

//go:noescape
func layerNormRowNEON(dst, src, scale, bias *float32, dim int, eps float32)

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
func SoftmaxInPlace(x []float32) {
	softmaxInPlaceGeneric(x)
}

// SSRUUpdate 执行一步 SSRU 门控循环状态更新。
func SSRUUpdate(h, c, gate, xProj []float32) {
	ssruUpdateGeneric(h, c, gate, xProj)
}
