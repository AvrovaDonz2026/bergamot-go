package kernels

import (
	"math"
	"unsafe"
)

// Align64Int8 分配长度为 n 且首元素地址按 64 字节对齐的 []int8 切片。
// 当 n <= 0 时返回 nil。
func Align64Int8(n int) []int8 {
	if n <= 0 {
		return nil
	}
	raw := make([]int8, n+63)
	addr := uintptr(unsafe.Pointer(&raw[0]))
	offset := int((64 - (addr & 63)) & 63)
	return raw[offset : offset+n : offset+n]
}

// FastExpF32 利用 2^(x*log2e) 指数位拼接与 [-ln(2)/2, ln(2)/2] 上的 5 次 Chebyshev Minimax 多项式
// 快速计算 e^x，相对误差 < 1e-6，并将输入钳制在 [-88, 88] 内防止上溢或下溢。
func FastExpF32(x float32) float32 {
	if x < -88.0 {
		x = -88.0
	} else if x > 88.0 {
		x = 88.0
	}

	const (
		log2e = float32(1.4426950408889634)
		ln2Hi = float32(0.693145751953125)
		ln2Lo = float32(1.428606765330187e-6)
	)

	z := x * log2e
	var n int32
	if z >= 0 {
		n = int32(z + 0.5)
	} else {
		n = int32(z - 0.5)
	}
	fn := float32(n)
	// Cody-Waite 范围归约：r = x - n*ln(2)
	r := (x - fn*ln2Hi) - fn*ln2Lo

	// [-ln(2)/2, ln(2)/2] 上的 5 次 Chebyshev Minimax 多项式逼近 exp(r)
	p := float32(0.008369148708879948)
	p = p*r + 0.041917506605386734
	p = p*r + 0.16666504740715027
	p = p*r + 0.49998870491981506
	p = p*r + 1.0
	p = p*r + 1.0

	if n < -126 {
		// n == -127：非规格化数缩放 2^-127 = 0.5 * 2^-126
		return (p * 0.5) * math.Float32frombits(1<<23)
	}
	return p * math.Float32frombits(uint32(n+127)<<23)
}

// FastSigmoidF32 基于 FastExpF32 计算 1 / (1 + e^-x)。
func FastSigmoidF32(x float32) float32 {
	return 1.0 / (1.0 + FastExpF32(-x))
}

// dotF32Generic 是 4 路展开的标量 float32 点积回退实现。
func dotF32Generic(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	sum := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

// axpyF32Generic 是 4 路展开的标量 float32 AXPY（dst[i] += alpha * x[i]）回退实现。
func axpyF32Generic(dst, x []float32, alpha float32) {
	n := len(dst)
	if len(x) < n {
		n = len(x)
	}
	i := 0
	for ; i+3 < n; i += 4 {
		dst[i] += alpha * x[i]
		dst[i+1] += alpha * x[i+1]
		dst[i+2] += alpha * x[i+2]
		dst[i+3] += alpha * x[i+3]
	}
	for ; i < n; i++ {
		dst[i] += alpha * x[i]
	}
}

// layerNormGeneric 是跨平台回退的层归一化实现，支持多行、原位 dst==src 以及 scale/bias 为 nil。
// 内部采用 4 路展开 F32 均值累加 + SIMD DotF32 方差计算，并以单次 invStd 乘法替代逐元素除法。
func layerNormGeneric(dst, src, scale, bias []float32, dim int, eps float32) {
	if dim <= 0 || len(src) == 0 {
		return
	}
	rows := len(src) / dim
	invDim := float32(1.0) / float32(dim)

	for r := 0; r < rows; r++ {
		base := r * dim
		srcRow := src[base : base+dim]
		dstRow := dst[base : base+dim]

		// 1. 4 路展开累加均值，消除浮点加法循环数据依赖
		var s0, s1, s2, s3 float32
		j := 0
		for ; j+3 < dim; j += 4 {
			s0 += srcRow[j]
			s1 += srcRow[j+1]
			s2 += srcRow[j+2]
			s3 += srcRow[j+3]
		}
		sum := (s0 + s1) + (s2 + s3)
		for ; j < dim; j++ {
			sum += srcRow[j]
		}
		mean := sum * invDim

		// 2. 去均值写入 dstRow（支持原位 dst==src），再用 SIMD DotF32 计算中心化平方和，
		// 既避免大均值下的 catastrophic cancellation，又省去归一化阶段重复减均值。
		j = 0
		for ; j+3 < dim; j += 4 {
			dstRow[j] = srcRow[j] - mean
			dstRow[j+1] = srcRow[j+1] - mean
			dstRow[j+2] = srcRow[j+2] - mean
			dstRow[j+3] = srcRow[j+3] - mean
		}
		for ; j < dim; j++ {
			dstRow[j] = srcRow[j] - mean
		}
		variance := DotF32(dstRow, dstRow) * invDim
		invStd := float32(1.0 / math.Sqrt(float64(variance+eps)))

		// 3. 按 scale/bias 组合分派 4 路展开仿射变换
		if scale != nil && bias != nil {
			j = 0
			for ; j+3 < dim; j += 4 {
				dstRow[j] = dstRow[j]*invStd*scale[j] + bias[j]
				dstRow[j+1] = dstRow[j+1]*invStd*scale[j+1] + bias[j+1]
				dstRow[j+2] = dstRow[j+2]*invStd*scale[j+2] + bias[j+2]
				dstRow[j+3] = dstRow[j+3]*invStd*scale[j+3] + bias[j+3]
			}
			for ; j < dim; j++ {
				dstRow[j] = dstRow[j]*invStd*scale[j] + bias[j]
			}
		} else if scale != nil {
			j = 0
			for ; j+3 < dim; j += 4 {
				dstRow[j] = dstRow[j] * invStd * scale[j]
				dstRow[j+1] = dstRow[j+1] * invStd * scale[j+1]
				dstRow[j+2] = dstRow[j+2] * invStd * scale[j+2]
				dstRow[j+3] = dstRow[j+3] * invStd * scale[j+3]
			}
			for ; j < dim; j++ {
				dstRow[j] = dstRow[j] * invStd * scale[j]
			}
		} else if bias != nil {
			j = 0
			for ; j+3 < dim; j += 4 {
				dstRow[j] = dstRow[j]*invStd + bias[j]
				dstRow[j+1] = dstRow[j+1]*invStd + bias[j+1]
				dstRow[j+2] = dstRow[j+2]*invStd + bias[j+2]
				dstRow[j+3] = dstRow[j+3]*invStd + bias[j+3]
			}
			for ; j < dim; j++ {
				dstRow[j] = dstRow[j]*invStd + bias[j]
			}
		} else {
			j = 0
			for ; j+3 < dim; j += 4 {
				dstRow[j] *= invStd
				dstRow[j+1] *= invStd
				dstRow[j+2] *= invStd
				dstRow[j+3] *= invStd
			}
			for ; j < dim; j++ {
				dstRow[j] *= invStd
			}
		}
	}
}

// softmaxInPlaceGeneric 是跨平台标量原位 Softmax 回退实现（基于 FastExpF32）。
func softmaxInPlaceGeneric(x []float32) {
	if len(x) == 0 {
		return
	}
	maxVal := x[0]
	for _, v := range x[1:] {
		if v > maxVal {
			maxVal = v
		}
	}
	var sum float32
	for i, v := range x {
		e := FastExpF32(v - maxVal)
		x[i] = e
		sum += e
	}
	invSum := float32(1.0) / sum
	for i, v := range x {
		x[i] = v * invSum
	}
}

// logSoftmaxInPlaceGeneric 是跨平台标量原位 LogSoftmax 回退实现（基于 FastExpF32）。
func logSoftmaxInPlaceGeneric(x []float32) {
	if len(x) == 0 {
		return
	}
	maxVal := x[0]
	for _, v := range x[1:] {
		if v > maxVal {
			maxVal = v
		}
	}
	var sumExp float64
	for _, v := range x {
		sumExp += float64(FastExpF32(v - maxVal))
	}
	logZ := float32(float64(maxVal) + math.Log(sumExp))
	for i, v := range x {
		x[i] = v - logZ
	}
}

// ssruUpdateGeneric 是跨平台标量 SSRU 状态更新回退实现：
// f = sigmoid(gate[i]), c[i] = f*c[i] + (1-f)*xProj[i], h[i] = max(c[i], 0)。
func ssruUpdateGeneric(h, c, gate, xProj []float32) {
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
	for i := 0; i < n; i++ {
		f := FastSigmoidF32(gate[i])
		ci := f*c[i] + (1.0-f)*xProj[i]
		c[i] = ci
		if ci < 0 {
			h[i] = 0
		} else {
			h[i] = ci
		}
	}
}

// qktScaleGeneric 是跨平台回退实现：计算 scores[t] = DotF32(q[:headDim], k[t*kStride:t*kStride+headDim]) * scale。
func qktScaleGeneric(scores, q, k []float32, seqLen, headDim, kStride int, scale float32) {
	qh := q[:headDim]
	sc := scores[:seqLen]
	for t := 0; t < seqLen; t++ {
		kOff := t * kStride
		sc[t] = DotF32(qh, k[kOff:kOff+headDim]) * scale
	}
}

// pvAccumGeneric 是跨平台回退实现：清零 out[:headDim] 并按 scores[:seqLen] 权重累加 v。
func pvAccumGeneric(out, scores, v []float32, seqLen, headDim, vStride int) {
	outH := out[:headDim]
	clear(outH)
	sc := scores[:seqLen]
	for t := 0; t < seqLen; t++ {
		w := sc[t]
		if w == 0 {
			continue
		}
		vOff := t * vStride
		AxpyF32(outH, v[vOff:vOff+headDim], w)
	}
}

// AttentionHeadF32 计算单头缩放点积注意力：
// 先调用 qktScale 计算 scores[t] = dot(q, k[t]) * scale，再对 scores[:seqLen] 执行原位 SoftmaxInPlace，
// 最后调用 pvAccum 将加权和直接写入 out[:headDim]（由 pvAccum 初始化输出为零，无需在 Go 侧 clear(out)）。
func AttentionHeadF32(out, q, k, v, scores []float32, seqLen, headDim, kStride, vStride int, scale float32) {
	if headDim <= 0 || seqLen <= 0 {
		return
	}
	qktScale(scores, q, k, seqLen, headDim, kStride, scale)
	SoftmaxInPlace(scores[:seqLen])
	pvAccum(out, scores, v, seqLen, headDim, vStride)
}

// reluInPlaceGeneric 是跨平台标量原位 ReLU 激活回退实现（max(0, x)）。
func reluInPlaceGeneric(x []float32) {
	for i, v := range x {
		if v < 0 {
			x[i] = 0
		}
	}
}
