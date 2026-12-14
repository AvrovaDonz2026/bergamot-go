package kernels

// genericBackend 是纯 Go 标量参考后端，同时作为无 SIMD 平台的回退实现以及各 SIMD 后端的精度基准（oracle）。
type genericBackend struct{}

func newGenericBackend() Backend {
	return &genericBackend{}
}

// Name 返回后端名称 "generic"。
func (g *genericBackend) Name() string {
	return "generic"
}

// PackWeights 将源 INT8 权重打包为标准 [N, KPadded] 64B 对齐布局。
func (g *genericBackend) PackWeights(src []int8, rows, cols int, transposed bool, quantMultB float32) *PackedMatrix {
	return packWeightsCommon(src, rows, cols, transposed, quantMultB)
}

// QuantizeF32 使用标量循环将 float32 激活量化为有符号 int8（不异或 0x80）。
func (g *genericBackend) QuantizeF32(dst []int8, scales []float32, src []float32, M, K int, fixedQuantMultA float32) {
	quantizeF32Common(dst, scales, src, M, K, fixedQuantMultA, 0)
}

// MatMulI8 使用标量 int32 累加器执行完整 INT8 矩阵乘法与反量化。
func (g *genericBackend) MatMulI8(dst []float32, a []int8, aScales []float32, b *PackedMatrix, bias []float32, M int) {
	N := b.N
	kPadded := b.KPadded
	bData := b.Data
	quantMultB := b.QuantMultB

	for m := 0; m < M; m++ {
		aRow := a[m*kPadded : m*kPadded+kPadded]
		dstRow := dst[m*N : m*N+N]
		invScale := float32(1.0) / (aScales[m] * quantMultB)

		for n := 0; n < N; n++ {
			bRow := bData[n*kPadded : n*kPadded+kPadded]
			var acc int32
			for k := 0; k < kPadded; k++ {
				acc += int32(aRow[k]) * int32(bRow[k])
			}
			val := float32(acc) * invScale
			if bias != nil {
				val += bias[n]
			}
			dstRow[n] = val
		}
	}
}

// MatMulI8Shortlist 仅对 activeIdx 指定的权重行执行标量 INT8 矩阵乘法。
func (g *genericBackend) MatMulI8Shortlist(dst []float32, a []int8, aScales []float32, b *PackedMatrix, bias []float32, activeIdx []int32, M int) {
	numActive := len(activeIdx)
	kPadded := b.KPadded
	bData := b.Data
	quantMultB := b.QuantMultB

	for m := 0; m < M; m++ {
		aRow := a[m*kPadded : m*kPadded+kPadded]
		dstRow := dst[m*numActive : m*numActive+numActive]
		invScale := float32(1.0) / (aScales[m] * quantMultB)

		for i, idx := range activeIdx {
			n := int(idx)
			bRow := bData[n*kPadded : n*kPadded+kPadded]
			var acc int32
			for k := 0; k < kPadded; k++ {
				acc += int32(aRow[k]) * int32(bRow[k])
			}
			val := float32(acc) * invScale
			if bias != nil {
				val += bias[n]
			}
			dstRow[i] = val
		}
	}
}
