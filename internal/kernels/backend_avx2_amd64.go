//go:build amd64

package kernels

//go:noescape
func dotI8_2x4AVX2(a0, a1 *int8, b0, b1, b2, b3 *int8, kPadded int, out *int32)

//go:noescape
func dot4AVX2(a *int8, b0, b1, b2, b3 *int8, kPadded int, out *int32)

//go:noescape
func dot1AVX2(a *int8, b0 *int8, kPadded int) int32

//go:noescape
func quantizeRowAVX2(dst *int8, src *float32, k int, scale float32)

//go:noescape
func dotF32AVX2(a, b *float32, n int) float32

//go:noescape
func axpyF32AVX2(dst, x *float32, n int, alpha float32)

// avx2Backend 基于 AVX2 指令集实现无饱和 INT8 量化矩阵乘与 SIMD 激活量化。
type avx2Backend struct{}

func newAVX2Backend() Backend {
	return &avx2Backend{}
}

// Name 返回后端名称 "avx2"。
func (b *avx2Backend) Name() string {
	return "avx2"
}

// PackWeights 将权重打包为 64B 对齐的 [N, KPadded] 布局并钳制 -128 -> -127。
func (b *avx2Backend) PackWeights(src []int8, rows, cols int, transposed bool, quantMultB float32) *PackedMatrix {
	return packWeightsCommon(src, rows, cols, transposed, quantMultB)
}

// QuantizeF32 使用 AVX2 SIMD 量化每行激活至 [-127, 127]，并将 [K, KPadded) 补零。
func (b *avx2Backend) QuantizeF32(dst []int8, scales []float32, src []float32, M, K int, fixedQuantMultA float32) {
	kPadded := pad64(K)
	for m := 0; m < M; m++ {
		srcRow := src[m*K : m*K+K]
		dstRow := dst[m*kPadded : m*kPadded+kPadded]
		scale := rowQuantScale(srcRow, fixedQuantMultA)
		scales[m] = scale
		if K > 0 {
			quantizeRowAVX2(&dstRow[0], &srcRow[0], K, scale)
		}
		if K < kPadded {
			clear(dstRow[K:kPadded])
		}
	}
}

// MatMulI8 采用 2x4 寄存器分块微内核（dotI8_2x4AVX2）执行完整 INT8 矩阵乘与反量化。
func (b *avx2Backend) MatMulI8(dst []float32, a []int8, aScales []float32, bm *PackedMatrix, bias []float32, M int) {
	N := bm.N
	kPadded := bm.KPadded
	if M == 0 || N == 0 {
		return
	}
	bData := bm.Data
	quantMultB := bm.QuantMultB

	if kPadded == 0 {
		for m := 0; m < M; m++ {
			dstRow := dst[m*N : m*N+N]
			if bias != nil {
				copy(dstRow, bias[:N])
			} else {
				clear(dstRow)
			}
		}
		return
	}

	var acc8 [8]int32
	m := 0
	for ; m+1 < M; m += 2 {
		a0 := &a[m*kPadded]
		a1 := &a[(m+1)*kPadded]
		dst0 := dst[m*N : m*N+N]
		dst1 := dst[(m+1)*N : (m+1)*N+N]
		inv0 := float32(1.0) / (aScales[m] * quantMultB)
		inv1 := float32(1.0) / (aScales[m+1] * quantMultB)

		n := 0
		for ; n+3 < N; n += 4 {
			dotI8_2x4AVX2(
				a0, a1,
				&bData[n*kPadded],
				&bData[(n+1)*kPadded],
				&bData[(n+2)*kPadded],
				&bData[(n+3)*kPadded],
				kPadded,
				&acc8[0],
			)
			if bias != nil {
				b0, b1, b2, b3 := bias[n], bias[n+1], bias[n+2], bias[n+3]
				dst0[n] = float32(acc8[0])*inv0 + b0
				dst0[n+1] = float32(acc8[1])*inv0 + b1
				dst0[n+2] = float32(acc8[2])*inv0 + b2
				dst0[n+3] = float32(acc8[3])*inv0 + b3

				dst1[n] = float32(acc8[4])*inv1 + b0
				dst1[n+1] = float32(acc8[5])*inv1 + b1
				dst1[n+2] = float32(acc8[6])*inv1 + b2
				dst1[n+3] = float32(acc8[7])*inv1 + b3
			} else {
				dst0[n] = float32(acc8[0]) * inv0
				dst0[n+1] = float32(acc8[1]) * inv0
				dst0[n+2] = float32(acc8[2]) * inv0
				dst0[n+3] = float32(acc8[3]) * inv0

				dst1[n] = float32(acc8[4]) * inv1
				dst1[n+1] = float32(acc8[5]) * inv1
				dst1[n+2] = float32(acc8[6]) * inv1
				dst1[n+3] = float32(acc8[7]) * inv1
			}
		}
		for ; n < N; n++ {
			bPtr := &bData[n*kPadded]
			v0 := float32(dot1AVX2(a0, bPtr, kPadded)) * inv0
			v1 := float32(dot1AVX2(a1, bPtr, kPadded)) * inv1
			if bias != nil {
				bv := bias[n]
				v0 += bv
				v1 += bv
			}
			dst0[n] = v0
			dst1[n] = v1
		}
	}

	var acc4 [4]int32
	for ; m < M; m++ {
		aPtr := &a[m*kPadded]
		dstRow := dst[m*N : m*N+N]
		invScale := float32(1.0) / (aScales[m] * quantMultB)

		n := 0
		for ; n+3 < N; n += 4 {
			dot4AVX2(
				aPtr,
				&bData[n*kPadded],
				&bData[(n+1)*kPadded],
				&bData[(n+2)*kPadded],
				&bData[(n+3)*kPadded],
				kPadded,
				&acc4[0],
			)
			v0 := float32(acc4[0]) * invScale
			v1 := float32(acc4[1]) * invScale
			v2 := float32(acc4[2]) * invScale
			v3 := float32(acc4[3]) * invScale
			if bias != nil {
				v0 += bias[n]
				v1 += bias[n+1]
				v2 += bias[n+2]
				v3 += bias[n+3]
			}
			dstRow[n] = v0
			dstRow[n+1] = v1
			dstRow[n+2] = v2
			dstRow[n+3] = v3
		}
		for ; n < N; n++ {
			acc := dot1AVX2(aPtr, &bData[n*kPadded], kPadded)
			val := float32(acc) * invScale
			if bias != nil {
				val += bias[n]
			}
			dstRow[n] = val
		}
	}
}

// MatMulI8Shortlist 仅针对 activeIdx 指定的词表子集行执行 O(1) 切片式 AVX2 INT8 矩阵乘。
func (b *avx2Backend) MatMulI8Shortlist(dst []float32, a []int8, aScales []float32, bm *PackedMatrix, bias []float32, activeIdx []int32, M int) {
	numActive := len(activeIdx)
	kPadded := bm.KPadded
	if M == 0 || numActive == 0 {
		return
	}
	bData := bm.Data
	quantMultB := bm.QuantMultB

	if kPadded == 0 {
		for m := 0; m < M; m++ {
			dstRow := dst[m*numActive : m*numActive+numActive]
			if bias != nil {
				for i, idx := range activeIdx {
					dstRow[i] = bias[idx]
				}
			} else {
				clear(dstRow)
			}
		}
		return
	}

	var acc8 [8]int32
	m := 0
	for ; m+1 < M; m += 2 {
		a0 := &a[m*kPadded]
		a1 := &a[(m+1)*kPadded]
		dst0 := dst[m*numActive : m*numActive+numActive]
		dst1 := dst[(m+1)*numActive : (m+1)*numActive+numActive]
		inv0 := float32(1.0) / (aScales[m] * quantMultB)
		inv1 := float32(1.0) / (aScales[m+1] * quantMultB)

		i := 0
		for ; i+3 < numActive; i += 4 {
			n0 := int(activeIdx[i])
			n1 := int(activeIdx[i+1])
			n2 := int(activeIdx[i+2])
			n3 := int(activeIdx[i+3])
			dotI8_2x4AVX2(
				a0, a1,
				&bData[n0*kPadded],
				&bData[n1*kPadded],
				&bData[n2*kPadded],
				&bData[n3*kPadded],
				kPadded,
				&acc8[0],
			)
			if bias != nil {
				b0, b1, b2, b3 := bias[n0], bias[n1], bias[n2], bias[n3]
				dst0[i] = float32(acc8[0])*inv0 + b0
				dst0[i+1] = float32(acc8[1])*inv0 + b1
				dst0[i+2] = float32(acc8[2])*inv0 + b2
				dst0[i+3] = float32(acc8[3])*inv0 + b3

				dst1[i] = float32(acc8[4])*inv1 + b0
				dst1[i+1] = float32(acc8[5])*inv1 + b1
				dst1[i+2] = float32(acc8[6])*inv1 + b2
				dst1[i+3] = float32(acc8[7])*inv1 + b3
			} else {
				dst0[i] = float32(acc8[0]) * inv0
				dst0[i+1] = float32(acc8[1]) * inv0
				dst0[i+2] = float32(acc8[2]) * inv0
				dst0[i+3] = float32(acc8[3]) * inv0

				dst1[i] = float32(acc8[4]) * inv1
				dst1[i+1] = float32(acc8[5]) * inv1
				dst1[i+2] = float32(acc8[6]) * inv1
				dst1[i+3] = float32(acc8[7]) * inv1
			}
		}
		for ; i < numActive; i++ {
			n := int(activeIdx[i])
			bPtr := &bData[n*kPadded]
			v0 := float32(dot1AVX2(a0, bPtr, kPadded)) * inv0
			v1 := float32(dot1AVX2(a1, bPtr, kPadded)) * inv1
			if bias != nil {
				bv := bias[n]
				v0 += bv
				v1 += bv
			}
			dst0[i] = v0
			dst1[i] = v1
		}
	}

	var acc4 [4]int32
	for ; m < M; m++ {
		aPtr := &a[m*kPadded]
		dstRow := dst[m*numActive : m*numActive+numActive]
		invScale := float32(1.0) / (aScales[m] * quantMultB)

		i := 0
		for ; i+3 < numActive; i += 4 {
			n0 := int(activeIdx[i])
			n1 := int(activeIdx[i+1])
			n2 := int(activeIdx[i+2])
			n3 := int(activeIdx[i+3])
			dot4AVX2(
				aPtr,
				&bData[n0*kPadded],
				&bData[n1*kPadded],
				&bData[n2*kPadded],
				&bData[n3*kPadded],
				kPadded,
				&acc4[0],
			)
			v0 := float32(acc4[0]) * invScale
			v1 := float32(acc4[1]) * invScale
			v2 := float32(acc4[2]) * invScale
			v3 := float32(acc4[3]) * invScale
			if bias != nil {
				v0 += bias[n0]
				v1 += bias[n1]
				v2 += bias[n2]
				v3 += bias[n3]
			}
			dstRow[i] = v0
			dstRow[i+1] = v1
			dstRow[i+2] = v2
			dstRow[i+3] = v3
		}
		for ; i < numActive; i++ {
			n := int(activeIdx[i])
			acc := dot1AVX2(aPtr, &bData[n*kPadded], kPadded)
			val := float32(acc) * invScale
			if bias != nil {
				val += bias[n]
			}
			dstRow[i] = val
		}
	}
}
