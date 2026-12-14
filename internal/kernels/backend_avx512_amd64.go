//go:build amd64

package kernels

import "unsafe"

//go:noescape
func dotU8S8_4x4AVX512(a0, a1, a2, a3 *uint8, b0, b1, b2, b3 *int8, kPadded int, out *int32)

//go:noescape
func dot4AVX512(a *int8, b0, b1, b2, b3 *int8, kPadded int, out *int32)

//go:noescape
func dot1AVX512(a *int8, b0 *int8, kPadded int) int32

//go:noescape
func quantizeRowAVX512(dst *int8, src *float32, k int, scale float32)

//go:noescape
func dotF32AVX512(a, b *float32, n int) float32

//go:noescape
func axpyF32AVX512(dst, x *float32, n int, alpha float32)

// avx512Backend 基于 AVX-512 VNNI（VPDPBUSD）实现 INT8 量化矩阵乘与 SIMD 激活量化。
type avx512Backend struct{}

func newAVX512Backend() Backend {
	return &avx512Backend{}
}

// Name 返回后端名称 "avx512"。
func (b *avx512Backend) Name() string {
	return "avx512"
}

// PackWeights 将权重打包为 64B 对齐的 [N, KPadded] 布局并预计算 ColSum。
func (b *avx512Backend) PackWeights(src []int8, rows, cols int, transposed bool, quantMultB float32) *PackedMatrix {
	return packWeightsCommon(src, rows, cols, transposed, quantMultB)
}

// QuantizeF32 使用 AVX-512 SIMD 量化每行激活，同时异或 0x80 将有符号 [-127, 127]
// 转为无符号 [1, 255] 以供 VPDPBUSD 使用，并将 [K, KPadded) 补零。
func (b *avx512Backend) QuantizeF32(dst []int8, scales []float32, src []float32, M, K int, fixedQuantMultA float32) {
	kPadded := pad64(K)
	for m := 0; m < M; m++ {
		srcRow := src[m*K : m*K+K]
		dstRow := dst[m*kPadded : m*kPadded+kPadded]
		scale := rowQuantScale(srcRow, fixedQuantMultA)
		scales[m] = scale
		if K > 0 {
			quantizeRowAVX512(&dstRow[0], &srcRow[0], K, scale)
		}
		if K < kPadded {
			clear(dstRow[K:kPadded])
		}
	}
}

// MatMulI8 采用 4x4 寄存器分块微内核（dotU8S8_4x4AVX512）执行完整 INT8 矩阵乘，
// 扣除预计算的 ColSum[n] 还原有符号点积后执行反量化与可选偏置叠加。
func (b *avx512Backend) MatMulI8(dst []float32, a []int8, aScales []float32, bm *PackedMatrix, bias []float32, M int) {
	N := bm.N
	kPadded := bm.KPadded
	if M == 0 || N == 0 {
		return
	}
	bData := bm.Data
	colSum := bm.ColSum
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

	var acc16 [16]int32
	m := 0
	for ; m+3 < M; m += 4 {
		a0 := (*uint8)(unsafe.Pointer(&a[m*kPadded]))
		a1 := (*uint8)(unsafe.Pointer(&a[(m+1)*kPadded]))
		a2 := (*uint8)(unsafe.Pointer(&a[(m+2)*kPadded]))
		a3 := (*uint8)(unsafe.Pointer(&a[(m+3)*kPadded]))
		dst0 := dst[m*N : m*N+N]
		dst1 := dst[(m+1)*N : (m+1)*N+N]
		dst2 := dst[(m+2)*N : (m+2)*N+N]
		dst3 := dst[(m+3)*N : (m+3)*N+N]
		inv0 := float32(1.0) / (aScales[m] * quantMultB)
		inv1 := float32(1.0) / (aScales[m+1] * quantMultB)
		inv2 := float32(1.0) / (aScales[m+2] * quantMultB)
		inv3 := float32(1.0) / (aScales[m+3] * quantMultB)

		n := 0
		for ; n+3 < N; n += 4 {
			dotU8S8_4x4AVX512(
				a0, a1, a2, a3,
				&bData[n*kPadded],
				&bData[(n+1)*kPadded],
				&bData[(n+2)*kPadded],
				&bData[(n+3)*kPadded],
				kPadded,
				&acc16[0],
			)
			cs0, cs1, cs2, cs3 := colSum[n], colSum[n+1], colSum[n+2], colSum[n+3]
			if bias != nil {
				b0, b1, b2, b3 := bias[n], bias[n+1], bias[n+2], bias[n+3]
				dst0[n] = float32(acc16[0]-cs0)*inv0 + b0
				dst0[n+1] = float32(acc16[1]-cs1)*inv0 + b1
				dst0[n+2] = float32(acc16[2]-cs2)*inv0 + b2
				dst0[n+3] = float32(acc16[3]-cs3)*inv0 + b3

				dst1[n] = float32(acc16[4]-cs0)*inv1 + b0
				dst1[n+1] = float32(acc16[5]-cs1)*inv1 + b1
				dst1[n+2] = float32(acc16[6]-cs2)*inv1 + b2
				dst1[n+3] = float32(acc16[7]-cs3)*inv1 + b3

				dst2[n] = float32(acc16[8]-cs0)*inv2 + b0
				dst2[n+1] = float32(acc16[9]-cs1)*inv2 + b1
				dst2[n+2] = float32(acc16[10]-cs2)*inv2 + b2
				dst2[n+3] = float32(acc16[11]-cs3)*inv2 + b3

				dst3[n] = float32(acc16[12]-cs0)*inv3 + b0
				dst3[n+1] = float32(acc16[13]-cs1)*inv3 + b1
				dst3[n+2] = float32(acc16[14]-cs2)*inv3 + b2
				dst3[n+3] = float32(acc16[15]-cs3)*inv3 + b3
			} else {
				dst0[n] = float32(acc16[0]-cs0) * inv0
				dst0[n+1] = float32(acc16[1]-cs1) * inv0
				dst0[n+2] = float32(acc16[2]-cs2) * inv0
				dst0[n+3] = float32(acc16[3]-cs3) * inv0

				dst1[n] = float32(acc16[4]-cs0) * inv1
				dst1[n+1] = float32(acc16[5]-cs1) * inv1
				dst1[n+2] = float32(acc16[6]-cs2) * inv1
				dst1[n+3] = float32(acc16[7]-cs3) * inv1

				dst2[n] = float32(acc16[8]-cs0) * inv2
				dst2[n+1] = float32(acc16[9]-cs1) * inv2
				dst2[n+2] = float32(acc16[10]-cs2) * inv2
				dst2[n+3] = float32(acc16[11]-cs3) * inv2

				dst3[n] = float32(acc16[12]-cs0) * inv3
				dst3[n+1] = float32(acc16[13]-cs1) * inv3
				dst3[n+2] = float32(acc16[14]-cs2) * inv3
				dst3[n+3] = float32(acc16[15]-cs3) * inv3
			}
		}
		for ; n < N; n++ {
			bPtr := &bData[n*kPadded]
			cs := colSum[n]
			v0 := float32(dot1AVX512(&a[m*kPadded], bPtr, kPadded)-cs) * inv0
			v1 := float32(dot1AVX512(&a[(m+1)*kPadded], bPtr, kPadded)-cs) * inv1
			v2 := float32(dot1AVX512(&a[(m+2)*kPadded], bPtr, kPadded)-cs) * inv2
			v3 := float32(dot1AVX512(&a[(m+3)*kPadded], bPtr, kPadded)-cs) * inv3
			if bias != nil {
				bv := bias[n]
				v0 += bv
				v1 += bv
				v2 += bv
				v3 += bv
			}
			dst0[n] = v0
			dst1[n] = v1
			dst2[n] = v2
			dst3[n] = v3
		}
	}

	var acc4 [4]int32
	for ; m < M; m++ {
		aPtr := &a[m*kPadded]
		dstRow := dst[m*N : m*N+N]
		invScale := float32(1.0) / (aScales[m] * quantMultB)

		n := 0
		for ; n+3 < N; n += 4 {
			dot4AVX512(
				aPtr,
				&bData[n*kPadded],
				&bData[(n+1)*kPadded],
				&bData[(n+2)*kPadded],
				&bData[(n+3)*kPadded],
				kPadded,
				&acc4[0],
			)
			v0 := float32(acc4[0]-colSum[n]) * invScale
			v1 := float32(acc4[1]-colSum[n+1]) * invScale
			v2 := float32(acc4[2]-colSum[n+2]) * invScale
			v3 := float32(acc4[3]-colSum[n+3]) * invScale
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
			acc := dot1AVX512(aPtr, &bData[n*kPadded], kPadded) - colSum[n]
			val := float32(acc) * invScale
			if bias != nil {
				val += bias[n]
			}
			dstRow[n] = val
		}
	}
}

// MatMulI8Shortlist 仅针对 activeIdx 指定的词表子集行执行 O(1) 切片式 AVX-512 INT8 矩阵乘。
func (b *avx512Backend) MatMulI8Shortlist(dst []float32, a []int8, aScales []float32, bm *PackedMatrix, bias []float32, activeIdx []int32, M int) {
	numActive := len(activeIdx)
	kPadded := bm.KPadded
	if M == 0 || numActive == 0 {
		return
	}
	bData := bm.Data
	colSum := bm.ColSum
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

	var acc16 [16]int32
	m := 0
	for ; m+3 < M; m += 4 {
		a0 := (*uint8)(unsafe.Pointer(&a[m*kPadded]))
		a1 := (*uint8)(unsafe.Pointer(&a[(m+1)*kPadded]))
		a2 := (*uint8)(unsafe.Pointer(&a[(m+2)*kPadded]))
		a3 := (*uint8)(unsafe.Pointer(&a[(m+3)*kPadded]))
		dst0 := dst[m*numActive : m*numActive+numActive]
		dst1 := dst[(m+1)*numActive : (m+1)*numActive+numActive]
		dst2 := dst[(m+2)*numActive : (m+2)*numActive+numActive]
		dst3 := dst[(m+3)*numActive : (m+3)*numActive+numActive]
		inv0 := float32(1.0) / (aScales[m] * quantMultB)
		inv1 := float32(1.0) / (aScales[m+1] * quantMultB)
		inv2 := float32(1.0) / (aScales[m+2] * quantMultB)
		inv3 := float32(1.0) / (aScales[m+3] * quantMultB)

		i := 0
		for ; i+3 < numActive; i += 4 {
			n0 := int(activeIdx[i])
			n1 := int(activeIdx[i+1])
			n2 := int(activeIdx[i+2])
			n3 := int(activeIdx[i+3])
			dotU8S8_4x4AVX512(
				a0, a1, a2, a3,
				&bData[n0*kPadded],
				&bData[n1*kPadded],
				&bData[n2*kPadded],
				&bData[n3*kPadded],
				kPadded,
				&acc16[0],
			)
			cs0, cs1, cs2, cs3 := colSum[n0], colSum[n1], colSum[n2], colSum[n3]
			if bias != nil {
				b0, b1, b2, b3 := bias[n0], bias[n1], bias[n2], bias[n3]
				dst0[i] = float32(acc16[0]-cs0)*inv0 + b0
				dst0[i+1] = float32(acc16[1]-cs1)*inv0 + b1
				dst0[i+2] = float32(acc16[2]-cs2)*inv0 + b2
				dst0[i+3] = float32(acc16[3]-cs3)*inv0 + b3

				dst1[i] = float32(acc16[4]-cs0)*inv1 + b0
				dst1[i+1] = float32(acc16[5]-cs1)*inv1 + b1
				dst1[i+2] = float32(acc16[6]-cs2)*inv1 + b2
				dst1[i+3] = float32(acc16[7]-cs3)*inv1 + b3

				dst2[i] = float32(acc16[8]-cs0)*inv2 + b0
				dst2[i+1] = float32(acc16[9]-cs1)*inv2 + b1
				dst2[i+2] = float32(acc16[10]-cs2)*inv2 + b2
				dst2[i+3] = float32(acc16[11]-cs3)*inv2 + b3

				dst3[i] = float32(acc16[12]-cs0)*inv3 + b0
				dst3[i+1] = float32(acc16[13]-cs1)*inv3 + b1
				dst3[i+2] = float32(acc16[14]-cs2)*inv3 + b2
				dst3[i+3] = float32(acc16[15]-cs3)*inv3 + b3
			} else {
				dst0[i] = float32(acc16[0]-cs0) * inv0
				dst0[i+1] = float32(acc16[1]-cs1) * inv0
				dst0[i+2] = float32(acc16[2]-cs2) * inv0
				dst0[i+3] = float32(acc16[3]-cs3) * inv0

				dst1[i] = float32(acc16[4]-cs0) * inv1
				dst1[i+1] = float32(acc16[5]-cs1) * inv1
				dst1[i+2] = float32(acc16[6]-cs2) * inv1
				dst1[i+3] = float32(acc16[7]-cs3) * inv1

				dst2[i] = float32(acc16[8]-cs0) * inv2
				dst2[i+1] = float32(acc16[9]-cs1) * inv2
				dst2[i+2] = float32(acc16[10]-cs2) * inv2
				dst2[i+3] = float32(acc16[11]-cs3) * inv2

				dst3[i] = float32(acc16[12]-cs0) * inv3
				dst3[i+1] = float32(acc16[13]-cs1) * inv3
				dst3[i+2] = float32(acc16[14]-cs2) * inv3
				dst3[i+3] = float32(acc16[15]-cs3) * inv3
			}
		}
		for ; i < numActive; i++ {
			n := int(activeIdx[i])
			bPtr := &bData[n*kPadded]
			cs := colSum[n]
			v0 := float32(dot1AVX512(&a[m*kPadded], bPtr, kPadded)-cs) * inv0
			v1 := float32(dot1AVX512(&a[(m+1)*kPadded], bPtr, kPadded)-cs) * inv1
			v2 := float32(dot1AVX512(&a[(m+2)*kPadded], bPtr, kPadded)-cs) * inv2
			v3 := float32(dot1AVX512(&a[(m+3)*kPadded], bPtr, kPadded)-cs) * inv3
			if bias != nil {
				bv := bias[n]
				v0 += bv
				v1 += bv
				v2 += bv
				v3 += bv
			}
			dst0[i] = v0
			dst1[i] = v1
			dst2[i] = v2
			dst3[i] = v3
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
			dot4AVX512(
				aPtr,
				&bData[n0*kPadded],
				&bData[n1*kPadded],
				&bData[n2*kPadded],
				&bData[n3*kPadded],
				kPadded,
				&acc4[0],
			)
			v0 := float32(acc4[0]-colSum[n0]) * invScale
			v1 := float32(acc4[1]-colSum[n1]) * invScale
			v2 := float32(acc4[2]-colSum[n2]) * invScale
			v3 := float32(acc4[3]-colSum[n3]) * invScale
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
			acc := dot1AVX512(aPtr, &bData[n*kPadded], kPadded) - colSum[n]
			val := float32(acc) * invScale
			if bias != nil {
				val += bias[n]
			}
			dstRow[i] = val
		}
	}
}
