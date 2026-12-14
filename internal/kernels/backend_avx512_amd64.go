//go:build amd64

package kernels

import "unsafe"

//go:noescape
func gemvU8S8AVX512(a *uint8, b *int8, colSum *int32, bias *float32, dst *float32, n, kPadded int, invScale float32)

//go:noescape
func gemm4xNAVX512(a *uint8, b *int8, colSum *int32, bias *float32, dst *float32, invScales *float32, n, kPadded int)

//go:noescape
func gemvShortlistAVX512(a *uint8, b *int8, colSum *int32, bias *float32, dst *float32, activeIdx *int32, numActive, kPadded int, invScale float32)

//go:noescape
func gemm4xShortlistAVX512(a *uint8, b *int8, colSum *int32, bias *float32, dst *float32, invScales *float32, activeIdx *int32, numActive, kPadded int)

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

// MatMulI8 采用融合汇编内核执行完整 INT8 矩阵乘：
//   - M >= 4 时按 4 行条带调用 4×6 寄存器分块 gemm4xNAVX512，将整个 N 循环与 ColSum/反量化/偏置尾声下沉至汇编；
//   - M == 1 及 M%4 余数行调用 8 行分块 2× K 展开融合 GEMV（gemvU8S8AVX512），彻底消除内层 Go->Asm 调用开销。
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

	var biasPtr *float32
	if bias != nil {
		biasPtr = &bias[0]
	}
	bPtr := &bData[0]
	colSumPtr := &colSum[0]

	var inv4 [4]float32
	m := 0
	for ; m+3 < M; m += 4 {
		inv4[0] = float32(1.0) / (aScales[m] * quantMultB)
		inv4[1] = float32(1.0) / (aScales[m+1] * quantMultB)
		inv4[2] = float32(1.0) / (aScales[m+2] * quantMultB)
		inv4[3] = float32(1.0) / (aScales[m+3] * quantMultB)
		gemm4xNAVX512(
			(*uint8)(unsafe.Pointer(&a[m*kPadded])),
			bPtr,
			colSumPtr,
			biasPtr,
			&dst[m*N],
			&inv4[0],
			N,
			kPadded,
		)
	}

	for ; m < M; m++ {
		invScale := float32(1.0) / (aScales[m] * quantMultB)
		gemvU8S8AVX512(
			(*uint8)(unsafe.Pointer(&a[m*kPadded])),
			bPtr,
			colSumPtr,
			biasPtr,
			&dst[m*N],
			N,
			kPadded,
			invScale,
		)
	}
}

// MatMulI8Shortlist 仅针对 activeIdx 指定的词表子集行执行 O(1) 融合汇编 AVX-512 INT8 矩阵乘。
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

	var biasPtr *float32
	if bias != nil {
		biasPtr = &bias[0]
	}
	bPtr := &bData[0]
	colSumPtr := &colSum[0]
	activePtr := &activeIdx[0]

	var inv4 [4]float32
	m := 0
	for ; m+3 < M; m += 4 {
		inv4[0] = float32(1.0) / (aScales[m] * quantMultB)
		inv4[1] = float32(1.0) / (aScales[m+1] * quantMultB)
		inv4[2] = float32(1.0) / (aScales[m+2] * quantMultB)
		inv4[3] = float32(1.0) / (aScales[m+3] * quantMultB)
		gemm4xShortlistAVX512(
			(*uint8)(unsafe.Pointer(&a[m*kPadded])),
			bPtr,
			colSumPtr,
			biasPtr,
			&dst[m*numActive],
			&inv4[0],
			activePtr,
			numActive,
			kPadded,
		)
	}

	for ; m < M; m++ {
		invScale := float32(1.0) / (aScales[m] * quantMultB)
		gemvShortlistAVX512(
			(*uint8)(unsafe.Pointer(&a[m*kPadded])),
			bPtr,
			colSumPtr,
			biasPtr,
			&dst[m*numActive],
			activePtr,
			numActive,
			kPadded,
			invScale,
		)
	}
}
