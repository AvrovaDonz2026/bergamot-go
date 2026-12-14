//go:build arm64

package kernels

//go:noescape
func dotI8x4NEONBase(a, b0, b1, b2, b3 *int8, kPadded int, out *int32)

//go:noescape
func dotI8x1NEONBase(a, b *int8, kPadded int) int32

// neonBaseBackend 基于 ARMv8.0 基准 NEON（SMULL/SMULL2 + SADALP）实现 INT8 量化矩阵乘后端。
// 无需 FEAT_DotProd 或 FEAT_I8MM，可在所有 ARM64 处理器（如 Cortex-A53 / Cortex-A72）上运行，
// 并复用同样基于 ARMv8.0 NEON 的 quantizeRowNEON 量化内核。
type neonBaseBackend struct{}

func newNEONBaseBackend() Backend {
	return &neonBaseBackend{}
}

// Name 返回后端名称 "neon-base"。
func (b *neonBaseBackend) Name() string {
	return "neon-base"
}

// PackWeights 将权重打包为 64B 对齐的 [N, KPadded] 布局并钳制 -128 -> -127。
func (b *neonBaseBackend) PackWeights(src []int8, rows, cols int, transposed bool, quantMultB float32) *PackedMatrix {
	return packWeightsCommon(src, rows, cols, transposed, quantMultB)
}

// QuantizeF32 复用 ARMv8.0 NEON SIMD 量化每行激活至 [-127, 127]，并将 [K, KPadded) 补零。
func (b *neonBaseBackend) QuantizeF32(dst []int8, scales []float32, src []float32, M, K int, fixedQuantMultA float32) {
	kPadded := pad64(K)
	for m := 0; m < M; m++ {
		srcRow := src[m*K : m*K+K]
		dstRow := dst[m*kPadded : m*kPadded+kPadded]
		scale := rowQuantScale(srcRow, fixedQuantMultA)
		scales[m] = scale
		if K > 0 {
			quantizeRowNEON(&dstRow[0], &srcRow[0], K, scale)
		}
		if K < kPadded {
			clear(dstRow[K:kPadded])
		}
	}
}

// MatMulI8 使用 ARMv8.0 NEON 1x4 展开微内核（dotI8x4NEONBase）与尾列内核（dotI8x1NEONBase）
// 执行完整 INT8 矩阵乘、反量化及偏置累加。
func (b *neonBaseBackend) MatMulI8(dst []float32, a []int8, aScales []float32, bm *PackedMatrix, bias []float32, M int) {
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

	var acc4 [4]int32
	for m := 0; m < M; m++ {
		aPtr := &a[m*kPadded]
		dstRow := dst[m*N : m*N+N]
		invScale := float32(1.0) / (aScales[m] * quantMultB)

		n := 0
		for ; n+3 < N; n += 4 {
			dotI8x4NEONBase(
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
			acc := dotI8x1NEONBase(aPtr, &bData[n*kPadded], kPadded)
			val := float32(acc) * invScale
			if bias != nil {
				val += bias[n]
			}
			dstRow[n] = val
		}
	}
}

// MatMulI8Shortlist 仅针对 activeIdx 指定的词表子集行执行 O(1) 切片式 ARMv8.0 NEON 矩阵乘。
func (b *neonBaseBackend) MatMulI8Shortlist(dst []float32, a []int8, aScales []float32, bm *PackedMatrix, bias []float32, activeIdx []int32, M int) {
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

	var acc4 [4]int32
	for m := 0; m < M; m++ {
		aPtr := &a[m*kPadded]
		dstRow := dst[m*numActive : m*numActive+numActive]
		invScale := float32(1.0) / (aScales[m] * quantMultB)

		i := 0
		for ; i+3 < numActive; i += 4 {
			n0 := int(activeIdx[i])
			n1 := int(activeIdx[i+1])
			n2 := int(activeIdx[i+2])
			n3 := int(activeIdx[i+3])
			dotI8x4NEONBase(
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
			acc := dotI8x1NEONBase(aPtr, &bData[n*kPadded], kPadded)
			val := float32(acc) * invScale
			if bias != nil {
				val += bias[n]
			}
			dstRow[i] = val
		}
	}
}
