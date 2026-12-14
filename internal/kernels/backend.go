// Package kernels 提供纯 Go（CGO_ENABLED=0）的 INT8 量化矩阵乘法与 F32 向量计算内核，
// 支持 AVX-512 VNNI、AVX2、ARM64 NEON DotProd 与通用标量（generic）四种后端，并在启动时自动检测 CPU 特性进行分发。
//
// # 权重布局与 O(1) Lexical Shortlist 切片
//
// 所有权重矩阵经 PackWeights 打包为 64-byte 对齐的 [N, KPadded] 行优先布局（PackedMatrix）：
//   - N 为输出神经元数（或词表大小），每行对应一个独立的输出神经元权重向量；
//   - KPadded = (K + 63) &^ 63，将内积维 K 向上补齐至 64 字节倍数并补零，满足 AVX-512（64B/次）、
//     AVX2（32B/次）与 NEON（16B/次）的无尾部对齐向量加载需求；
//   - 因为每行独立且起始地址天然 64B 对齐，推理阶段在输出投影层使用 Lexical Shortlist 时，
//     仅需按 activeIdx 中的词表下标直接偏移 &Data[n*KPadded] 即可完成 O(1) 零拷贝切片计算，
//     无需重新打包或拷贝权重矩阵。
package kernels

// PackedMatrix 存储按 64 字节对齐并按 64 字节补齐的 INT8 权重矩阵，
// 内存布局为 [N, KPadded] 行优先（每一行对应一个输出神经元）。
type PackedMatrix struct {
	Data       []int8  // 64B 对齐，形状 [N, KPadded] 行优先，值域已钳制至 [-127, 127]
	ColSum     []int32 // 长度 N，预计算 128 * sum_k(Data[n, k])，供 AVX-512 VNNI 零点偏移校正使用
	N, K       int     // N: 输出行数，K: 原始内积维长度
	KPadded    int     // (K + 63) &^ 63，64B 对齐后的内积维步长
	QuantMultB float32 // 权重矩阵的静态量化缩放系数
}

// Backend 定义 INT8 量化矩阵乘法与激活量化的硬件后端接口。
type Backend interface {
	// Name 返回后端名称（"avx512"、"avx2"、"neon" 或 "generic"）。
	Name() string
	// PackWeights 将源 INT8 权重矩阵打包为 64B 对齐的 [N, KPadded] 布局。
	// 当 transposed==false 时，src 形状为 [N, K]（如 Wemb）；
	// 当 transposed==true 时，src 形状为 [K, N]（如 Marian W1/W2/Wq/Wk/Wv/Wo），打包时转置为 [N, KPadded]。
	// 打包过程会将所有 -128 钳制为 -127，以保证 AVX2 VPMADDUBSW 绝对无饱和溢出，并同步预计算 ColSum。
	PackWeights(src []int8, rows, cols int, transposed bool, quantMultB float32) *PackedMatrix
	// QuantizeF32 将形状 [M, K] 的 float32 激活量化为 [M, KPadded] 的 int8（超出 K 的尾部清零）。
	// 若 fixedQuantMultA > 0，则对所有行使用该静态缩放系数（Marian 静态 QuantMultA）；
	// 否则按行动态计算 scale = 127.0 / maxAbs。实际使用的每行缩放系数写入 scales[m]。
	QuantizeF32(dst []int8, scales []float32, src []float32, M, K int, fixedQuantMultA float32)
	// MatMulI8 计算量化矩阵乘并反量化加偏置：
	// dst[M, N] = (A_q * B^T) / (aScales[m] * b.QuantMultB) + bias[n]（bias 可为 nil）。
	MatMulI8(dst []float32, a []int8, aScales []float32, b *PackedMatrix, bias []float32, M int)
	// MatMulI8Shortlist 仅对 B 中由 activeIdx 指定的输出行计算量化矩阵乘（Lexical Shortlist），
	// 结果写入 dst[M, len(activeIdx)]（bias 可为 nil）。
	MatMulI8Shortlist(dst []float32, a []int8, aScales []float32, b *PackedMatrix, bias []float32, activeIdx []int32, M int)
}

// pad64 将 k 向上对齐到 64 的整数倍。
func pad64(k int) int {
	return (k + 63) &^ 63
}

// rowQuantScale 计算单行 float32 激活的量化缩放因子：
// 若 fixedQuantMultA > 0 则直接返回该静态值；否则 4 路展开扫描行内最大绝对值并返回 127.0 / maxAbs。
func rowQuantScale(srcRow []float32, fixedQuantMultA float32) float32 {
	if fixedQuantMultA > 0 {
		return fixedQuantMultA
	}
	var m0, m1, m2, m3 float32
	n := len(srcRow)
	i := 0
	for ; i+3 < n; i += 4 {
		v0 := srcRow[i]
		if v0 < 0 {
			v0 = -v0
		}
		if v0 > m0 {
			m0 = v0
		}
		v1 := srcRow[i+1]
		if v1 < 0 {
			v1 = -v1
		}
		if v1 > m1 {
			m1 = v1
		}
		v2 := srcRow[i+2]
		if v2 < 0 {
			v2 = -v2
		}
		if v2 > m2 {
			m2 = v2
		}
		v3 := srcRow[i+3]
		if v3 < 0 {
			v3 = -v3
		}
		if v3 > m3 {
			m3 = v3
		}
	}
	if m1 > m0 {
		m0 = m1
	}
	if m3 > m2 {
		m2 = m3
	}
	if m2 > m0 {
		m0 = m2
	}
	for ; i < n; i++ {
		v := srcRow[i]
		if v < 0 {
			v = -v
		}
		if v > m0 {
			m0 = v
		}
	}
	if m0 == 0 {
		return 1.0
	}
	return 127.0 / m0
}

// packWeightsCommon 将源 INT8 权重打包为标准 [N, KPadded] 64B 对齐布局，
// 钳制 -128 -> -127，并预计算每行 ColSum[n] = 128 * sum_k(Data[n, k])。
func packWeightsCommon(src []int8, rows, cols int, transposed bool, quantMultB float32) *PackedMatrix {
	var N, K int
	if transposed {
		K = rows
		N = cols
	} else {
		N = rows
		K = cols
	}
	kPadded := pad64(K)
	data := Align64Int8(N * kPadded)
	colSum := make([]int32, N)

	if transposed {
		// src 为 [K, N] 行优先，转置写入 [N, kPadded]
		for n := 0; n < N; n++ {
			dstRow := data[n*kPadded : n*kPadded+K]
			var sum int32
			for k := 0; k < K; k++ {
				v := src[k*N+n]
				if v == -128 {
					v = -127
				}
				dstRow[k] = v
				sum += int32(v)
			}
			colSum[n] = sum << 7 // 128 * sum
		}
	} else {
		// src 为 [N, K] 行优先
		for n := 0; n < N; n++ {
			srcRow := src[n*K : n*K+K]
			dstRow := data[n*kPadded : n*kPadded+K]
			var sum int32
			for k := 0; k < K; k++ {
				v := srcRow[k]
				if v == -128 {
					v = -127
				}
				dstRow[k] = v
				sum += int32(v)
			}
			colSum[n] = sum << 7 // 128 * sum
		}
	}

	return &PackedMatrix{
		Data:       data,
		ColSum:     colSum,
		N:          N,
		K:          K,
		KPadded:    kPadded,
		QuantMultB: quantMultB,
	}
}

// quantizeF32Common 是标量零分配量化实现，将 src [M, K] 量化至 dst [M, KPadded]。
// 当 xorMask != 0（如 AVX-512 VNNI 使用 0x80）时，对每个量化字节异或 xorMask，
// 将有符号 [-127, 127] 映射为无符号 [1, 255]；超出 K 的补齐区域清零。
func quantizeF32Common(dst []int8, scales []float32, src []float32, M, K int, fixedQuantMultA float32, xorMask uint8) {
	kPadded := pad64(K)
	for m := 0; m < M; m++ {
		srcRow := src[m*K : m*K+K]
		dstRow := dst[m*kPadded : m*kPadded+kPadded]

		scale := rowQuantScale(srcRow, fixedQuantMultA)
		scales[m] = scale

		if xorMask == 0 {
			for k, x := range srcRow {
				v := x * scale
				if v >= 127.0 {
					dstRow[k] = 127
				} else if v <= -127.0 {
					dstRow[k] = -127
				} else if v >= 0 {
					dstRow[k] = int8(v + 0.5)
				} else {
					dstRow[k] = int8(v - 0.5)
				}
			}
		} else {
			for k, x := range srcRow {
				v := x * scale
				var q int8
				if v >= 127.0 {
					q = 127
				} else if v <= -127.0 {
					q = -127
				} else if v >= 0 {
					q = int8(v + 0.5)
				} else {
					q = int8(v - 0.5)
				}
				dstRow[k] = int8(uint8(q) ^ xorMask)
			}
		}

		// 将 [K, kPadded) 区间清零，避免复用缓冲区残留脏数据（权重 B 在该区间亦为 0）。
		if K < kPadded {
			clear(dstRow[K:kPadded])
		}
	}
}
