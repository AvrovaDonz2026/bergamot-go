package kernels

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestParallelMatMulI8Parity(t *testing.T) {
	backends := availableBackends(t)
	if len(backends) == 0 {
		t.Fatal("no available backends")
	}

	type testCase struct {
		name string
		M    int
		N    int
		K    int
	}
	cases := []testCase{
		// 小矩阵（M*N*K < 2,000,000）：触发串行快路径
		{name: "SmallSerialFastPath", M: 1, N: 512, K: 512},
		// N 维切分（M == 1，Decoder GEMV / 大词表投影）
		{name: "NShard_M1_Aligned", M: 1, N: 4096, K: 512},
		{name: "NShard_M1_UnalignedN_UnalignedK", M: 1, N: 4103, K: 515},
		// N 维切分（1 < M < threads*4，微批前向）
		{name: "NShard_M2_Aligned", M: 2, N: 2048, K: 512},
		{name: "NShard_M3_Unaligned", M: 3, N: 1501, K: 513},
		{name: "NShard_M4_Aligned", M: 4, N: 1024, K: 512},
		{name: "NShard_M5_Unaligned", M: 5, N: 1001, K: 517},
		// M 维切分（M >= threads*4，Encoder GEMM）
		{name: "MShard_M16_Exact", M: 16, N: 512, K: 512},
		{name: "MShard_M32_LargeFFN", M: 32, N: 2048, K: 512},
		{name: "MShard_M37_Remainder", M: 37, N: 512, K: 512},
		{name: "MShard_M64_Encoder", M: 64, N: 512, K: 512},
		// 边界情况：N <= nShardAlign（48）但总 MACs >= 2,000,000，应安全退回单分片
		{name: "Edge_SmallN_HugeK", M: 1, N: 32, K: 70000},
	}

	threadCounts := []int{1, 2, 4, 8}

	for _, b := range backends {
		b := b
		t.Run(b.Name(), func(t *testing.T) {
			rng := rand.New(rand.NewSource(20261214))

			for _, tc := range cases {
				tc := tc
				t.Run(tc.name, func(t *testing.T) {
					wRaw := make([]int8, tc.N*tc.K)
					for i := range wRaw {
						wRaw[i] = int8(rng.Intn(255) - 127)
					}
					w := b.PackWeights(wRaw, tc.N, tc.K, false, 64.0)

					aF32 := make([]float32, tc.M*tc.K)
					for i := range aF32 {
						aF32[i] = (rng.Float32()*2 - 1) * 3.0
					}
					aQ := Align64Int8(tc.M * w.KPadded)
					aScales := make([]float32, tc.M)
					b.QuantizeF32(aQ, aScales, aF32, tc.M, tc.K, 0)

					biasVec := make([]float32, tc.N)
					for i := range biasVec {
						biasVec[i] = (rng.Float32()*2 - 1) * 0.5
					}

					for _, withBias := range []bool{false, true} {
						var bias []float32
						if withBias {
							bias = biasVec
						}

						want := make([]float32, tc.M*tc.N)
						b.MatMulI8(want, aQ, aScales, w, bias, tc.M)

						for _, threads := range threadCounts {
							got := make([]float32, tc.M*tc.N)
							// 预填哨兵值，确保所有位置均被正确覆盖
							for i := range got {
								got[i] = float32(math.NaN())
							}
							ParallelMatMulI8(b, got, aQ, aScales, w, bias, tc.M, threads)

							for i := range want {
								if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
									row := i / tc.N
									col := i % tc.N
									t.Fatalf("backend=%s case=%s bias=%v threads=%d mismatch at (%d,%d): got=%g (%#x), want=%g (%#x)",
										b.Name(), tc.name, withBias, threads,
										row, col, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
								}
							}
						}
					}
				})
			}
		})
	}
}

func TestParallelMatMulI8EdgeCases(t *testing.T) {
	b := Default
	w := b.PackWeights([]int8{1, 2, 3, 4}, 2, 2, false, 1.0)
	a := Align64Int8(w.KPadded)
	scales := []float32{1.0}
	dst := make([]float32, 2)

	// M == 0 / w == nil / threads <= 0 均不应 panic
	ParallelMatMulI8(b, dst, a, scales, w, nil, 0, 4)
	ParallelMatMulI8(b, dst, a, scales, nil, nil, 1, 4)
	ParallelMatMulI8(nil, dst, a, scales, w, nil, 1, 0)
	ParallelMatMulI8(b, dst, a, scales, w, nil, 1, -2)

	want := make([]float32, 2)
	b.MatMulI8(want, a, scales, w, nil, 1)
	for i := range want {
		if math.Float32bits(dst[i]) != math.Float32bits(want[i]) {
			t.Fatalf("edge fallback mismatch at %d: got=%g want=%g", i, dst[i], want[i])
		}
	}
}

func BenchmarkParallelMatMulI8(b *testing.B) {
	backend := Default
	rng := rand.New(rand.NewSource(42))

	shapes := []struct {
		name string
		M    int
		N    int
		K    int
	}{
		// Encoder 大 M GEMM（触发 M 维 4 行对齐切分）
		{name: "EncoderGEMM_M64_N2048_K512", M: 64, N: 2048, K: 512},
		// Decoder 全词表 GEMV（触发 N 维 48 行 / 192B 缓存行对齐切分）
		{name: "DecoderVocabGEMV_M1_N32000_K512", M: 1, N: 32000, K: 512},
		// Decoder 微批全词表 GEMM（M=4，触发 N 维切分 + 4×6/4×4 GEMM 微内核）
		{name: "DecoderVocabMicroBatch_M4_N32000_K512", M: 4, N: 32000, K: 512},
	}

	for _, s := range shapes {
		wRaw := make([]int8, s.N*s.K)
		for i := range wRaw {
			wRaw[i] = int8(rng.Intn(255) - 127)
		}
		w := backend.PackWeights(wRaw, s.N, s.K, false, 64.0)

		aF32 := make([]float32, s.M*s.K)
		for i := range aF32 {
			aF32[i] = (rng.Float32()*2 - 1) * 2.0
		}
		aQ := Align64Int8(s.M * w.KPadded)
		aScales := make([]float32, s.M)
		backend.QuantizeF32(aQ, aScales, aF32, s.M, s.K, 0)

		bias := make([]float32, s.N)
		for i := range bias {
			bias[i] = (rng.Float32()*2 - 1) * 0.1
		}
		dst := make([]float32, s.M*s.N)

		for _, threads := range []int{1, 2, 4, 8} {
			name := fmt.Sprintf("%s/%s/T%d", backend.Name(), s.name, threads)
			b.Run(name, func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					ParallelMatMulI8(backend, dst, aQ, aScales, w, bias, s.M, threads)
				}
			})
		}
	}
}
