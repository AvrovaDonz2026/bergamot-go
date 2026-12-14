//go:build arm64

package kernels

import (
	"fmt"
	"math/rand"
	"testing"
)

// arm64AvailableBackends 返回当前 ARM64 CPU 上全部可用的后端（含 i8mm / neon / neon-base / generic）。
func arm64AvailableBackends(t *testing.T) []Backend {
	t.Helper()
	var list []Backend
	for _, name := range []string{"generic", "neon-base", "neon", "i8mm"} {
		b, err := SelectBackend(name)
		if err == nil {
			list = append(list, b)
		}
	}
	return list
}

func scalarDotI8(a, b []int8) int32 {
	var sum int32
	for i := range a {
		sum += int32(a[i]) * int32(b[i])
	}
	return sum
}

// TestARM64ThreeTierDispatch 验证 ARM64 三层后端分发逻辑（i8mm -> neon -> neon-base）
// 以及 SelectBackend 对所有名称的支持与错误处理。
func TestARM64ThreeTierDispatch(t *testing.T) {
	wantDefault := "neon-base"
	if hasARM64I8MM() {
		wantDefault = "i8mm"
	} else if hasNEONDotProd() {
		wantDefault = "neon"
	}
	t.Logf("CPU features: HasI8MM=%v, HasASIMDDP=%v -> Default=%s", hasARM64I8MM(), hasNEONDotProd(), Default.Name())

	if Default.Name() != wantDefault {
		t.Fatalf("Default.Name() = %q, want %q", Default.Name(), wantDefault)
	}

	if b, err := SelectBackend("neon-base"); err != nil || b.Name() != "neon-base" {
		t.Fatalf("SelectBackend(neon-base) = (%v, %v), want neon-base", b, err)
	}

	if b, err := SelectBackend("i8mm"); hasARM64I8MM() {
		if err != nil || b.Name() != "i8mm" {
			t.Fatalf("SelectBackend(i8mm) = (%v, %v), want i8mm", b, err)
		}
	} else if err == nil {
		t.Fatalf("SelectBackend(i8mm) unexpectedly succeeded without HasI8MM")
	}

	if b, err := SelectBackend("neon"); hasNEONDotProd() {
		if err != nil || b.Name() != "neon" {
			t.Fatalf("SelectBackend(neon) = (%v, %v), want neon", b, err)
		}
	} else if err == nil {
		t.Fatalf("SelectBackend(neon) unexpectedly succeeded without HasASIMDDP")
	}
}

// TestARM64MicrokernelsExact 直接测试 dotI8_4x4I8MM、dotI8x4NEONBase、dotI8x1NEONBase
// 在随机输入与极值（含 127/-127/-128 防溢出边界）下与标量 int32 精确一致。
func TestARM64MicrokernelsExact(t *testing.T) {
	rng := rand.New(rand.NewSource(20261214))

	// 1. ARMv8.0 基准 NEON 微内核（所有 ARM64 CPU 恒运行）
	for _, k := range []int{0, 16, 32, 64, 128, 320, 1536} {
		a := Align64Int8(max(k, 16))
		b := [4][]int8{
			Align64Int8(max(k, 16)),
			Align64Int8(max(k, 16)),
			Align64Int8(max(k, 16)),
			Align64Int8(max(k, 16)),
		}
		for i := 0; i < k; i++ {
			a[i] = int8(rng.Intn(255) - 127)
			for r := 0; r < 4; r++ {
				b[r][i] = int8(rng.Intn(255) - 127)
			}
		}

		var out4 [4]int32
		dotI8x4NEONBase(&a[0], &b[0][0], &b[1][0], &b[2][0], &b[3][0], k, &out4[0])
		for r := 0; r < 4; r++ {
			want := scalarDotI8(a[:k], b[r][:k])
			if out4[r] != want {
				t.Fatalf("dotI8x4NEONBase(k=%d)[%d] = %d, want %d", k, r, out4[r], want)
			}
			got1 := dotI8x1NEONBase(&a[0], &b[r][0], k)
			if got1 != want {
				t.Fatalf("dotI8x1NEONBase(k=%d)[%d] = %d, want %d", k, r, got1, want)
			}
		}
	}

	// 极值无溢出验证（全 127 / 全 -128 乘积，验证 SMULL + SADALP 绝不发生 int16 溢出）
	{
		const k = 1536
		aPos := Align64Int8(k)
		aNeg := Align64Int8(k)
		bPos := Align64Int8(k)
		bNeg := Align64Int8(k)
		for i := 0; i < k; i++ {
			aPos[i] = 127
			aNeg[i] = -128
			bPos[i] = 127
			bNeg[i] = -128
		}
		var out4 [4]int32
		dotI8x4NEONBase(&aNeg[0], &bNeg[0], &bPos[0], &bNeg[0], &bPos[0], k, &out4[0])
		wantNegNeg := int32(k) * (-128) * (-128)
		wantNegPos := int32(k) * (-128) * 127
		if out4[0] != wantNegNeg || out4[1] != wantNegPos || out4[2] != wantNegNeg || out4[3] != wantNegPos {
			t.Fatalf("dotI8x4NEONBase extreme overflow check failed: got %v, want [%d %d %d %d]",
				out4, wantNegNeg, wantNegPos, wantNegNeg, wantNegPos)
		}
		if got := dotI8x1NEONBase(&aPos[0], &bPos[0], k); got != int32(k)*127*127 {
			t.Fatalf("dotI8x1NEONBase extreme check = %d, want %d", got, int32(k)*127*127)
		}
	}

	// 2. ARMv8.6 I8MM (SMMLA) 4x4 微内核（含 8B 尾部与 16B 主循环）
	if hasARM64I8MM() {
		for _, k := range []int{0, 8, 16, 24, 64, 128, 320, 1536} {
			var a, b [4][]int8
			for r := 0; r < 4; r++ {
				a[r] = Align64Int8(max(k, 16))
				b[r] = Align64Int8(max(k, 16))
				for i := 0; i < k; i++ {
					a[r][i] = int8(rng.Intn(256) - 128)
					b[r][i] = int8(rng.Intn(256) - 128)
				}
			}
			var out16 [16]int32
			dotI8_4x4I8MM(
				&a[0][0], &a[1][0], &a[2][0], &a[3][0],
				&b[0][0], &b[1][0], &b[2][0], &b[3][0],
				k, &out16[0],
			)
			for m := 0; m < 4; m++ {
				for n := 0; n < 4; n++ {
					want := scalarDotI8(a[m][:k], b[n][:k])
					if out16[m*4+n] != want {
						t.Fatalf("dotI8_4x4I8MM(k=%d)[%d,%d] = %d, want %d", k, m, n, out16[m*4+n], want)
					}
				}
			}
		}
	}
}

// TestARM64BackendsBitExact 验证全部可用 ARM64 后端（i8mm / neon / neon-base）
// 在相同量化输入下与 generic 后端的 MatMulI8 和 MatMulI8Shortlist 结果逐位一致（bit-for-bit）。
func TestARM64BackendsBitExact(t *testing.T) {
	backends := arm64AvailableBackends(t)
	oracle := newGenericBackend()
	t.Logf("Testing %d ARM64 backends: %v", len(backends), func() []string {
		names := make([]string, len(backends))
		for i, b := range backends {
			names[i] = b.Name()
		}
		return names
	}())

	cases := []struct {
		name            string
		M, K, N         int
		transposed      bool
		withBias        bool
		fixedQuantMultA float32
	}{
		{"small_M1_K1_N1", 1, 1, 1, false, true, 0},
		{"tail_M3_K15_N5", 3, 15, 5, true, true, 0},
		{"block4x4_M4_K64_N4", 4, 64, 4, false, true, 0},
		{"block4x4_nobias_M4_K65_N8", 4, 65, 8, true, false, 32.0},
		{"mixed_M5_K300_N13", 5, 300, 13, true, true, 0},
		{"mixed_M7_K384_N19", 7, 384, 19, false, true, 64.0},
		{"marian_M8_K512_N67", 8, 512, 67, true, true, 0},
		{"marian_M4_K1536_N37", 4, 1536, 37, true, false, 0},
	}

	rng := rand.New(rand.NewSource(424242))
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var srcRows, srcCols int
			if tc.transposed {
				srcRows, srcCols = tc.K, tc.N
			} else {
				srcRows, srcCols = tc.N, tc.K
			}
			weights := make([]int8, srcRows*srcCols)
			for i := range weights {
				weights[i] = int8(rng.Intn(256) - 128)
			}
			srcA := make([]float32, tc.M*tc.K)
			for i := range srcA {
				srcA[i] = float32(rng.NormFloat64() * 3.0)
			}
			var bias []float32
			if tc.withBias {
				bias = make([]float32, tc.N)
				for i := range bias {
					bias[i] = float32(rng.NormFloat64() * 0.5)
				}
			}

			quantMultB := float32(127.0 / 2.5)
			kPadded := pad64(tc.K)

			// 使用相同的量化激活，严格检验 MatMulI8 与 MatMulI8Shortlist 逐位一致
			pmOracle := oracle.PackWeights(weights, srcRows, srcCols, tc.transposed, quantMultB)
			aQuant := Align64Int8(tc.M * kPadded)
			aScales := make([]float32, tc.M)
			oracle.QuantizeF32(aQuant, aScales, srcA, tc.M, tc.K, tc.fixedQuantMultA)

			wantFull := make([]float32, tc.M*tc.N)
			oracle.MatMulI8(wantFull, aQuant, aScales, pmOracle, bias, tc.M)

			// 构造 shortlist 下标（覆盖 <4、==4、>4 且非 4 倍数）
			shortLen := tc.N
			if shortLen > 7 {
				shortLen = 7
			}
			activeIdx := make([]int32, shortLen)
			for i := 0; i < shortLen; i++ {
				activeIdx[i] = int32((i*3 + 1) % tc.N)
			}
			wantShort := make([]float32, tc.M*shortLen)
			oracle.MatMulI8Shortlist(wantShort, aQuant, aScales, pmOracle, bias, activeIdx, tc.M)

			// 同时验证所有 NEON 系后端的 QuantizeF32 彼此完全逐位一致
			var neonRefQuant []int8
			for _, b := range backends {
				pm := b.PackWeights(weights, srcRows, srcCols, tc.transposed, quantMultB)
				gotFull := make([]float32, tc.M*tc.N)
				b.MatMulI8(gotFull, aQuant, aScales, pm, bias, tc.M)
				assertBitExactF32(t, fmt.Sprintf("%s/MatMulI8/%s", b.Name(), tc.name), gotFull, wantFull)

				gotShort := make([]float32, tc.M*shortLen)
				b.MatMulI8Shortlist(gotShort, aQuant, aScales, pm, bias, activeIdx, tc.M)
				assertBitExactF32(t, fmt.Sprintf("%s/MatMulI8Shortlist/%s", b.Name(), tc.name), gotShort, wantShort)

				if b.Name() != "generic" {
					qBuf := Align64Int8(tc.M * kPadded)
					sBuf := make([]float32, tc.M)
					b.QuantizeF32(qBuf, sBuf, srcA, tc.M, tc.K, tc.fixedQuantMultA)
					if neonRefQuant == nil {
						neonRefQuant = qBuf
					} else {
						for i := range qBuf {
							if qBuf[i] != neonRefQuant[i] {
								t.Fatalf("%s/QuantizeF32/%s mismatch at %d: got %d, want %d",
									b.Name(), tc.name, i, qBuf[i], neonRefQuant[i])
							}
						}
					}
				}
			}
		})
	}
}
