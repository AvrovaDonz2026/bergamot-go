package kernels

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"
)

func availableBackends(t *testing.T) []Backend {
	t.Helper()
	var list []Backend
	for _, name := range []string{"generic", "avx2", "avx512", "neon"} {
		b, err := SelectBackend(name)
		if err == nil {
			list = append(list, b)
		}
	}
	return list
}

func TestAlign64Int8(t *testing.T) {
	if got := Align64Int8(0); got != nil {
		t.Fatalf("Align64Int8(0) = %v, want nil", got)
	}
	for _, n := range []int{1, 7, 32, 63, 64, 65, 300, 1536, 4097} {
		s := Align64Int8(n)
		if len(s) != n || cap(s) != n {
			t.Fatalf("Align64Int8(%d): len=%d cap=%d", n, len(s), cap(s))
		}
		addr := uintptr(unsafe.Pointer(&s[0]))
		if addr%64 != 0 {
			t.Fatalf("Align64Int8(%d): address %#x is not 64-byte aligned", n, addr)
		}
	}
}

func TestDispatchAndSelectBackend(t *testing.T) {
	if Default == nil {
		t.Fatal("Default backend is nil")
	}
	t.Logf("Default backend: %s", Default.Name())

	auto, err := SelectBackend("auto")
	if err != nil || auto.Name() != Default.Name() {
		t.Fatalf("SelectBackend(auto) = (%v, %v), want %s", auto, err, Default.Name())
	}
	gen, err := SelectBackend("generic")
	if err != nil || gen.Name() != "generic" {
		t.Fatalf("SelectBackend(generic) = (%v, %v)", gen, err)
	}
	if _, err := SelectBackend("unknown_backend"); err == nil {
		t.Fatal("expected error for unknown backend")
	}
}

func TestPackWeightsClampingAndColSum(t *testing.T) {
	gen := newGenericBackend()

	// Non-transposed [N=3, K=5] with -128 values
	src := []int8{
		-128, 127, 0, -1, 1,
		-128, -128, -128, -128, -128,
		10, 20, 30, 40, 50,
	}
	pm := gen.PackWeights(src, 3, 5, false, 2.5)
	if pm.N != 3 || pm.K != 5 || pm.KPadded != 64 || pm.QuantMultB != 2.5 {
		t.Fatalf("unexpected PackedMatrix header: %+v", pm)
	}
	if uintptr(unsafe.Pointer(&pm.Data[0]))%64 != 0 {
		t.Fatal("PackedMatrix.Data is not 64-byte aligned")
	}
	wantColSum := []int32{
		128 * (-127 + 127 + 0 - 1 + 1),
		128 * (-127 * 5),
		128 * (10 + 20 + 30 + 40 + 50),
	}
	for n := 0; n < 3; n++ {
		if pm.ColSum[n] != wantColSum[n] {
			t.Errorf("ColSum[%d] = %d, want %d", n, pm.ColSum[n], wantColSum[n])
		}
		for k := pm.K; k < pm.KPadded; k++ {
			if pm.Data[n*pm.KPadded+k] != 0 {
				t.Errorf("non-zero padding at [%d,%d] = %d", n, k, pm.Data[n*pm.KPadded+k])
			}
		}
	}

	// Transposed [K=4, N=2] -> packed [N=2, KPadded=64]
	srcT := []int8{
		-128, 5,
		10, -20,
		30, 40,
		-50, 127,
	}
	pmT := gen.PackWeights(srcT, 4, 2, true, 1.0)
	if pmT.N != 2 || pmT.K != 4 || pmT.KPadded != 64 {
		t.Fatalf("unexpected transposed PackedMatrix header: %+v", pmT)
	}
	wantRow0 := []int8{-127, 10, 30, -50}
	wantRow1 := []int8{5, -20, 40, 127}
	for k := 0; k < 4; k++ {
		if pmT.Data[k] != wantRow0[k] {
			t.Errorf("row0[%d] = %d, want %d", k, pmT.Data[k], wantRow0[k])
		}
		if pmT.Data[pmT.KPadded+k] != wantRow1[k] {
			t.Errorf("row1[%d] = %d, want %d", k, pmT.Data[pmT.KPadded+k], wantRow1[k])
		}
	}
}

func assertBitExactF32(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len(got)=%d != len(want)=%d", label, len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s: mismatch at [%d]: got=%g (0x%08x), want=%g (0x%08x)",
				label, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

func TestMatMulI8BitExactAcrossBackends(t *testing.T) {
	backends := availableBackends(t)
	if len(backends) < 2 {
		t.Logf("Only %d backend(s) available on this CPU; running oracle self-check", len(backends))
	}
	oracle := newGenericBackend()

	cases := []struct {
		name            string
		M, K, N         int
		transposed      bool
		withBias        bool
		fixedQuantMultA float32
	}{
		{"small_K1_N1", 1, 1, 1, false, true, 0},
		{"unaligned_K15_N5", 2, 15, 5, true, true, 0},
		{"edge_K31_N7", 3, 31, 7, false, false, 16.0},
		{"edge_K63_N4", 2, 63, 4, true, true, 0},
		{"edge_K64_N8", 2, 64, 8, false, true, 0},
		{"edge_K65_N9", 2, 65, 9, true, false, 32.0},
		{"marian_K300_N13", 4, 300, 13, true, true, 0},
		{"marian_K384_N67", 3, 384, 67, true, true, 64.0},
		{"marian_K512_N257", 2, 512, 257, false, true, 0},
		{"marian_K1536_N37", 2, 1536, 37, true, true, 0},
	}

	rng := rand.New(rand.NewSource(42))
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var rows, cols int
			if tc.transposed {
				rows, cols = tc.K, tc.N
			} else {
				rows, cols = tc.N, tc.K
			}
			weights := make([]int8, rows*cols)
			for i := range weights {
				weights[i] = int8(rng.Intn(256) - 128) // includes -128 to test clamping
			}
			srcA := make([]float32, tc.M*tc.K)
			for i := range srcA {
				srcA[i] = float32(rng.NormFloat64() * 2.0)
			}
			var bias []float32
			if tc.withBias {
				bias = make([]float32, tc.N)
				for i := range bias {
					bias[i] = float32(rng.NormFloat64() * 0.5)
				}
			}
			quantMultB := float32(63.5)

			kPadded := pad64(tc.K)
			pmOracle := oracle.PackWeights(weights, rows, cols, tc.transposed, quantMultB)
			aOracle := Align64Int8(tc.M * kPadded)
			scalesOracle := make([]float32, tc.M)
			oracle.QuantizeF32(aOracle, scalesOracle, srcA, tc.M, tc.K, tc.fixedQuantMultA)
			want := make([]float32, tc.M*tc.N)
			oracle.MatMulI8(want, aOracle, scalesOracle, pmOracle, bias, tc.M)

			for _, b := range backends {
				pm := b.PackWeights(weights, rows, cols, tc.transposed, quantMultB)
				// Pre-fill dst with garbage to verify zero-padding works on reused buffers.
				aQ := Align64Int8(tc.M * kPadded)
				for i := range aQ {
					aQ[i] = 77
				}
				scales := make([]float32, tc.M)
				b.QuantizeF32(aQ, scales, srcA, tc.M, tc.K, tc.fixedQuantMultA)

				got := make([]float32, tc.M*tc.N)
				b.MatMulI8(got, aQ, scales, pm, bias, tc.M)
				assertBitExactF32(t, fmt.Sprintf("%s/%s", tc.name, b.Name()), got, want)
			}
		})
	}
}

func TestMatMulI8RegisterBlockedMSizes(t *testing.T) {
	backends := availableBackends(t)
	oracle := newGenericBackend()
	rng := rand.New(rand.NewSource(2026))

	mValues := []int{1, 2, 3, 4, 5, 7, 16, 32}
	for _, M := range mValues {
		for _, N := range []int{1, 3, 4, 7, 17, 64} {
			for _, withBias := range []bool{true, false} {
				K := 130 // non-multiple of 64 to exercise padding + multi-iter loops
				weights := make([]int8, N*K)
				for i := range weights {
					weights[i] = int8(rng.Intn(256) - 128)
				}
				srcA := make([]float32, M*K)
				for i := range srcA {
					srcA[i] = float32(rng.NormFloat64() * 1.5)
				}
				var bias []float32
				if withBias {
					bias = make([]float32, N)
					for i := range bias {
						bias[i] = float32(rng.NormFloat64() * 0.25)
					}
				}

				kPadded := pad64(K)
				pmOracle := oracle.PackWeights(weights, N, K, false, 31.5)
				aOracle := Align64Int8(M * kPadded)
				scalesOracle := make([]float32, M)
				oracle.QuantizeF32(aOracle, scalesOracle, srcA, M, K, 0)
				want := make([]float32, M*N)
				oracle.MatMulI8(want, aOracle, scalesOracle, pmOracle, bias, M)

				for _, b := range backends {
					pm := b.PackWeights(weights, N, K, false, 31.5)
					aQ := Align64Int8(M * kPadded)
					scales := make([]float32, M)
					b.QuantizeF32(aQ, scales, srcA, M, K, 0)
					got := make([]float32, M*N)
					b.MatMulI8(got, aQ, scales, pm, bias, M)
					assertBitExactF32(t, fmt.Sprintf("M%d_N%d_bias%v/%s", M, N, withBias, b.Name()), got, want)
				}
			}
		}
	}
}

func TestMatMulI8ExtremeSaturationSafety(t *testing.T) {
	backends := availableBackends(t)
	oracle := newGenericBackend()

	// Test extreme +127 and -127 values across non-multiple-of-64 K (300, 384, 1536)
	// to verify zero int16 saturation in AVX2 and exact ColSum correction in AVX-512 VNNI.
	for _, K := range []int{64, 300, 384, 1536} {
		N := 11
		M := 7
		weights := make([]int8, N*K)
		for n := 0; n < N; n++ {
			for k := 0; k < K; k++ {
				switch n % 4 {
				case 0:
					weights[n*K+k] = 127
				case 1:
					weights[n*K+k] = -128 // clamped to -127
				case 2:
					if k%2 == 0 {
						weights[n*K+k] = 127
					} else {
						weights[n*K+k] = -127
					}
				case 3:
					if (k/2)%2 == 0 {
						weights[n*K+k] = -127
					} else {
						weights[n*K+k] = 127
					}
				}
			}
		}

		srcA := make([]float32, M*K)
		for m := 0; m < M; m++ {
			for k := 0; k < K; k++ {
				switch m % 4 {
				case 0:
					srcA[m*K+k] = 127.0
				case 1:
					srcA[m*K+k] = -127.0
				case 2:
					if k%2 == 0 {
						srcA[m*K+k] = 127.0
					} else {
						srcA[m*K+k] = -127.0
					}
				case 3:
					srcA[m*K+k] = 0.0
				}
			}
		}

		bias := make([]float32, N)
		for i := range bias {
			bias[i] = float32(i) * 0.25
		}

		kPadded := pad64(K)
		pmOracle := oracle.PackWeights(weights, N, K, false, 1.0)
		aOracle := Align64Int8(M * kPadded)
		scalesOracle := make([]float32, M)
		oracle.QuantizeF32(aOracle, scalesOracle, srcA, M, K, 1.0)
		want := make([]float32, M*N)
		oracle.MatMulI8(want, aOracle, scalesOracle, pmOracle, bias, M)

		expected00 := float32(K*127*127) + bias[0]
		if want[0] != expected00 {
			t.Fatalf("K=%d: oracle want[0]=%g, expected=%g", K, want[0], expected00)
		}

		for _, b := range backends {
			pm := b.PackWeights(weights, N, K, false, 1.0)
			aQ := Align64Int8(M * kPadded)
			scales := make([]float32, M)
			b.QuantizeF32(aQ, scales, srcA, M, K, 1.0)
			got := make([]float32, M*N)
			b.MatMulI8(got, aQ, scales, pm, bias, M)
			assertBitExactF32(t, fmt.Sprintf("extreme_K%d/%s", K, b.Name()), got, want)
		}
	}
}

func TestMatMulI8ShortlistBitExact(t *testing.T) {
	backends := availableBackends(t)
	oracle := newGenericBackend()
	rng := rand.New(rand.NewSource(1337))

	for _, M := range []int{1, 2, 3, 4, 5, 7, 16, 32} {
		K := 192
		N := 200
		weights := make([]int8, N*K)
		for i := range weights {
			weights[i] = int8(rng.Intn(256) - 128)
		}
		srcA := make([]float32, M*K)
		for i := range srcA {
			srcA[i] = float32(rng.NormFloat64())
		}
		bias := make([]float32, N)
		for i := range bias {
			bias[i] = float32(rng.NormFloat64() * 0.1)
		}

		for _, numActive := range []int{1, 3, 4, 5, 19} {
			activeIdx := make([]int32, numActive)
			for i := range activeIdx {
				activeIdx[i] = int32(rng.Intn(N))
			}

			for _, withBias := range []bool{true, false} {
				var bSlice []float32
				if withBias {
					bSlice = bias
				}
				kPadded := pad64(K)
				pmOracle := oracle.PackWeights(weights, N, K, false, 42.0)
				aOracle := Align64Int8(M * kPadded)
				scalesOracle := make([]float32, M)
				oracle.QuantizeF32(aOracle, scalesOracle, srcA, M, K, 0)
				want := make([]float32, M*numActive)
				oracle.MatMulI8Shortlist(want, aOracle, scalesOracle, pmOracle, bSlice, activeIdx, M)

				for _, b := range backends {
					pm := b.PackWeights(weights, N, K, false, 42.0)
					aQ := Align64Int8(M * kPadded)
					scales := make([]float32, M)
					b.QuantizeF32(aQ, scales, srcA, M, K, 0)
					got := make([]float32, M*numActive)
					b.MatMulI8Shortlist(got, aQ, scales, pm, bSlice, activeIdx, M)
					assertBitExactF32(t, fmt.Sprintf("shortlist_M%d_act%d_bias%v/%s", M, numActive, withBias, b.Name()), got, want)
				}
			}
		}
	}
}

func TestDotF32AndAxpyF32(t *testing.T) {
	rng := rand.New(rand.NewSource(777))
	lengths := []int{0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 131, 512, 1025}

	for _, n := range lengths {
		a := make([]float32, n)
		b := make([]float32, n)
		for i := 0; i < n; i++ {
			a[i] = float32(rng.NormFloat64())
			b[i] = float32(rng.NormFloat64())
		}

		// Reference in float64
		var refDot float64
		for i := 0; i < n; i++ {
			refDot += float64(a[i]) * float64(b[i])
		}
		gotDot := DotF32(a, b)
		gotGen := dotF32Generic(a, b)
		tol := math.Max(1e-5, math.Abs(refDot)*1e-5)
		if math.Abs(float64(gotDot)-refDot) > tol {
			t.Fatalf("DotF32(n=%d) = %g, want %g (tol %g)", n, gotDot, refDot, tol)
		}
		if math.Abs(float64(gotGen)-refDot) > tol {
			t.Fatalf("dotF32Generic(n=%d) = %g, want %g", n, gotGen, refDot)
		}

		// AxpyF32
		alpha := float32(-0.375)
		dstSIMD := make([]float32, n)
		dstGen := make([]float32, n)
		copy(dstSIMD, a)
		copy(dstGen, a)
		AxpyF32(dstSIMD, b, alpha)
		axpyF32Generic(dstGen, b, alpha)
		for i := 0; i < n; i++ {
			ref := float64(a[i]) + float64(alpha)*float64(b[i])
			etol := math.Max(1e-6, math.Abs(ref)*1e-5)
			if math.Abs(float64(dstSIMD[i])-ref) > etol {
				t.Fatalf("AxpyF32(n=%d)[%d] = %g, want %g", n, i, dstSIMD[i], ref)
			}
			if math.Abs(float64(dstGen[i])-ref) > etol {
				t.Fatalf("axpyF32Generic(n=%d)[%d] = %g, want %g", n, i, dstGen[i], ref)
			}
		}
	}
}

func TestFastExpAndSigmoidF32(t *testing.T) {
	// Dense sweep over [-88, 88] verifying < 1e-6 relative error
	var maxRelErr float64
	for i := -8800; i <= 8800; i++ {
		x := float32(i) * 0.01
		got := FastExpF32(x)
		want := math.Exp(float64(x))
		relErr := math.Abs(float64(got)-want) / want
		if relErr > maxRelErr {
			maxRelErr = relErr
		}
		if relErr >= 1e-6 {
			t.Fatalf("FastExpF32(%g) = %g, want %g, relErr=%e >= 1e-6", x, got, want, relErr)
		}
	}
	t.Logf("FastExpF32 max relative error over [-88, 88]: %.3e", maxRelErr)

	// Exact value at 0
	if got := FastExpF32(0); got != 1.0 {
		t.Fatalf("FastExpF32(0) = %g, want 1.0", got)
	}
	// Clamping behavior beyond [-88, 88]
	if got, want := FastExpF32(-200), FastExpF32(-88); got != want {
		t.Fatalf("FastExpF32(-200) = %g, want clamped %g", got, want)
	}
	if got, want := FastExpF32(200), FastExpF32(88); got != want {
		t.Fatalf("FastExpF32(200) = %g, want clamped %g", got, want)
	}

	// FastSigmoidF32 sweep
	for i := -2000; i <= 2000; i++ {
		x := float32(i) * 0.01
		got := FastSigmoidF32(x)
		want := 1.0 / (1.0 + math.Exp(-float64(x)))
		absErr := math.Abs(float64(got) - want)
		if absErr > 1e-6 {
			t.Fatalf("FastSigmoidF32(%g) = %g, want %g, absErr=%e", x, got, want, absErr)
		}
	}
	if got := FastSigmoidF32(0); got != 0.5 {
		t.Fatalf("FastSigmoidF32(0) = %g, want 0.5", got)
	}
}

func TestOps(t *testing.T) {
	// LayerNorm multi-row
	src := []float32{1, 2, 3, 4, 10, 10, 10, 10}
	scale := []float32{2, 2, 2, 2}
	bias := []float32{1, 1, 1, 1}
	dst := make([]float32, len(src))
	LayerNorm(dst, src, scale, bias, 4, 1e-5)

	mean0 := 2.5
	invStd0 := 1.0 / math.Sqrt(1.25+1e-5)
	for j := 0; j < 4; j++ {
		want := float32((float64(src[j])-mean0)*invStd0*2.0 + 1.0)
		if math.Abs(float64(dst[j]-want)) > 1e-6 {
			t.Errorf("LayerNorm row0[%d] = %g, want %g", j, dst[j], want)
		}
	}
	for j := 4; j < 8; j++ {
		if math.Abs(float64(dst[j]-1.0)) > 1e-6 {
			t.Errorf("LayerNorm row1[%d] = %g, want 1.0", j, dst[j])
		}
	}

	// SoftmaxInPlace (with large logits for numerical stability)
	logits := []float32{1000, 1001, 1002}
	SoftmaxInPlace(logits)
	var sum float64
	for _, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v <= 0 {
			t.Fatalf("invalid softmax value: %v", logits)
		}
		sum += float64(v)
	}
	if math.Abs(sum-1.0) > 1e-6 {
		t.Fatalf("softmax sum = %g, want 1.0", sum)
	}
	if !(logits[0] < logits[1] && logits[1] < logits[2]) {
		t.Fatalf("softmax ordering wrong: %v", logits)
	}

	// ReLUInPlace
	vec := []float32{-3.5, -0.0, 0.0, 2.5, -1e-7, 100}
	ReLUInPlace(vec)
	wantReLU := []float32{0, 0, 0, 2.5, 0, 100}
	for i := range vec {
		if vec[i] != wantReLU[i] {
			t.Errorf("ReLU[%d] = %g, want %g", i, vec[i], wantReLU[i])
		}
	}
}

var benchmarkBackends = []string{"generic", "avx2", "avx512", "neon-base", "neon", "i8mm"}

func BenchmarkMatMulI8(b *testing.B) {
	shapes := []struct {
		name    string
		M, K, N int
	}{
		{"FFN_M1_K512_N2048", 1, 512, 2048},
		{"Proj_M32_K512_N512", 32, 512, 512},
		{"FFN_M1_K1536_N512", 1, 1536, 512},
	}

	rng := rand.New(rand.NewSource(99))
	for _, sh := range shapes {
		weights := make([]int8, sh.N*sh.K)
		for i := range weights {
			weights[i] = int8(rng.Intn(255) - 127)
		}
		srcA := make([]float32, sh.M*sh.K)
		for i := range srcA {
			srcA[i] = float32(rng.NormFloat64())
		}
		bias := make([]float32, sh.N)
		kPadded := pad64(sh.K)

		for _, name := range benchmarkBackends {
			bk, err := SelectBackend(name)
			if err != nil {
				continue
			}
			pm := bk.PackWeights(weights, sh.N, sh.K, false, 64.0)
			aQ := Align64Int8(sh.M * kPadded)
			scales := make([]float32, sh.M)
			bk.QuantizeF32(aQ, scales, srcA, sh.M, sh.K, 0)
			dst := make([]float32, sh.M*sh.N)

			b.Run(fmt.Sprintf("%s/%s", sh.name, name), func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					bk.MatMulI8(dst, aQ, scales, pm, bias, sh.M)
				}
			})
		}
	}
}

func BenchmarkMatMulI8Shortlist(b *testing.B) {
	M, K, N, numActive := 1, 512, 32000, 200
	rng := rand.New(rand.NewSource(101))
	weights := make([]int8, N*K)
	for i := range weights {
		weights[i] = int8(rng.Intn(255) - 127)
	}
	srcA := make([]float32, M*K)
	for i := range srcA {
		srcA[i] = float32(rng.NormFloat64())
	}
	bias := make([]float32, N)
	activeIdx := make([]int32, numActive)
	for i := range activeIdx {
		activeIdx[i] = int32(rng.Intn(N))
	}
	kPadded := pad64(K)

	for _, name := range benchmarkBackends {
		bk, err := SelectBackend(name)
		if err != nil {
			continue
		}
		pm := bk.PackWeights(weights, N, K, false, 64.0)
		aQ := Align64Int8(M * kPadded)
		scales := make([]float32, M)
		bk.QuantizeF32(aQ, scales, srcA, M, K, 0)
		dst := make([]float32, M*numActive)

		b.Run(fmt.Sprintf("Vocab32k_Act200/%s", name), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				bk.MatMulI8Shortlist(dst, aQ, scales, pm, bias, activeIdx, M)
			}
		})
	}
}

func BenchmarkDotF32(b *testing.B) {
	rng := rand.New(rand.NewSource(303))
	for _, n := range []int{64, 512} {
		a := make([]float32, n)
		v := make([]float32, n)
		for i := 0; i < n; i++ {
			a[i] = float32(rng.NormFloat64())
			v[i] = float32(rng.NormFloat64())
		}
		b.Run(fmt.Sprintf("N%d/generic", n), func(b *testing.B) {
			var sink float32
			for i := 0; i < b.N; i++ {
				sink += dotF32Generic(a, v)
			}
			_ = sink
		})
		b.Run(fmt.Sprintf("N%d/dispatch", n), func(b *testing.B) {
			var sink float32
			for i := 0; i < b.N; i++ {
				sink += DotF32(a, v)
			}
			_ = sink
		})
	}
}

func BenchmarkAxpyF32(b *testing.B) {
	rng := rand.New(rand.NewSource(404))
	for _, n := range []int{64, 512} {
		dst := make([]float32, n)
		x := make([]float32, n)
		for i := 0; i < n; i++ {
			x[i] = float32(rng.NormFloat64())
		}
		b.Run(fmt.Sprintf("N%d/generic", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				axpyF32Generic(dst, x, 0.25)
			}
		})
		b.Run(fmt.Sprintf("N%d/dispatch", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				AxpyF32(dst, x, 0.25)
			}
		})
	}
}

func BenchmarkSoftmaxInPlace(b *testing.B) {
	rng := rand.New(rand.NewSource(505))
	for _, n := range []int{32, 200} {
		orig := make([]float32, n)
		buf := make([]float32, n)
		for i := range orig {
			orig[i] = float32(rng.NormFloat64() * 3.0)
		}
		b.Run(fmt.Sprintf("N%d/FastExp", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				copy(buf, orig)
				SoftmaxInPlace(buf)
			}
		})
		b.Run(fmt.Sprintf("N%d/MathExpBaseline", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				copy(buf, orig)
				maxVal := buf[0]
				for _, v := range buf[1:] {
					if v > maxVal {
						maxVal = v
					}
				}
				var sum float64
				for j, v := range buf {
					e := math.Exp(float64(v - maxVal))
					buf[j] = float32(e)
					sum += e
				}
				invSum := 1.0 / sum
				for j, v := range buf {
					buf[j] = float32(float64(v) * invSum)
				}
			}
		})
	}
}

// TestQuantizeF32Accuracy 校验所有可用 SIMD 后端的 QuantizeF32 精度、[-127, 127] 钳制与尾部清零行为，
// 要求标准输入与 genericBackend 完全一致，半整数 tie 边界误差不超过 ±1 ULP。
func TestQuantizeF32Accuracy(t *testing.T) {
	backends := availableBackends(t)
	oracle := newGenericBackend()
	rng := rand.New(rand.NewSource(20261214))

	kValues := []int{0, 1, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130, 300, 512, 1536}
	for _, K := range kValues {
		for _, M := range []int{1, 4} {
			for _, fixedScale := range []float32{0, 16.0} {
				src := make([]float32, M*K)
				for i := range src {
					src[i] = float32(rng.NormFloat64() * 3.0)
				}
				kPadded := pad64(K)
				dstOracle := Align64Int8(M * kPadded)
				scalesOracle := make([]float32, M)
				oracle.QuantizeF32(dstOracle, scalesOracle, src, M, K, fixedScale)

				for _, b := range backends {
					dst := Align64Int8(M * kPadded)
					for i := range dst {
						dst[i] = 0x55 // 预填脏数据以验证尾部 [K, kPadded) 清零
					}
					scales := make([]float32, M)
					b.QuantizeF32(dst, scales, src, M, K, fixedScale)

					for m := 0; m < M; m++ {
						if scales[m] != scalesOracle[m] {
							t.Fatalf("%s K=%d M=%d fixed=%g row=%d: scale=%g, want=%g",
								b.Name(), K, M, fixedScale, m, scales[m], scalesOracle[m])
						}
						base := m * kPadded
						for k := 0; k < K; k++ {
							raw := dst[base+k]
							var q int
							if b.Name() == "avx512" {
								q = int(int8(uint8(raw) ^ 0x80))
							} else {
								q = int(raw)
							}
							if q < -127 || q > 127 {
								t.Fatalf("%s K=%d row=%d k=%d: quantized value %d out of [-127, 127]",
									b.Name(), K, m, k, q)
							}
							want := int(dstOracle[base+k])
							diff := q - want
							if diff < 0 {
								diff = -diff
							}
							if diff > 1 {
								t.Fatalf("%s K=%d row=%d k=%d: got=%d, want=%d (diff=%d > 1)",
									b.Name(), K, m, k, q, want, diff)
							}
							// 非半整数 tie 点必须精确一致
							v := float64(src[m*K+k]) * float64(scales[m])
							if v > -126.5 && v < 126.5 {
								frac := math.Abs(v - math.Floor(v) - 0.5)
								if frac > 1e-4 && q != want {
									t.Fatalf("%s K=%d row=%d k=%d (v=%g): got=%d, want=%d",
										b.Name(), K, m, k, v, q, want)
								}
							}
						}
						for k := K; k < kPadded; k++ {
							if dst[base+k] != 0 {
								t.Fatalf("%s K=%d row=%d pad[%d]=%d, want 0",
									b.Name(), K, m, k, dst[base+k])
							}
						}
					}
				}
			}
		}
	}

	// 显式边界值测试：极端上/下溢出、-128 钳制、半整数 tie 与全零向量
	edgeSrc := []float32{
		-1000.0, -128.0, -127.5, -127.0, -126.6, -2.5, -1.5, -0.5,
		-0.0, 0.0, 0.5, 1.5, 2.5, 126.6, 127.0, 127.5, 128.0, 1000.0,
	}
	K := len(edgeSrc)
	kPadded := pad64(K)
	wantEdge := Align64Int8(kPadded)
	scalesOracle := make([]float32, 1)
	oracle.QuantizeF32(wantEdge, scalesOracle, edgeSrc, 1, K, 1.0)

	for _, b := range backends {
		got := Align64Int8(kPadded)
		for i := range got {
			got[i] = 0x33
		}
		scales := make([]float32, 1)
		b.QuantizeF32(got, scales, edgeSrc, 1, K, 1.0)
		for k := 0; k < K; k++ {
			var q int
			if b.Name() == "avx512" {
				q = int(int8(uint8(got[k]) ^ 0x80))
			} else {
				q = int(got[k])
			}
			if q < -127 || q > 127 {
				t.Fatalf("%s edge[%d] (in=%g): got=%d out of [-127, 127]", b.Name(), k, edgeSrc[k], q)
			}
			w := int(wantEdge[k])
			diff := q - w
			if diff < 0 {
				diff = -diff
			}
			if diff > 1 {
				t.Fatalf("%s edge[%d] (in=%g): got=%d, want=%d", b.Name(), k, edgeSrc[k], q, w)
			}
		}
		for k := K; k < kPadded; k++ {
			if got[k] != 0 {
				t.Fatalf("%s edge pad[%d]=%d, want 0", b.Name(), k, got[k])
			}
		}

		// 全零向量动态量化测试
		zeroSrc := make([]float32, 35)
		zeroDst := Align64Int8(pad64(len(zeroSrc)))
		zeroScale := make([]float32, 1)
		b.QuantizeF32(zeroDst, zeroScale, zeroSrc, 1, len(zeroSrc), 0)
		if zeroScale[0] != 1.0 {
			t.Fatalf("%s all-zero scale = %g, want 1.0", b.Name(), zeroScale[0])
		}
		for k := 0; k < len(zeroSrc); k++ {
			var q int
			if b.Name() == "avx512" {
				q = int(int8(uint8(zeroDst[k]) ^ 0x80))
			} else {
				q = int(zeroDst[k])
			}
			if q != 0 {
				t.Fatalf("%s all-zero[%d] = %d, want 0", b.Name(), k, q)
			}
		}
	}
}

// BenchmarkQuantizeF32 基准测试各后端在动态与静态缩放模式下的 QuantizeF32 性能。
func BenchmarkQuantizeF32(b *testing.B) {
	shapes := []struct {
		name       string
		M, K       int
		fixedScale float32
	}{
		{"M1_K512_Dyn", 1, 512, 0},
		{"M1_K512_Static", 1, 512, 64.0},
		{"M32_K512_Dyn", 32, 512, 0},
		{"M1_K1536_Dyn", 1, 1536, 0},
	}

	rng := rand.New(rand.NewSource(606))
	for _, sh := range shapes {
		src := make([]float32, sh.M*sh.K)
		for i := range src {
			src[i] = float32(rng.NormFloat64())
		}
		kPadded := pad64(sh.K)

		for _, name := range benchmarkBackends {
			bk, err := SelectBackend(name)
			if err != nil {
				continue
			}
			dst := Align64Int8(sh.M * kPadded)
			scales := make([]float32, sh.M)
			b.Run(fmt.Sprintf("%s/%s", sh.name, name), func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					bk.QuantizeF32(dst, scales, src, sh.M, sh.K, sh.fixedScale)
				}
			})
		}
	}
}

// BenchmarkLayerNorm 基准测试优化后的 LayerNorm 在单行与批量场景下的性能。
func BenchmarkLayerNorm(b *testing.B) {
	rng := rand.New(rand.NewSource(707))
	for _, sh := range []struct {
		name      string
		rows, dim int
	}{
		{"M1_Dim512", 1, 512},
		{"M32_Dim512", 32, 512},
	} {
		src := make([]float32, sh.rows*sh.dim)
		dst := make([]float32, sh.rows*sh.dim)
		scale := make([]float32, sh.dim)
		bias := make([]float32, sh.dim)
		for i := range src {
			src[i] = float32(rng.NormFloat64())
		}
		for i := 0; i < sh.dim; i++ {
			scale[i] = 1.0 + float32(rng.NormFloat64()*0.1)
			bias[i] = float32(rng.NormFloat64() * 0.05)
		}
		b.Run(sh.name, func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				LayerNorm(dst, src, scale, bias, sh.dim, 1e-5)
			}
		})
	}
}
