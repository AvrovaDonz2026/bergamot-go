//go:build amd64

package kernels

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestF32KernelsAcrossAMD64Backends(t *testing.T) {
	rng := rand.New(rand.NewSource(888))
	lengths := []int{1, 3, 7, 8, 15, 16, 31, 32, 63, 64, 65, 130, 513}

	for _, n := range lengths {
		a := make([]float32, n)
		b := make([]float32, n)
		for i := 0; i < n; i++ {
			a[i] = float32(rng.NormFloat64())
			b[i] = float32(rng.NormFloat64())
		}
		var refDot float64
		for i := 0; i < n; i++ {
			refDot += float64(a[i]) * float64(b[i])
		}
		tol := math.Max(1e-5, math.Abs(refDot)*1e-5)

		if useAVX2F32 {
			got := dotF32AVX2(&a[0], &b[0], n)
			if math.Abs(float64(got)-refDot) > tol {
				t.Fatalf("dotF32AVX2(n=%d) = %g, want %g", n, got, refDot)
			}
			dst := append([]float32(nil), a...)
			axpyF32AVX2(&dst[0], &b[0], n, 0.75)
			for i := 0; i < n; i++ {
				want := float64(a[i]) + 0.75*float64(b[i])
				if math.Abs(float64(dst[i])-want) > math.Max(1e-6, math.Abs(want)*1e-5) {
					t.Fatalf("axpyF32AVX2(n=%d)[%d] = %g, want %g", n, i, dst[i], want)
				}
			}
		}

		if useAVX512F32 {
			got := dotF32AVX512(&a[0], &b[0], n)
			if math.Abs(float64(got)-refDot) > tol {
				t.Fatalf("dotF32AVX512(n=%d) = %g, want %g", n, got, refDot)
			}
			dst := append([]float32(nil), a...)
			axpyF32AVX512(&dst[0], &b[0], n, 0.75)
			for i := 0; i < n; i++ {
				want := float64(a[i]) + 0.75*float64(b[i])
				if math.Abs(float64(dst[i])-want) > math.Max(1e-6, math.Abs(want)*1e-5) {
					t.Fatalf("axpyF32AVX512(n=%d)[%d] = %g, want %g", n, i, dst[i], want)
				}
			}
		}
	}
}

func BenchmarkF32AMD64Backends(b *testing.B) {
	rng := rand.New(rand.NewSource(909))
	for _, n := range []int{64, 512} {
		a := make([]float32, n)
		v := make([]float32, n)
		for i := 0; i < n; i++ {
			a[i] = float32(rng.NormFloat64())
			v[i] = float32(rng.NormFloat64())
		}
		if useAVX2F32 {
			b.Run(fmt.Sprintf("DotF32_N%d/avx2", n), func(b *testing.B) {
				var sink float32
				for i := 0; i < b.N; i++ {
					sink += dotF32AVX2(&a[0], &v[0], n)
				}
				_ = sink
			})
		}
		if useAVX512F32 {
			b.Run(fmt.Sprintf("DotF32_N%d/avx512", n), func(b *testing.B) {
				var sink float32
				for i := 0; i < b.N; i++ {
					sink += dotF32AVX512(&a[0], &v[0], n)
				}
				_ = sink
			})
		}
	}
}
