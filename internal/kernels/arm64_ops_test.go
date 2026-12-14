//go:build arm64

package kernels

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestReLUInPlaceARM64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261214))
	lengths := []int{0, 1, 3, 4, 15, 16, 17, 31, 64, 384, 512, 1536}

	for _, n := range lengths {
		orig := make([]float32, n)
		for i := range orig {
			orig[i] = float32(rng.NormFloat64() * 5.0)
		}
		if n > 0 {
			orig[0] = -0.0
		}
		want := append([]float32(nil), orig...)
		reluInPlaceGeneric(want)

		if n > 0 {
			gotDirect := append([]float32(nil), orig...)
			reluF32NEON(&gotDirect[0], n)
			for i := range want {
				if gotDirect[i] != want[i] {
					t.Fatalf("reluF32NEON(n=%d)[%d] = %g, want %g", n, i, gotDirect[i], want[i])
				}
			}
		}

		gotDispatch := append([]float32(nil), orig...)
		ReLUInPlace(gotDispatch)
		for i := range want {
			if gotDispatch[i] != want[i] {
				t.Fatalf("ReLUInPlace(n=%d)[%d] = %g, want %g", n, i, gotDispatch[i], want[i])
			}
		}
	}
}

func TestLayerNormARM64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261215))
	dims := []int{0, 1, 3, 4, 15, 16, 17, 31, 64, 384, 512, 1536}
	const eps = float32(1e-5)

	for _, dim := range dims {
		if dim == 0 {
			// dim == 0 应安全无操作返回
			LayerNorm(nil, nil, nil, nil, 0, eps)
			buf := []float32{1, 2, 3}
			LayerNorm(buf, buf, buf, buf, 0, eps)
			continue
		}

		for _, rows := range []int{1, 3} {
			src := make([]float32, rows*dim)
			scale := make([]float32, dim)
			bias := make([]float32, dim)
			for i := range src {
				// 加入非零均值偏移以验证中心化方差数值稳定性
				src[i] = float32(rng.NormFloat64()*2.0 + 10.0)
			}
			for i := 0; i < dim; i++ {
				scale[i] = 1.0 + float32(rng.NormFloat64()*0.2)
				bias[i] = float32(rng.NormFloat64() * 0.1)
			}

			want := make([]float32, rows*dim)
			layerNormGeneric(want, src, scale, bias, dim, eps)

			check := func(name string, got []float32) {
				t.Helper()
				for i := range want {
					diff := math.Abs(float64(got[i] - want[i]))
					tol := math.Max(1e-5, math.Abs(float64(want[i]))*1e-4)
					if diff > tol {
						t.Fatalf("%s(rows=%d,dim=%d)[%d] = %g, want %g (diff=%g > %g)",
							name, rows, dim, i, got[i], want[i], diff, tol)
					}
				}
			}

			// Out-of-place dispatch
			got := make([]float32, rows*dim)
			LayerNorm(got, src, scale, bias, dim, eps)
			check("LayerNorm", got)

			// In-place dispatch (dst == src)
			inPlace := append([]float32(nil), src...)
			LayerNorm(inPlace, inPlace, scale, bias, dim, eps)
			check("LayerNorm_InPlace", inPlace)

			// Direct NEON kernel (out-of-place + in-place)
			gotDirect := make([]float32, rows*dim)
			for r := 0; r < rows; r++ {
				base := r * dim
				layerNormRowNEON(&gotDirect[base], &src[base], &scale[0], &bias[0], dim, eps)
			}
			check("layerNormRowNEON", gotDirect)

			inDirect := append([]float32(nil), src...)
			for r := 0; r < rows; r++ {
				base := r * dim
				layerNormRowNEON(&inDirect[base], &inDirect[base], &scale[0], &bias[0], dim, eps)
			}
			check("layerNormRowNEON_InPlace", inDirect)
		}
	}

	// nil scale / bias 回退校验（含多行与原位）
	const nilDim = 67
	const nilRows = 2
	src := make([]float32, nilRows*nilDim)
	for i := range src {
		src[i] = float32(rng.NormFloat64()*2.0 + 3.0)
	}
	scaleBuf := make([]float32, nilDim)
	biasBuf := make([]float32, nilDim)
	for i := 0; i < nilDim; i++ {
		scaleBuf[i] = 1.0 + float32(rng.NormFloat64()*0.1)
		biasBuf[i] = float32(rng.NormFloat64() * 0.1)
	}
	for _, tc := range []struct {
		name        string
		scale, bias []float32
	}{
		{"nil_scale", nil, biasBuf},
		{"nil_bias", scaleBuf, nil},
		{"nil_both", nil, nil},
	} {
		want := make([]float32, len(src))
		got := make([]float32, len(src))
		layerNormGeneric(want, src, tc.scale, tc.bias, nilDim, eps)
		LayerNorm(got, src, tc.scale, tc.bias, nilDim, eps)
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-6 {
				t.Fatalf("LayerNorm(%s)[%d] = %g, want %g", tc.name, i, got[i], want[i])
			}
		}

		inPlace := append([]float32(nil), src...)
		LayerNorm(inPlace, inPlace, tc.scale, tc.bias, nilDim, eps)
		for i := range want {
			if math.Abs(float64(inPlace[i]-want[i])) > 1e-6 {
				t.Fatalf("LayerNorm(%s, in-place)[%d] = %g, want %g", tc.name, i, inPlace[i], want[i])
			}
		}
	}
}

func BenchmarkReLUInPlaceARM64(b *testing.B) {
	rng := rand.New(rand.NewSource(708))
	for _, n := range []int{512, 1536, 4096} {
		orig := make([]float32, n)
		buf := make([]float32, n)
		for i := range orig {
			orig[i] = float32(rng.NormFloat64())
		}
		b.Run(fmt.Sprintf("N%d/generic", n), func(b *testing.B) {
			copy(buf, orig)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				reluInPlaceGeneric(buf)
			}
		})
		b.Run(fmt.Sprintf("N%d/neon", n), func(b *testing.B) {
			copy(buf, orig)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				reluF32NEON(&buf[0], n)
			}
		})
	}
}

func BenchmarkLayerNormARM64(b *testing.B) {
	rng := rand.New(rand.NewSource(709))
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
		b.Run(sh.name+"/generic", func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				layerNormGeneric(dst, src, scale, bias, sh.dim, 1e-5)
			}
		})
		b.Run(sh.name+"/neon", func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				for r := 0; r < sh.rows; r++ {
					base := r * sh.dim
					layerNormRowNEON(&dst[base], &src[base], &scale[0], &bias[0], sh.dim, 1e-5)
				}
			}
		})
	}
}
