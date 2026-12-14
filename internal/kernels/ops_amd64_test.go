//go:build amd64

package kernels

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestReLUInPlaceAMD64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261214))
	lengths := []int{0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130, 512, 1536, 1537}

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

		if useAVX2F32 && n > 0 {
			got := append([]float32(nil), orig...)
			reluF32AVX2(&got[0], n)
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("reluF32AVX2(n=%d)[%d] = %g, want %g", n, i, got[i], want[i])
				}
			}
		}

		if useAVX512F32 && n > 0 {
			got := append([]float32(nil), orig...)
			reluF32AVX512(&got[0], n)
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("reluF32AVX512(n=%d)[%d] = %g, want %g", n, i, got[i], want[i])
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

func TestLayerNormAMD64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261215))
	dims := []int{1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130, 512, 513}
	const eps = float32(1e-5)

	for _, dim := range dims {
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

			// Direct AVX2 kernel (out-of-place + in-place)
			if useAVX2F32 {
				got2 := make([]float32, rows*dim)
				for r := 0; r < rows; r++ {
					base := r * dim
					layerNormRowAVX2(&got2[base], &src[base], &scale[0], &bias[0], dim, eps)
				}
				check("layerNormRowAVX2", got2)

				in2 := append([]float32(nil), src...)
				for r := 0; r < rows; r++ {
					base := r * dim
					layerNormRowAVX2(&in2[base], &in2[base], &scale[0], &bias[0], dim, eps)
				}
				check("layerNormRowAVX2_InPlace", in2)
			}

			// Direct AVX-512 kernel (out-of-place + in-place)
			if useAVX512F32 {
				got512 := make([]float32, rows*dim)
				for r := 0; r < rows; r++ {
					base := r * dim
					layerNormRowAVX512(&got512[base], &src[base], &scale[0], &bias[0], dim, eps)
				}
				check("layerNormRowAVX512", got512)

				in512 := append([]float32(nil), src...)
				for r := 0; r < rows; r++ {
					base := r * dim
					layerNormRowAVX512(&in512[base], &in512[base], &scale[0], &bias[0], dim, eps)
				}
				check("layerNormRowAVX512_InPlace", in512)
			}
		}
	}

	// nil scale / bias 回退校验
	src := make([]float32, 67)
	for i := range src {
		src[i] = float32(rng.NormFloat64())
	}
	for _, tc := range []struct {
		name        string
		scale, bias []float32
	}{
		{"nil_scale", nil, make([]float32, 67)},
		{"nil_bias", make([]float32, 67), nil},
		{"nil_both", nil, nil},
	} {
		want := make([]float32, 67)
		got := make([]float32, 67)
		layerNormGeneric(want, src, tc.scale, tc.bias, 67, eps)
		LayerNorm(got, src, tc.scale, tc.bias, 67, eps)
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-6 {
				t.Fatalf("LayerNorm(%s)[%d] = %g, want %g", tc.name, i, got[i], want[i])
			}
		}
	}
}

func BenchmarkReLUInPlace(b *testing.B) {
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
		if useAVX2F32 {
			b.Run(fmt.Sprintf("N%d/avx2", n), func(b *testing.B) {
				copy(buf, orig)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					reluF32AVX2(&buf[0], n)
				}
			})
		}
		if useAVX512F32 {
			b.Run(fmt.Sprintf("N%d/avx512", n), func(b *testing.B) {
				copy(buf, orig)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					reluF32AVX512(&buf[0], n)
				}
			})
		}
		b.Run(fmt.Sprintf("N%d/dispatch", n), func(b *testing.B) {
			copy(buf, orig)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ReLUInPlace(buf)
			}
		})
	}
}

func BenchmarkLayerNormAMD64(b *testing.B) {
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
		if useAVX2F32 {
			b.Run(sh.name+"/avx2", func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					for r := 0; r < sh.rows; r++ {
						base := r * sh.dim
						layerNormRowAVX2(&dst[base], &src[base], &scale[0], &bias[0], sh.dim, 1e-5)
					}
				}
			})
		}
		if useAVX512F32 {
			b.Run(sh.name+"/avx512", func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					for r := 0; r < sh.rows; r++ {
						base := r * sh.dim
						layerNormRowAVX512(&dst[base], &src[base], &scale[0], &bias[0], sh.dim, 1e-5)
					}
				}
			})
		}
	}
}

func TestSoftmaxAMD64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261216))
	lengths := []int{0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256, 512, 513}

	for _, n := range lengths {
		orig := make([]float32, n)
		for i := range orig {
			orig[i] = float32(rng.NormFloat64()*8.0 - 2.0)
		}
		if n >= 3 {
			orig[0] = -1000.0
			orig[n/2] = 500.0
			orig[n-1] = 499.5
		}

		want := append([]float32(nil), orig...)
		softmaxInPlaceGeneric(want)

		check := func(name string, got []float32) {
			t.Helper()
			var sum float64
			for i := range want {
				sum += float64(got[i])
				diff := math.Abs(float64(got[i] - want[i]))
				tol := math.Max(1e-6, math.Abs(float64(want[i]))*1e-5)
				if diff > tol || math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
					t.Fatalf("%s(n=%d)[%d] = %g, want %g (diff=%g > %g)",
						name, n, i, got[i], want[i], diff, tol)
				}
			}
			if n > 0 && math.Abs(sum-1.0) > 1e-5 {
				t.Fatalf("%s(n=%d) sum = %g, want 1.0", name, n, sum)
			}
		}

		gotDispatch := append([]float32(nil), orig...)
		SoftmaxInPlace(gotDispatch)
		check("SoftmaxInPlace", gotDispatch)

		if useAVX2F32 && n > 0 {
			got2 := append([]float32(nil), orig...)
			softmaxAVX2(&got2[0], n)
			check("softmaxAVX2", got2)
		}

		if useAVX512F32 && n > 0 {
			got512 := append([]float32(nil), orig...)
			softmaxAVX512(&got512[0], n)
			check("softmaxAVX512", got512)
		}
	}
}

func TestSSRUUpdateAMD64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261217))
	lengths := []int{0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 256, 512, 513}

	for _, n := range lengths {
		cOrig := make([]float32, n)
		gate := make([]float32, n)
		xProj := make([]float32, n)
		for i := range cOrig {
			cOrig[i] = float32(rng.NormFloat64() * 3.0)
			gate[i] = float32(rng.NormFloat64() * 6.0)
			xProj[i] = float32(rng.NormFloat64() * 3.0)
		}
		if n >= 5 {
			gate[0] = -120.0
			gate[1] = -88.0
			gate[2] = 0.0
			gate[3] = 88.0
			gate[4] = 120.0
		}

		wantC := append([]float32(nil), cOrig...)
		wantH := make([]float32, n)
		ssruUpdateGeneric(wantH, wantC, gate, xProj)

		check := func(name string, gotH, gotC []float32) {
			t.Helper()
			for i := range wantC {
				diffC := math.Abs(float64(gotC[i] - wantC[i]))
				tolC := math.Max(1e-5, math.Abs(float64(wantC[i]))*1e-5)
				if diffC > tolC || math.IsNaN(float64(gotC[i])) {
					t.Fatalf("%s(n=%d) c[%d] = %g, want %g (diff=%g > %g)",
						name, n, i, gotC[i], wantC[i], diffC, tolC)
				}
				diffH := math.Abs(float64(gotH[i] - wantH[i]))
				tolH := math.Max(1e-5, math.Abs(float64(wantH[i]))*1e-5)
				if diffH > tolH || math.IsNaN(float64(gotH[i])) || gotH[i] < 0 {
					t.Fatalf("%s(n=%d) h[%d] = %g, want %g (diff=%g > %g)",
						name, n, i, gotH[i], wantH[i], diffH, tolH)
				}
			}
		}

		gotC := append([]float32(nil), cOrig...)
		gotH := make([]float32, n)
		SSRUUpdate(gotH, gotC, gate, xProj)
		check("SSRUUpdate", gotH, gotC)

		if useAVX2F32 && n > 0 {
			c2 := append([]float32(nil), cOrig...)
			h2 := make([]float32, n)
			ssruUpdateAVX2(&h2[0], &c2[0], &gate[0], &xProj[0], n)
			check("ssruUpdateAVX2", h2, c2)
		}

		if useAVX512F32 && n > 0 {
			c512 := append([]float32(nil), cOrig...)
			h512 := make([]float32, n)
			ssruUpdateAVX512(&h512[0], &c512[0], &gate[0], &xProj[0], n)
			check("ssruUpdateAVX512", h512, c512)
		}
	}
}

func BenchmarkSoftmaxAMD64(b *testing.B) {
	rng := rand.New(rand.NewSource(710))
	for _, n := range []int{16, 32, 64, 256, 512} {
		orig := make([]float32, n)
		buf := make([]float32, n)
		for i := range orig {
			orig[i] = float32(rng.NormFloat64() * 4.0)
		}
		b.Run(fmt.Sprintf("N%d/generic", n), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				copy(buf, orig)
				softmaxInPlaceGeneric(buf)
			}
		})
		if useAVX2F32 {
			b.Run(fmt.Sprintf("N%d/avx2", n), func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					copy(buf, orig)
					softmaxAVX2(&buf[0], n)
				}
			})
		}
		if useAVX512F32 {
			b.Run(fmt.Sprintf("N%d/avx512", n), func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					copy(buf, orig)
					softmaxAVX512(&buf[0], n)
				}
			})
		}
		b.Run(fmt.Sprintf("N%d/dispatch", n), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				copy(buf, orig)
				SoftmaxInPlace(buf)
			}
		})
	}
}

func BenchmarkSSRUUpdate(b *testing.B) {
	rng := rand.New(rand.NewSource(711))
	for _, n := range []int{256, 512, 1024} {
		c := make([]float32, n)
		h := make([]float32, n)
		gate := make([]float32, n)
		xProj := make([]float32, n)
		for i := 0; i < n; i++ {
			c[i] = float32(rng.NormFloat64())
			gate[i] = float32(rng.NormFloat64() * 2.0)
			xProj[i] = float32(rng.NormFloat64())
		}
		b.Run(fmt.Sprintf("N%d/generic", n), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ssruUpdateGeneric(h, c, gate, xProj)
			}
		})
		if useAVX2F32 {
			b.Run(fmt.Sprintf("N%d/avx2", n), func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					ssruUpdateAVX2(&h[0], &c[0], &gate[0], &xProj[0], n)
				}
			})
		}
		if useAVX512F32 {
			b.Run(fmt.Sprintf("N%d/avx512", n), func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					ssruUpdateAVX512(&h[0], &c[0], &gate[0], &xProj[0], n)
				}
			})
		}
		b.Run(fmt.Sprintf("N%d/dispatch", n), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				SSRUUpdate(h, c, gate, xProj)
			}
		})
	}
}

func TestAttentionHeadAMD64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261218))
	headDims := []int{1, 7, 8, 15, 16, 17, 31, 32, 33, 48, 64, 80, 96}
	seqLens := []int{1, 3, 16, 32, 65}

	for _, hd := range headDims {
		for _, seqLen := range seqLens {
			for _, strideMult := range []int{1, 8} {
				stride := hd * strideMult
				scale := float32(1.0 / math.Sqrt(float64(hd)))

				q := make([]float32, hd)
				k := make([]float32, seqLen*stride)
				v := make([]float32, seqLen*stride)
				for i := range q {
					q[i] = float32(rng.NormFloat64())
				}
				for i := range k {
					k[i] = float32(rng.NormFloat64())
					v[i] = float32(rng.NormFloat64())
				}

				// 参考结果（generic）
				wantScores := make([]float32, seqLen)
				wantOut := make([]float32, hd)
				qktScaleGeneric(wantScores, q, k, seqLen, hd, stride, scale)
				softmaxInPlaceGeneric(wantScores)
				pvAccumGeneric(wantOut, wantScores, v, seqLen, hd, stride)

				fillDirty := func(dst []float32) {
					for i := range dst {
						dst[i] = float32(math.NaN())
					}
				}

				checkOut := func(name string, got []float32) {
					t.Helper()
					for i := range wantOut {
						diff := math.Abs(float64(got[i] - wantOut[i]))
						tol := math.Max(1e-5, math.Abs(float64(wantOut[i]))*1e-4)
						if diff > tol || math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
							t.Fatalf("%s(hd=%d,seq=%d,stride=%d)[%d] = %g, want %g (diff=%g > %g)",
								name, hd, seqLen, stride, i, got[i], wantOut[i], diff, tol)
						}
					}
				}

				// Dispatch: AttentionHeadF32 (with dirty out buffer to verify no clear() needed)
				gotOut := make([]float32, hd)
				gotScores := make([]float32, seqLen)
				fillDirty(gotOut)
				AttentionHeadF32(gotOut, q, k, v, gotScores, seqLen, hd, stride, stride, scale)
				checkOut("AttentionHeadF32", gotOut)

				if useAVX2F32 {
					sc2 := make([]float32, seqLen)
					out2 := make([]float32, hd)
					fillDirty(out2)
					qktScaleAVX2(&sc2[0], &q[0], &k[0], seqLen, hd, stride, scale)
					softmaxAVX2(&sc2[0], seqLen)
					pvAccumAVX2(&out2[0], &sc2[0], &v[0], seqLen, hd, stride)
					checkOut("AttentionHeadAVX2", out2)
				}

				if useAVX512F32 {
					sc512 := make([]float32, seqLen)
					out512 := make([]float32, hd)
					fillDirty(out512)
					qktScaleAVX512(&sc512[0], &q[0], &k[0], seqLen, hd, stride, scale)
					softmaxAVX512(&sc512[0], seqLen)
					pvAccumAVX512(&out512[0], &sc512[0], &v[0], seqLen, hd, stride)
					checkOut("AttentionHeadAVX512", out512)
				}
			}
		}
	}
}

func TestLogSoftmaxAMD64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261219))
	lengths := []int{0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256, 512, 513, 1500, 4096}

	for _, n := range lengths {
		orig := make([]float32, n)
		for i := range orig {
			orig[i] = float32(rng.NormFloat64()*8.0 - 2.0)
		}
		if n >= 3 {
			orig[0] = -1000.0
			orig[n/2] = 500.0
			orig[n-1] = 499.5
		}

		want := append([]float32(nil), orig...)
		logSoftmaxInPlaceGeneric(want)

		check := func(name string, got []float32) {
			t.Helper()
			var sumProb float64
			for i := range want {
				diff := math.Abs(float64(got[i] - want[i]))
				tol := math.Max(1e-4, math.Abs(float64(want[i]))*1e-5)
				if diff > tol || math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
					t.Fatalf("%s(n=%d)[%d] = %g, want %g (diff=%g > %g)",
						name, n, i, got[i], want[i], diff, tol)
				}
				sumProb += math.Exp(float64(got[i]))
			}
			if n > 0 && math.Abs(sumProb-1.0) > 1e-4 {
				t.Fatalf("%s(n=%d) sum(exp(got)) = %g, want 1.0", name, n, sumProb)
			}
		}

		gotDispatch := append([]float32(nil), orig...)
		LogSoftmaxInPlace(gotDispatch)
		check("LogSoftmaxInPlace", gotDispatch)

		if useAVX2F32 && n > 0 {
			got2 := append([]float32(nil), orig...)
			maxVal, sumExp := maxAndSumExpAVX2(&got2[0], n)
			logZ := float32(float64(maxVal) + math.Log(float64(sumExp)))
			subScalarAVX2(&got2[0], n, logZ)
			check("logSoftmaxAVX2", got2)
		}

		if useAVX512F32 && n > 0 {
			got512 := append([]float32(nil), orig...)
			maxVal, sumExp := maxAndSumExpAVX512(&got512[0], n)
			logZ := float32(float64(maxVal) + math.Log(float64(sumExp)))
			subScalarAVX512(&got512[0], n, logZ)
			check("logSoftmaxAVX512", got512)
		}
	}
}

func BenchmarkAttentionHead(b *testing.B) {
	rng := rand.New(rand.NewSource(712))
	shapes := []struct {
		name           string
		headDim, seqLen int
	}{
		{"HD48_S16", 48, 16},
		{"HD48_S64", 48, 64},
		{"HD64_S16", 64, 16},
		{"HD64_S64", 64, 64},
		{"HD64_S128", 64, 128},
	}

	for _, sh := range shapes {
		stride := sh.headDim * 8
		scale := float32(1.0 / math.Sqrt(float64(sh.headDim)))
		q := make([]float32, sh.headDim)
		k := make([]float32, sh.seqLen*stride)
		v := make([]float32, sh.seqLen*stride)
		out := make([]float32, sh.headDim)
		scores := make([]float32, sh.seqLen)
		for i := range q {
			q[i] = float32(rng.NormFloat64())
		}
		for i := range k {
			k[i] = float32(rng.NormFloat64())
			v[i] = float32(rng.NormFloat64())
		}

		// v5 baseline: clear(out) + per-key DotF32 + SoftmaxInPlace + per-key AxpyF32
		b.Run(sh.name+"/v5_unfused", func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				qktScaleGeneric(scores, q, k, sh.seqLen, sh.headDim, stride, scale)
				SoftmaxInPlace(scores)
				pvAccumGeneric(out, scores, v, sh.seqLen, sh.headDim, stride)
			}
		})
		if useAVX2F32 {
			b.Run(sh.name+"/avx2", func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					qktScaleAVX2(&scores[0], &q[0], &k[0], sh.seqLen, sh.headDim, stride, scale)
					softmaxAVX2(&scores[0], sh.seqLen)
					pvAccumAVX2(&out[0], &scores[0], &v[0], sh.seqLen, sh.headDim, stride)
				}
			})
		}
		if useAVX512F32 {
			b.Run(sh.name+"/avx512", func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					qktScaleAVX512(&scores[0], &q[0], &k[0], sh.seqLen, sh.headDim, stride, scale)
					softmaxAVX512(&scores[0], sh.seqLen)
					pvAccumAVX512(&out[0], &scores[0], &v[0], sh.seqLen, sh.headDim, stride)
				}
			})
		}
		b.Run(sh.name+"/dispatch", func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				AttentionHeadF32(out, q, k, v, scores, sh.seqLen, sh.headDim, stride, stride, scale)
			}
		})
	}
}

func BenchmarkLogSoftmax(b *testing.B) {
	rng := rand.New(rand.NewSource(713))
	for _, n := range []int{512, 1500, 4096, 32000} {
		orig := make([]float32, n)
		buf := make([]float32, n)
		for i := range orig {
			orig[i] = float32(rng.NormFloat64() * 4.0)
		}
		b.Run(fmt.Sprintf("N%d/generic", n), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				copy(buf, orig)
				logSoftmaxInPlaceGeneric(buf)
			}
		})
		if useAVX2F32 {
			b.Run(fmt.Sprintf("N%d/avx2", n), func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					copy(buf, orig)
					maxVal, sumExp := maxAndSumExpAVX2(&buf[0], n)
					logZ := float32(float64(maxVal) + math.Log(float64(sumExp)))
					subScalarAVX2(&buf[0], n, logZ)
				}
			})
		}
		if useAVX512F32 {
			b.Run(fmt.Sprintf("N%d/avx512", n), func(b *testing.B) {
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					copy(buf, orig)
					maxVal, sumExp := maxAndSumExpAVX512(&buf[0], n)
					logZ := float32(float64(maxVal) + math.Log(float64(sumExp)))
					subScalarAVX512(&buf[0], n, logZ)
				}
			})
		}
		b.Run(fmt.Sprintf("N%d/dispatch", n), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				copy(buf, orig)
				LogSoftmaxInPlace(buf)
			}
		})
	}
}
