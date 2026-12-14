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

func TestSoftmaxInPlaceARM64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261216))
	lengths := []int{0, 1, 2, 3, 4, 7, 15, 16, 17, 31, 48, 64, 128, 384, 512, 1025}

	for _, n := range lengths {
		orig := make([]float32, n)
		for i := range orig {
			orig[i] = float32(rng.NormFloat64() * 4.0)
		}
		want := append([]float32(nil), orig...)
		softmaxInPlaceGeneric(want)

		got := append([]float32(nil), orig...)
		SoftmaxInPlace(got)

		var sum float64
		for i := range want {
			sum += float64(got[i])
			diff := math.Abs(float64(got[i] - want[i]))
			if diff > 1e-5 {
				t.Fatalf("SoftmaxInPlace(n=%d)[%d] = %g, want %g (diff=%g)", n, i, got[i], want[i], diff)
			}
		}
		if n > 0 && math.Abs(sum-1.0) > 1e-4 {
			t.Fatalf("SoftmaxInPlace(n=%d) sum = %g, want 1.0", n, sum)
		}
	}

	// 极端大偏移与全负值数值稳定性测试
	for _, tc := range []struct {
		name string
		in   []float32
	}{
		{"all_neg_large", []float32{-1000, -1001, -999, -1005, -1000.5}},
		{"all_pos_large", []float32{500, 502, 498, 501, 499, 500.5, 497, 501.5}},
		{"wide_range", []float32{-200, 0, -100, -50, 10, -150, 10.5, -90, 9.5}},
	} {
		want := append([]float32(nil), tc.in...)
		softmaxInPlaceGeneric(want)
		got := append([]float32(nil), tc.in...)
		SoftmaxInPlace(got)
		for i := range want {
			if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
				t.Fatalf("SoftmaxInPlace(%s)[%d] = %g (non-finite)", tc.name, i, got[i])
			}
			if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-5 {
				t.Fatalf("SoftmaxInPlace(%s)[%d] = %g, want %g (diff=%g)", tc.name, i, got[i], want[i], diff)
			}
		}
	}
}

func refLogSoftmaxF64(x []float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	maxVal := float64(x[0])
	for _, v := range x[1:] {
		if float64(v) > maxVal {
			maxVal = float64(v)
		}
	}
	var sum float64
	for _, v := range x {
		sum += math.Exp(float64(v) - maxVal)
	}
	logZ := maxVal + math.Log(sum)
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(float64(v) - logZ)
	}
	return out
}

func TestLogSoftmaxInPlaceARM64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261217))
	lengths := []int{0, 1, 2, 3, 4, 7, 15, 16, 17, 31, 48, 64, 128, 384, 512, 1025}

	for _, n := range lengths {
		orig := make([]float32, n)
		for i := range orig {
			orig[i] = float32(rng.NormFloat64() * 5.0)
		}
		want := refLogSoftmaxF64(orig)

		got := append([]float32(nil), orig...)
		LogSoftmaxInPlace(got)

		var expSum float64
		for i := range want {
			if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
				t.Fatalf("LogSoftmaxInPlace(n=%d)[%d] = %g (non-finite)", n, i, got[i])
			}
			expSum += math.Exp(float64(got[i]))
			diff := math.Abs(float64(got[i] - want[i]))
			tol := math.Max(1e-4, math.Abs(float64(want[i]))*1e-4)
			if diff > tol {
				t.Fatalf("LogSoftmaxInPlace(n=%d)[%d] = %g, want %g (diff=%g > %g)",
					n, i, got[i], want[i], diff, tol)
			}
		}
		if n > 0 && math.Abs(expSum-1.0) > 1e-4 {
			t.Fatalf("LogSoftmaxInPlace(n=%d) sum(exp(y)) = %g, want 1.0", n, expSum)
		}
	}

	// 极端大偏移与全负值测试
	for _, tc := range []struct {
		name string
		in   []float32
	}{
		{"all_neg_large", []float32{-1000, -1001, -999, -1005, -1000.5}},
		{"all_pos_large", []float32{500, 502, 498, 501, 499, 500.5, 497, 501.5}},
		{"wide_range", []float32{-200, 0, -100, -50, 10, -150, 10.5, -90, 9.5}},
	} {
		want := refLogSoftmaxF64(tc.in)
		got := append([]float32(nil), tc.in...)
		LogSoftmaxInPlace(got)
		for i := range want {
			diff := math.Abs(float64(got[i] - want[i]))
			tol := math.Max(1e-4, math.Abs(float64(want[i]))*1e-4)
			if diff > tol {
				t.Fatalf("LogSoftmaxInPlace(%s)[%d] = %g, want %g (diff=%g)", tc.name, i, got[i], want[i], diff)
			}
		}
	}
}

func TestSSRUUpdateARM64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261218))
	lengths := []int{0, 1, 2, 3, 4, 7, 15, 16, 17, 31, 64, 384, 512, 1536}

	for _, n := range lengths {
		cOrig := make([]float32, n)
		gate := make([]float32, n)
		xProj := make([]float32, n)
		for i := 0; i < n; i++ {
			cOrig[i] = float32(rng.NormFloat64() * 3.0)
			gate[i] = float32(rng.NormFloat64() * 4.0)
			xProj[i] = float32(rng.NormFloat64() * 3.0)
		}
		if n >= 3 {
			gate[0] = -100.0
			gate[1] = 0.0
			gate[2] = 100.0
		}

		wantH := make([]float32, n)
		wantC := append([]float32(nil), cOrig...)
		ssruUpdateGeneric(wantH, wantC, gate, xProj)

		gotH := make([]float32, n)
		gotC := append([]float32(nil), cOrig...)
		SSRUUpdate(gotH, gotC, gate, xProj)

		for i := 0; i < n; i++ {
			if diff := math.Abs(float64(gotC[i] - wantC[i])); diff > 1e-5 {
				t.Fatalf("SSRUUpdate(n=%d) c[%d] = %g, want %g (diff=%g)", n, i, gotC[i], wantC[i], diff)
			}
			if diff := math.Abs(float64(gotH[i] - wantH[i])); diff > 1e-5 {
				t.Fatalf("SSRUUpdate(n=%d) h[%d] = %g, want %g (diff=%g)", n, i, gotH[i], wantH[i], diff)
			}
		}
	}
}

func TestAttentionHeadF32ARM64(t *testing.T) {
	rng := rand.New(rand.NewSource(20261219))
	headDims := []int{48, 64, 32}
	seqLens := []int{1, 4, 17, 64}

	for _, headDim := range headDims {
		scale := float32(1.0 / math.Sqrt(float64(headDim)))
		for _, seqLen := range seqLens {
			for _, strideMult := range []int{1, 8} {
				kStride := headDim * strideMult
				vStride := headDim * strideMult

				q := make([]float32, headDim)
				for i := range q {
					q[i] = float32(rng.NormFloat64())
				}
				k := make([]float32, seqLen*kStride)
				v := make([]float32, seqLen*vStride)
				for i := range k {
					k[i] = float32(rng.NormFloat64())
				}
				for i := range v {
					v[i] = float32(rng.NormFloat64())
				}

				// Float64 参考计算
				refScores := make([]float64, seqLen)
				maxScore := math.Inf(-1)
				for tt := 0; tt < seqLen; tt++ {
					var dot float64
					kOff := tt * kStride
					for d := 0; d < headDim; d++ {
						dot += float64(q[d]) * float64(k[kOff+d])
					}
					s := dot * float64(scale)
					refScores[tt] = s
					if s > maxScore {
						maxScore = s
					}
				}
				var sumExp float64
				refWeights := make([]float64, seqLen)
				for tt := 0; tt < seqLen; tt++ {
					w := math.Exp(refScores[tt] - maxScore)
					refWeights[tt] = w
					sumExp += w
				}
				for tt := 0; tt < seqLen; tt++ {
					refWeights[tt] /= sumExp
				}
				refOut := make([]float64, headDim)
				for tt := 0; tt < seqLen; tt++ {
					w := refWeights[tt]
					vOff := tt * vStride
					for d := 0; d < headDim; d++ {
						refOut[d] += w * float64(v[vOff+d])
					}
				}

				// 1. 直接验证 qktScale（含 NEON 48/64 路径与 32 回退路径）
				gotScores := make([]float32, seqLen)
				qktScale(gotScores, q, k, seqLen, headDim, kStride, scale)
				for tt := 0; tt < seqLen; tt++ {
					diff := math.Abs(float64(gotScores[tt]) - refScores[tt])
					tol := math.Max(1e-4, math.Abs(refScores[tt])*1e-4)
					if diff > tol {
						t.Fatalf("qktScale(headDim=%d,seqLen=%d,stride=%d)[%d] = %g, want %g (diff=%g)",
							headDim, seqLen, kStride, tt, gotScores[tt], refScores[tt], diff)
					}
				}

				// 2. 直接验证 pvAccum（含零权重跳过路径与 NEON 48/64 路径）
				weightsF32 := make([]float32, seqLen)
				for tt := 0; tt < seqLen; tt++ {
					weightsF32[tt] = float32(refWeights[tt])
				}
				gotOutPV := make([]float32, headDim)
				// 预先写入脏值以验证 pvAccum 完整覆盖 out[:headDim]
				for d := range gotOutPV {
					gotOutPV[d] = 999.0
				}
				pvAccum(gotOutPV, weightsF32, v, seqLen, headDim, vStride)
				for d := 0; d < headDim; d++ {
					diff := math.Abs(float64(gotOutPV[d]) - refOut[d])
					tol := math.Max(1e-4, math.Abs(refOut[d])*1e-4)
					if diff > tol {
						t.Fatalf("pvAccum(headDim=%d,seqLen=%d,stride=%d)[%d] = %g, want %g (diff=%g)",
							headDim, seqLen, vStride, d, gotOutPV[d], refOut[d], diff)
					}
				}

				// 3. 验证零权重掩码情况下的 pvAccum
				if seqLen >= 4 {
					sparseW := append([]float32(nil), weightsF32...)
					sparseW[1] = 0
					sparseW[seqLen-1] = 0
					refSparse := make([]float64, headDim)
					for tt := 0; tt < seqLen; tt++ {
						w := float64(sparseW[tt])
						vOff := tt * vStride
						for d := 0; d < headDim; d++ {
							refSparse[d] += w * float64(v[vOff+d])
						}
					}
					gotSparse := make([]float32, headDim)
					pvAccum(gotSparse, sparseW, v, seqLen, headDim, vStride)
					for d := 0; d < headDim; d++ {
						diff := math.Abs(float64(gotSparse[d]) - refSparse[d])
						tol := math.Max(1e-4, math.Abs(refSparse[d])*1e-4)
						if diff > tol {
							t.Fatalf("pvAccum sparse(headDim=%d,seqLen=%d)[%d] = %g, want %g (diff=%g)",
								headDim, seqLen, d, gotSparse[d], refSparse[d], diff)
						}
					}
				}

				// 4. 端到端验证 AttentionHeadF32
				gotAttnOut := make([]float32, headDim)
				attnScores := make([]float32, seqLen)
				AttentionHeadF32(gotAttnOut, q, k, v, attnScores, seqLen, headDim, kStride, vStride, scale)
				for d := 0; d < headDim; d++ {
					diff := math.Abs(float64(gotAttnOut[d]) - refOut[d])
					tol := math.Max(1e-4, math.Abs(refOut[d])*1e-4)
					if diff > tol {
						t.Fatalf("AttentionHeadF32(headDim=%d,seqLen=%d,stride=%d)[%d] = %g, want %g (diff=%g)",
							headDim, seqLen, kStride, d, gotAttnOut[d], refOut[d], diff)
					}
				}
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

func BenchmarkAttentionOpsARM64(b *testing.B) {
	rng := rand.New(rand.NewSource(710))
	for _, headDim := range []int{48, 64} {
		const seqLen = 64
		stride := headDim * 8
		q := make([]float32, headDim)
		k := make([]float32, seqLen*stride)
		v := make([]float32, seqLen*stride)
		scores := make([]float32, seqLen)
		out := make([]float32, headDim)
		for i := range q {
			q[i] = float32(rng.NormFloat64())
		}
		for i := range k {
			k[i] = float32(rng.NormFloat64())
			v[i] = float32(rng.NormFloat64())
		}
		scale := float32(1.0 / math.Sqrt(float64(headDim)))

		b.Run(fmt.Sprintf("QKT_D%d_S%d/neon", headDim, seqLen), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				qktScaleNEON(&scores[0], &q[0], &k[0], seqLen, headDim, stride, scale)
			}
		})
		b.Run(fmt.Sprintf("PV_D%d_S%d/neon", headDim, seqLen), func(b *testing.B) {
			qktScaleNEON(&scores[0], &q[0], &k[0], seqLen, headDim, stride, scale)
			SoftmaxInPlace(scores)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				pvAccumNEON(&out[0], &scores[0], &v[0], seqLen, headDim, stride)
			}
		})
	}
}
