//go:build amd64

#include "textflag.h"

// =============================================================================
// AVX-512F & AVX2+FMA 逐元素 F32 算子汇编内核（ops_amd64.s）
// =============================================================================
//
// 包含算子：
//   1) reluF32AVX512     : 原位 ReLU 激活（512-bit，64/16 floats/iter + 标量尾）
//   2) reluF32AVX2       : 原位 ReLU 激活（256-bit，32/8 floats/iter + 标量尾）
//   3) layerNormRowAVX512: 单行 LayerNorm 融合内核（512-bit，均值 -> 中心化方差 -> 融合仿射）
//   4) layerNormRowAVX2  : 单行 LayerNorm 融合内核（256-bit，均值 -> 中心化方差 -> 融合仿射）
//
// 寄存器分配表：
//   1) reluF32AVX512(x *float32, n int):
//      GP : SI = x 指针, CX = 剩余元素计数
//      ZMM: Z0 = 全零向量 (VPXORD), Z1..Z4 = 4 路展开计算寄存器（X0/X1 用于标量尾）
//   2) reluF32AVX2(x *float32, n int):
//      GP : SI = x 指针, CX = 剩余元素计数
//      YMM: Y0 = 全零向量 (VXORPS), Y1..Y4 = 4 路展开计算寄存器（X0/X1 用于标量尾）
//   3) layerNormRowAVX512(dst, src, scale, bias *float32, dim int, eps float32):
//      GP : DI = dst 基址/当前指针, R11 = src 基址, SI = src 当前扫描指针,
//           R8 = scale 指针, R9 = bias 指针, R10 = dim 总长度, CX = 循环计数, AX = 常量构造
//      ZMM: Pass 1 (均值): Z0..Z3 = 4 路浮点累加器, Z4/Y4/X4 = 水平归约临时寄存器
//           常量广播: X6 = invDim (Pass 1->2 间保留), Z5 = broadcast(mean), Z6 = broadcast(invStd)
//           Pass 2 (方差): Z0..Z3 = 4 路平方和累加器, Z7..Z10 = (src - mean) 临时向量
//           Pass 3 (融合归一化): Z0..Z3 = (src - mean)*invStd*scale + bias, Z7..Z10 = scale 向量
//   4) layerNormRowAVX2(dst, src, scale, bias *float32, dim int, eps float32):
//      GP : 与 layerNormRowAVX512 相同（DI/R11/SI/R8/R9/R10/CX/AX）
//      YMM: Pass 1 (均值): Y0..Y3 = 4 路累加器, X4 = 水平归约临时寄存器
//           常量广播: X6 = invDim (Pass 1->2 间保留), Y5 = broadcast(mean), Y6 = broadcast(invStd)
//           Pass 2 (方差): Y0..Y3 = 4 路平方和累加器, Y7..Y10 = (src - mean) 临时向量
//           Pass 3 (融合归一化): Y0..Y3 = (src - mean)*invStd*scale + bias, Y7..Y10 = scale 向量
//
// 安全与数值约定：
//   - Pass 1 与 Pass 2 仅读取 src，直到 Pass 3 才写入 dst，天然支持原位 dst == src。
//   - 仅在每个函数退出前执行一次 VZEROUPPER，消除 AVX/SSE 切换惩罚。
//   - invStd = 1 / sqrt(float64(variance + eps)) 采用双精度开方与倒数，确保与 generic 实现高精度一致。
// =============================================================================

// func reluF32AVX512(x *float32, n int)
// 使用 AVX-512F VMAXPS 执行原位 ReLU（64 floats/iter 4 路展开 + 16 floats/iter + 标量尾）。
TEXT ·reluF32AVX512(SB), NOSPLIT, $0-16
	MOVQ   x+0(FP), SI
	MOVQ   n+8(FP), CX
	VPXORD Z0, Z0, Z0

	CMPQ CX, $64
	JL   relu_avx512_16

relu_avx512_64:
	VMAXPS  0(SI), Z0, Z1
	VMOVUPS Z1, 0(SI)
	VMAXPS  64(SI), Z0, Z2
	VMOVUPS Z2, 64(SI)
	VMAXPS  128(SI), Z0, Z3
	VMOVUPS Z3, 128(SI)
	VMAXPS  192(SI), Z0, Z4
	VMOVUPS Z4, 192(SI)
	ADDQ    $256, SI
	SUBQ    $64, CX
	CMPQ    CX, $64
	JGE     relu_avx512_64

relu_avx512_16:
	CMPQ CX, $16
	JL   relu_avx512_scalar_check

relu_avx512_16_loop:
	VMAXPS  (SI), Z0, Z1
	VMOVUPS Z1, (SI)
	ADDQ    $64, SI
	SUBQ    $16, CX
	CMPQ    CX, $16
	JGE     relu_avx512_16_loop

relu_avx512_scalar_check:
	CMPQ CX, $0
	JLE  relu_avx512_done

relu_avx512_scalar:
	VMOVSS (SI), X1
	VMAXSS X1, X0, X1
	VMOVSS X1, (SI)
	ADDQ   $4, SI
	DECQ   CX
	JNZ    relu_avx512_scalar

relu_avx512_done:
	VZEROUPPER
	RET

// func reluF32AVX2(x *float32, n int)
// 使用 AVX2 VMAXPS 执行原位 ReLU（32 floats/iter 4 路展开 + 8 floats/iter + 标量尾）。
TEXT ·reluF32AVX2(SB), NOSPLIT, $0-16
	MOVQ   x+0(FP), SI
	MOVQ   n+8(FP), CX
	VXORPS Y0, Y0, Y0

	CMPQ CX, $32
	JL   relu_avx2_8

relu_avx2_32:
	VMAXPS  0(SI), Y0, Y1
	VMOVUPS Y1, 0(SI)
	VMAXPS  32(SI), Y0, Y2
	VMOVUPS Y2, 32(SI)
	VMAXPS  64(SI), Y0, Y3
	VMOVUPS Y3, 64(SI)
	VMAXPS  96(SI), Y0, Y4
	VMOVUPS Y4, 96(SI)
	ADDQ    $128, SI
	SUBQ    $32, CX
	CMPQ    CX, $32
	JGE     relu_avx2_32

relu_avx2_8:
	CMPQ CX, $8
	JL   relu_avx2_scalar_check

relu_avx2_8_loop:
	VMAXPS  (SI), Y0, Y1
	VMOVUPS Y1, (SI)
	ADDQ    $32, SI
	SUBQ    $8, CX
	CMPQ    CX, $8
	JGE     relu_avx2_8_loop

relu_avx2_scalar_check:
	CMPQ CX, $0
	JLE  relu_avx2_done

relu_avx2_scalar:
	VMOVSS (SI), X1
	VMAXSS X1, X0, X1
	VMOVSS X1, (SI)
	ADDQ   $4, SI
	DECQ   CX
	JNZ    relu_avx2_scalar

relu_avx2_done:
	VZEROUPPER
	RET

// func layerNormRowAVX512(dst, src, scale, bias *float32, dim int, eps float32)
// AVX-512F 单行 LayerNorm 融合内核：
//   Pass 1: 4 路展开 64/16 floats/iter 累加均值 mean = sum(src) / dim
//   Pass 2: 4 路展开 64/16 floats/iter 计算中心化平方和 sum((src - mean)^2) 与 invStd
//   Pass 3: 4 路展开 64/16 floats/iter 融合计算 dst = (src - mean) * invStd * scale + bias
TEXT ·layerNormRowAVX512(SB), NOSPLIT, $0-44
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), R11
	MOVQ scale+16(FP), R8
	MOVQ bias+24(FP), R9
	MOVQ dim+32(FP), R10

	CMPQ R10, $0
	JLE  ln512_done

	// ==================== Pass 1: 均值累加 ====================
	MOVQ   R11, SI
	MOVQ   R10, CX
	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3

	CMPQ CX, $64
	JL   ln512_mean_16

ln512_mean_64:
	VADDPS 0(SI), Z0, Z0
	VADDPS 64(SI), Z1, Z1
	VADDPS 128(SI), Z2, Z2
	VADDPS 192(SI), Z3, Z3
	ADDQ   $256, SI
	SUBQ   $64, CX
	CMPQ   CX, $64
	JGE    ln512_mean_64

	VADDPS Z1, Z0, Z0
	VADDPS Z3, Z2, Z2
	VADDPS Z2, Z0, Z0

ln512_mean_16:
	CMPQ CX, $16
	JL   ln512_mean_reduce

ln512_mean_16_loop:
	VADDPS (SI), Z0, Z0
	ADDQ   $64, SI
	SUBQ   $16, CX
	CMPQ   CX, $16
	JGE    ln512_mean_16_loop

ln512_mean_reduce:
	VEXTRACTF64X4 $1, Z0, Y4
	VADDPS        Y4, Y0, Y0
	VEXTRACTF128  $1, Y0, X4
	VADDPS        X4, X0, X0
	VHADDPS       X0, X0, X0
	VHADDPS       X0, X0, X0

	CMPQ CX, $0
	JLE  ln512_mean_finish

ln512_mean_scalar:
	VADDSS (SI), X0, X0
	ADDQ   $4, SI
	DECQ   CX
	JNZ    ln512_mean_scalar

ln512_mean_finish:
	// 计算 invDim = 1.0 / float32(dim) 保留在 X6，mean = sum * invDim 广播至 Z5
	VXORPS       X7, X7, X7
	VCVTSI2SSQ    R10, X7, X7
	MOVL         $0x3f800000, AX
	VMOVD        AX, X6
	VDIVSS       X7, X6, X6
	VMULSS       X6, X0, X0
	VBROADCASTSS X0, Z5

	// ==================== Pass 2: 中心化平方和 ====================
	MOVQ   R11, SI
	MOVQ   R10, CX
	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3

	CMPQ CX, $64
	JL   ln512_var_16

ln512_var_64:
	VMOVUPS     0(SI), Z7
	VSUBPS      Z5, Z7, Z7
	VFMADD231PS Z7, Z7, Z0
	VMOVUPS     64(SI), Z8
	VSUBPS      Z5, Z8, Z8
	VFMADD231PS Z8, Z8, Z1
	VMOVUPS     128(SI), Z9
	VSUBPS      Z5, Z9, Z9
	VFMADD231PS Z9, Z9, Z2
	VMOVUPS     192(SI), Z10
	VSUBPS      Z5, Z10, Z10
	VFMADD231PS Z10, Z10, Z3
	ADDQ        $256, SI
	SUBQ        $64, CX
	CMPQ        CX, $64
	JGE         ln512_var_64

	VADDPS Z1, Z0, Z0
	VADDPS Z3, Z2, Z2
	VADDPS Z2, Z0, Z0

ln512_var_16:
	CMPQ CX, $16
	JL   ln512_var_reduce

ln512_var_16_loop:
	VMOVUPS     (SI), Z7
	VSUBPS      Z5, Z7, Z7
	VFMADD231PS Z7, Z7, Z0
	ADDQ        $64, SI
	SUBQ        $16, CX
	CMPQ        CX, $16
	JGE         ln512_var_16_loop

ln512_var_reduce:
	VEXTRACTF64X4 $1, Z0, Y4
	VADDPS        Y4, Y0, Y0
	VEXTRACTF128  $1, Y0, X4
	VADDPS        X4, X0, X0
	VHADDPS       X0, X0, X0
	VHADDPS       X0, X0, X0

	CMPQ CX, $0
	JLE  ln512_var_finish

ln512_var_scalar:
	VMOVSS      (SI), X7
	VSUBSS      X5, X7, X7
	VFMADD231SS X7, X7, X0
	ADDQ        $4, SI
	DECQ        CX
	JNZ         ln512_var_scalar

ln512_var_finish:
	// variance = sumSq * invDim; invStd = float32(1.0 / sqrt(float64(variance + eps)))
	VMULSS       X6, X0, X0
	VADDSS       eps+40(FP), X0, X0
	VCVTSS2SD    X0, X0, X0
	VSQRTSD      X0, X0, X0
	MOVQ         $0x3ff0000000000000, AX
	VMOVQ        AX, X7
	VDIVSD       X0, X7, X7
	VCVTSD2SS    X7, X7, X7
	VBROADCASTSS X7, Z6

	// ==================== Pass 3: 融合归一化与仿射变换 ====================
	// dst[i] = (src[i] - mean) * invStd * scale[i] + bias[i]
	MOVQ R11, SI
	MOVQ R10, CX

	CMPQ CX, $64
	JL   ln512_norm_16

ln512_norm_64:
	VMOVUPS     0(SI), Z0
	VSUBPS      Z5, Z0, Z0
	VMULPS      Z6, Z0, Z0
	VMOVUPS     0(R8), Z7
	VFMADD213PS 0(R9), Z7, Z0
	VMOVUPS     Z0, 0(DI)

	VMOVUPS     64(SI), Z1
	VSUBPS      Z5, Z1, Z1
	VMULPS      Z6, Z1, Z1
	VMOVUPS     64(R8), Z8
	VFMADD213PS 64(R9), Z8, Z1
	VMOVUPS     Z1, 64(DI)

	VMOVUPS     128(SI), Z2
	VSUBPS      Z5, Z2, Z2
	VMULPS      Z6, Z2, Z2
	VMOVUPS     128(R8), Z9
	VFMADD213PS 128(R9), Z9, Z2
	VMOVUPS     Z2, 128(DI)

	VMOVUPS     192(SI), Z3
	VSUBPS      Z5, Z3, Z3
	VMULPS      Z6, Z3, Z3
	VMOVUPS     192(R8), Z10
	VFMADD213PS 192(R9), Z10, Z3
	VMOVUPS     Z3, 192(DI)

	ADDQ $256, SI
	ADDQ $256, DI
	ADDQ $256, R8
	ADDQ $256, R9
	SUBQ $64, CX
	CMPQ CX, $64
	JGE  ln512_norm_64

ln512_norm_16:
	CMPQ CX, $16
	JL   ln512_norm_scalar_check

ln512_norm_16_loop:
	VMOVUPS     (SI), Z0
	VSUBPS      Z5, Z0, Z0
	VMULPS      Z6, Z0, Z0
	VMOVUPS     (R8), Z7
	VFMADD213PS (R9), Z7, Z0
	VMOVUPS     Z0, (DI)
	ADDQ        $64, SI
	ADDQ        $64, DI
	ADDQ        $64, R8
	ADDQ        $64, R9
	SUBQ        $16, CX
	CMPQ        CX, $16
	JGE         ln512_norm_16_loop

ln512_norm_scalar_check:
	CMPQ CX, $0
	JLE  ln512_done

ln512_norm_scalar:
	VMOVSS      (SI), X0
	VSUBSS      X5, X0, X0
	VMULSS      X6, X0, X0
	VMOVSS      (R8), X7
	VFMADD213SS (R9), X7, X0
	VMOVSS      X0, (DI)
	ADDQ        $4, SI
	ADDQ        $4, DI
	ADDQ        $4, R8
	ADDQ        $4, R9
	DECQ        CX
	JNZ         ln512_norm_scalar

ln512_done:
	VZEROUPPER
	RET

// func layerNormRowAVX2(dst, src, scale, bias *float32, dim int, eps float32)
// AVX2 + FMA 单行 LayerNorm 融合内核：
//   Pass 1: 4 路展开 32/8 floats/iter 累加均值 mean = sum(src) / dim
//   Pass 2: 4 路展开 32/8 floats/iter 计算中心化平方和 sum((src - mean)^2) 与 invStd
//   Pass 3: 4 路展开 32/8 floats/iter 融合计算 dst = (src - mean) * invStd * scale + bias
TEXT ·layerNormRowAVX2(SB), NOSPLIT, $0-44
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), R11
	MOVQ scale+16(FP), R8
	MOVQ bias+24(FP), R9
	MOVQ dim+32(FP), R10

	CMPQ R10, $0
	JLE  ln2_done

	// ==================== Pass 1: 均值累加 ====================
	MOVQ   R11, SI
	MOVQ   R10, CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3

	CMPQ CX, $32
	JL   ln2_mean_8

ln2_mean_32:
	VADDPS 0(SI), Y0, Y0
	VADDPS 32(SI), Y1, Y1
	VADDPS 64(SI), Y2, Y2
	VADDPS 96(SI), Y3, Y3
	ADDQ   $128, SI
	SUBQ   $32, CX
	CMPQ   CX, $32
	JGE    ln2_mean_32

	VADDPS Y1, Y0, Y0
	VADDPS Y3, Y2, Y2
	VADDPS Y2, Y0, Y0

ln2_mean_8:
	CMPQ CX, $8
	JL   ln2_mean_reduce

ln2_mean_8_loop:
	VADDPS (SI), Y0, Y0
	ADDQ   $32, SI
	SUBQ   $8, CX
	CMPQ   CX, $8
	JGE    ln2_mean_8_loop

ln2_mean_reduce:
	VEXTRACTF128 $1, Y0, X4
	VADDPS       X4, X0, X0
	VHADDPS      X0, X0, X0
	VHADDPS      X0, X0, X0

	CMPQ CX, $0
	JLE  ln2_mean_finish

ln2_mean_scalar:
	VADDSS (SI), X0, X0
	ADDQ   $4, SI
	DECQ   CX
	JNZ    ln2_mean_scalar

ln2_mean_finish:
	// 计算 invDim = 1.0 / float32(dim) 保留在 X6，mean = sum * invDim 广播至 Y5
	VXORPS       X7, X7, X7
	VCVTSI2SSQ    R10, X7, X7
	MOVL         $0x3f800000, AX
	VMOVD        AX, X6
	VDIVSS       X7, X6, X6
	VMULSS       X6, X0, X0
	VBROADCASTSS X0, Y5

	// ==================== Pass 2: 中心化平方和 ====================
	MOVQ   R11, SI
	MOVQ   R10, CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3

	CMPQ CX, $32
	JL   ln2_var_8

ln2_var_32:
	VMOVUPS     0(SI), Y7
	VSUBPS      Y5, Y7, Y7
	VFMADD231PS Y7, Y7, Y0
	VMOVUPS     32(SI), Y8
	VSUBPS      Y5, Y8, Y8
	VFMADD231PS Y8, Y8, Y1
	VMOVUPS     64(SI), Y9
	VSUBPS      Y5, Y9, Y9
	VFMADD231PS Y9, Y9, Y2
	VMOVUPS     96(SI), Y10
	VSUBPS      Y5, Y10, Y10
	VFMADD231PS Y10, Y10, Y3
	ADDQ        $128, SI
	SUBQ        $32, CX
	CMPQ        CX, $32
	JGE         ln2_var_32

	VADDPS Y1, Y0, Y0
	VADDPS Y3, Y2, Y2
	VADDPS Y2, Y0, Y0

ln2_var_8:
	CMPQ CX, $8
	JL   ln2_var_reduce

ln2_var_8_loop:
	VMOVUPS     (SI), Y7
	VSUBPS      Y5, Y7, Y7
	VFMADD231PS Y7, Y7, Y0
	ADDQ        $32, SI
	SUBQ        $8, CX
	CMPQ        CX, $8
	JGE         ln2_var_8_loop

ln2_var_reduce:
	VEXTRACTF128 $1, Y0, X4
	VADDPS       X4, X0, X0
	VHADDPS      X0, X0, X0
	VHADDPS      X0, X0, X0

	CMPQ CX, $0
	JLE  ln2_var_finish

ln2_var_scalar:
	VMOVSS      (SI), X7
	VSUBSS      X5, X7, X7
	VFMADD231SS X7, X7, X0
	ADDQ        $4, SI
	DECQ        CX
	JNZ         ln2_var_scalar

ln2_var_finish:
	// variance = sumSq * invDim; invStd = float32(1.0 / sqrt(float64(variance + eps)))
	VMULSS       X6, X0, X0
	VADDSS       eps+40(FP), X0, X0
	VCVTSS2SD    X0, X0, X0
	VSQRTSD      X0, X0, X0
	MOVQ         $0x3ff0000000000000, AX
	VMOVQ        AX, X7
	VDIVSD       X0, X7, X7
	VCVTSD2SS    X7, X7, X7
	VBROADCASTSS X7, Y6

	// ==================== Pass 3: 融合归一化与仿射变换 ====================
	// dst[i] = (src[i] - mean) * invStd * scale[i] + bias[i]
	MOVQ R11, SI
	MOVQ R10, CX

	CMPQ CX, $32
	JL   ln2_norm_8

ln2_norm_32:
	VMOVUPS     0(SI), Y0
	VSUBPS      Y5, Y0, Y0
	VMULPS      Y6, Y0, Y0
	VMOVUPS     0(R8), Y7
	VFMADD213PS 0(R9), Y7, Y0
	VMOVUPS     Y0, 0(DI)

	VMOVUPS     32(SI), Y1
	VSUBPS      Y5, Y1, Y1
	VMULPS      Y6, Y1, Y1
	VMOVUPS     32(R8), Y8
	VFMADD213PS 32(R9), Y8, Y1
	VMOVUPS     Y1, 32(DI)

	VMOVUPS     64(SI), Y2
	VSUBPS      Y5, Y2, Y2
	VMULPS      Y6, Y2, Y2
	VMOVUPS     64(R8), Y9
	VFMADD213PS 64(R9), Y9, Y2
	VMOVUPS     Y2, 64(DI)

	VMOVUPS     96(SI), Y3
	VSUBPS      Y5, Y3, Y3
	VMULPS      Y6, Y3, Y3
	VMOVUPS     96(R8), Y10
	VFMADD213PS 96(R9), Y10, Y3
	VMOVUPS     Y3, 96(DI)

	ADDQ $128, SI
	ADDQ $128, DI
	ADDQ $128, R8
	ADDQ $128, R9
	SUBQ $32, CX
	CMPQ CX, $32
	JGE  ln2_norm_32

ln2_norm_8:
	CMPQ CX, $8
	JL   ln2_norm_scalar_check

ln2_norm_8_loop:
	VMOVUPS     (SI), Y0
	VSUBPS      Y5, Y0, Y0
	VMULPS      Y6, Y0, Y0
	VMOVUPS     (R8), Y7
	VFMADD213PS (R9), Y7, Y0
	VMOVUPS     Y0, (DI)
	ADDQ        $32, SI
	ADDQ        $32, DI
	ADDQ        $32, R8
	ADDQ        $32, R9
	SUBQ        $8, CX
	CMPQ        CX, $8
	JGE         ln2_norm_8_loop

ln2_norm_scalar_check:
	CMPQ CX, $0
	JLE  ln2_done

ln2_norm_scalar:
	VMOVSS      (SI), X0
	VSUBSS      X5, X0, X0
	VMULSS      X6, X0, X0
	VMOVSS      (R8), X7
	VFMADD213SS (R9), X7, X0
	VMOVSS      X0, (DI)
	ADDQ        $4, SI
	ADDQ        $4, DI
	ADDQ        $4, R8
	ADDQ        $4, R9
	DECQ        CX
	JNZ         ln2_norm_scalar

ln2_done:
	VZEROUPPER
	RET

// =============================================================================
// Softmax & SSRU 融合算子常量表（Cody-Waite + 5 次 Chebyshev Minimax expf）
// =============================================================================
DATA exp_consts<>+0(SB)/4,  $0xc2b00000 // -88.0 (clamp_lo)
DATA exp_consts<>+4(SB)/4,  $0x42b00000 // +88.0 (clamp_hi)
DATA exp_consts<>+8(SB)/4,  $0x3fb8aa3b // 1.4426950408889634 (log2e)
DATA exp_consts<>+12(SB)/4, $0x3f317200 // 0.693145751953125  (ln2_hi)
DATA exp_consts<>+16(SB)/4, $0x35bfbe8e // 1.428606765330187e-6 (ln2_lo)
DATA exp_consts<>+20(SB)/4, $0x3c091ec1 // 0.008369148708879948 (c5)
DATA exp_consts<>+24(SB)/4, $0x3d2bb1b1 // 0.041917506605386734 (c4)
DATA exp_consts<>+28(SB)/4, $0x3e2aaa3e // 0.16666504740715027  (c3)
DATA exp_consts<>+32(SB)/4, $0x3efffe85 // 0.49998870491981506  (c2)
DATA exp_consts<>+36(SB)/4, $0x3f800000 // 1.0 (one)
DATA exp_consts<>+40(SB)/4, $0x0000007f // 127 (int32 exponent bias)
GLOBL exp_consts<>(SB), RODATA|NOPTR, $44

// func softmaxAVX512(x *float32, n int)
// AVX-512F 原位 Softmax（16 floats/iter + 标量尾）：
//   Pass 1: VMAXPS 归约最大值 maxVal
//   Pass 2: SIMD Cody-Waite + 5 次多项式计算 exp(x - maxVal)，回写 x 并累加 sum
//   Pass 3: SIMD 乘以 1.0 / sum
// 注意：仅使用纯 AVX-512F（Z0..Z16）与 VEX AVX/FMA（X0..X15/Y0..Y15），不依赖 AVX512VL/DQ。
TEXT ·softmaxAVX512(SB), NOSPLIT, $0-16
	MOVQ x+0(FP), R11
	MOVQ n+8(FP), R10

	CMPQ R10, $0
	JLE  sm512_done

	// ==================== Pass 1: 最大值归约 ====================
	VBROADCASTSS (R11), Z0
	MOVQ         R11, SI
	MOVQ         R10, CX

	CMPQ CX, $16
	JL   sm512_max_scalar_check

sm512_max_16:
	VMAXPS (SI), Z0, Z0
	ADDQ   $64, SI
	SUBQ   $16, CX
	CMPQ   CX, $16
	JGE    sm512_max_16

	// 水平最大值归约 Z0 -> X0[0]
	VEXTRACTF64X4 $1, Z0, Y1
	VMAXPS        Y1, Y0, Y0
	VEXTRACTF128  $1, Y0, X1
	VMAXPS        X1, X0, X0
	VSHUFPS       $0x4E, X0, X0, X1
	VMAXPS        X1, X0, X0
	VSHUFPS       $0xB1, X0, X0, X1
	VMAXPS        X1, X0, X0

sm512_max_scalar_check:
	CMPQ CX, $0
	JLE  sm512_max_done

sm512_max_scalar:
	VMAXSS (SI), X0, X0
	ADDQ   $4, SI
	DECQ   CX
	JNZ    sm512_max_scalar

sm512_max_done:
	VBROADCASTSS X0, Z5

	// ==================== Pass 2: exp(x - maxVal) 与求和 ====================
	VPXORD       Z6, Z6, Z6
	VBROADCASTSS exp_consts<>+0(SB), Z7   // -88.0
	VBROADCASTSS exp_consts<>+8(SB), Z8   // log2e
	VBROADCASTSS exp_consts<>+12(SB), Z9  // ln2_hi
	VBROADCASTSS exp_consts<>+16(SB), Z10 // ln2_lo
	VBROADCASTSS exp_consts<>+20(SB), Z11 // c5
	VBROADCASTSS exp_consts<>+24(SB), Z12 // c4
	VBROADCASTSS exp_consts<>+28(SB), Z13 // c3
	VBROADCASTSS exp_consts<>+32(SB), Z14 // c2
	VBROADCASTSS exp_consts<>+36(SB), Z15 // 1.0
	VPBROADCASTD exp_consts<>+40(SB), Z16 // 127

	MOVQ R11, SI
	MOVQ R10, CX

	CMPQ CX, $16
	JL   sm512_exp_scalar_check

sm512_exp_16:
	VMOVUPS      (SI), Z0
	VSUBPS       Z5, Z0, Z0         // d = x - maxVal (<= 0)
	VMAXPS       Z7, Z0, Z0         // d = max(d, -88.0)
	VMULPS       Z8, Z0, Z1         // z = d * log2e
	VRNDSCALEPS  $0, Z1, Z1         // fn = round(z)
	VFNMADD231PS Z9, Z1, Z0         // r = d - fn * ln2_hi
	VFNMADD231PS Z10, Z1, Z0        // r = r - fn * ln2_lo
	VMOVAPS      Z11, Z2            // p = c5
	VFMADD213PS  Z12, Z0, Z2        // p = p*r + c4
	VFMADD213PS  Z13, Z0, Z2        // p = p*r + c3
	VFMADD213PS  Z14, Z0, Z2        // p = p*r + c2
	VFMADD213PS  Z15, Z0, Z2        // p = p*r + 1.0
	VFMADD213PS  Z15, Z0, Z2        // p = p*r + 1.0
	VCVTPS2DQ    Z1, Z1             // n = int32(fn)
	VPADDD       Z16, Z1, Z1        // n + 127
	VPSLLD       $23, Z1, Z1        // 2^n (n=-127 -> 0.0)
	VMULPS       Z1, Z2, Z2         // e = p * 2^n
	VMOVUPS      Z2, (SI)
	VADDPS       Z2, Z6, Z6
	ADDQ         $64, SI
	SUBQ         $16, CX
	CMPQ         CX, $16
	JGE          sm512_exp_16

	// 水平求和归约 Z6 -> X6[0]
	VEXTRACTF64X4 $1, Z6, Y1
	VADDPS        Y1, Y6, Y6
	VEXTRACTF128  $1, Y6, X1
	VADDPS        X1, X6, X6
	VHADDPS       X6, X6, X6
	VHADDPS       X6, X6, X6

sm512_exp_scalar_check:
	CMPQ CX, $0
	JLE  sm512_scale

sm512_exp_scalar:
	VMOVSS       (SI), X0
	VSUBSS       X5, X0, X0
	VMAXSS       X7, X0, X0
	VMULSS       X8, X0, X1
	VROUNDSS     $0, X1, X1, X1
	VFNMADD231SS X9, X1, X0
	VFNMADD231SS X10, X1, X0
	VMOVAPS      X11, X2
	VFMADD213SS  X12, X0, X2
	VFMADD213SS  X13, X0, X2
	VFMADD213SS  X14, X0, X2
	VFMADD213SS  X15, X0, X2
	VFMADD213SS  X15, X0, X2
	VCVTSS2SI    X1, AX
	ADDL         $127, AX
	SHLL         $23, AX
	VMOVD        AX, X1
	VMULSS       X1, X2, X2
	VMOVSS       X2, (SI)
	VADDSS       X2, X6, X6
	ADDQ         $4, SI
	DECQ         CX
	JNZ          sm512_exp_scalar

	// ==================== Pass 3: 乘以 invSum = 1.0 / sum ====================
sm512_scale:
	VDIVSS       X6, X15, X6
	VBROADCASTSS X6, Z6
	MOVQ         R11, SI
	MOVQ         R10, CX

	CMPQ CX, $16
	JL   sm512_scale_scalar_check

sm512_scale_16:
	VMULPS  (SI), Z6, Z0
	VMOVUPS Z0, (SI)
	ADDQ    $64, SI
	SUBQ    $16, CX
	CMPQ    CX, $16
	JGE     sm512_scale_16

sm512_scale_scalar_check:
	CMPQ CX, $0
	JLE  sm512_done

sm512_scale_scalar:
	VMULSS (SI), X6, X0
	VMOVSS X0, (SI)
	ADDQ   $4, SI
	DECQ   CX
	JNZ    sm512_scale_scalar

sm512_done:
	VZEROUPPER
	RET

// func softmaxAVX2(x *float32, n int)
// AVX2+FMA 原位 Softmax（8 floats/iter + 标量尾）：
//   Pass 1: VMAXPS 归约最大值 maxVal
//   Pass 2: SIMD Cody-Waite + 5 次多项式计算 exp(x - maxVal)，回写 x 并累加 sum
//   Pass 3: SIMD 乘以 1.0 / sum
TEXT ·softmaxAVX2(SB), NOSPLIT, $0-16
	MOVQ x+0(FP), R11
	MOVQ n+8(FP), R10

	CMPQ R10, $0
	JLE  sm2_done

	// ==================== Pass 1: 最大值归约 ====================
	VBROADCASTSS (R11), Y0
	MOVQ         R11, SI
	MOVQ         R10, CX

	CMPQ CX, $8
	JL   sm2_max_scalar_check

sm2_max_8:
	VMAXPS (SI), Y0, Y0
	ADDQ   $32, SI
	SUBQ   $8, CX
	CMPQ   CX, $8
	JGE    sm2_max_8

	// 水平最大值归约 Y0 -> X0[0]
	VEXTRACTF128 $1, Y0, X1
	VMAXPS       X1, X0, X0
	VSHUFPS      $0x4E, X0, X0, X1
	VMAXPS       X1, X0, X0
	VSHUFPS      $0xB1, X0, X0, X1
	VMAXPS       X1, X0, X0

sm2_max_scalar_check:
	CMPQ CX, $0
	JLE  sm2_max_done

sm2_max_scalar:
	VMAXSS (SI), X0, X0
	ADDQ   $4, SI
	DECQ   CX
	JNZ    sm2_max_scalar

sm2_max_done:
	VBROADCASTSS X0, Y4

	// ==================== Pass 2: exp(x - maxVal) 与求和 ====================
	VXORPS       Y3, Y3, Y3
	VBROADCASTSS exp_consts<>+0(SB), Y5   // -88.0
	VBROADCASTSS exp_consts<>+8(SB), Y6   // log2e
	VBROADCASTSS exp_consts<>+12(SB), Y7  // ln2_hi
	VBROADCASTSS exp_consts<>+16(SB), Y8  // ln2_lo
	VBROADCASTSS exp_consts<>+20(SB), Y9  // c5
	VBROADCASTSS exp_consts<>+24(SB), Y10 // c4
	VBROADCASTSS exp_consts<>+28(SB), Y11 // c3
	VBROADCASTSS exp_consts<>+32(SB), Y12 // c2
	VBROADCASTSS exp_consts<>+36(SB), Y13 // 1.0
	VPBROADCASTD exp_consts<>+40(SB), Y14 // 127

	MOVQ R11, SI
	MOVQ R10, CX

	CMPQ CX, $8
	JL   sm2_exp_scalar_check

sm2_exp_8:
	VMOVUPS      (SI), Y0
	VSUBPS       Y4, Y0, Y0         // d = x - maxVal (<= 0)
	VMAXPS       Y5, Y0, Y0         // d = max(d, -88.0)
	VMULPS       Y6, Y0, Y1         // z = d * log2e
	VROUNDPS     $0, Y1, Y1         // fn = round(z)
	VFNMADD231PS Y7, Y1, Y0         // r = d - fn * ln2_hi
	VFNMADD231PS Y8, Y1, Y0         // r = r - fn * ln2_lo
	VMOVAPS      Y9, Y2             // p = c5
	VFMADD213PS  Y10, Y0, Y2        // p = p*r + c4
	VFMADD213PS  Y11, Y0, Y2        // p = p*r + c3
	VFMADD213PS  Y12, Y0, Y2        // p = p*r + c2
	VFMADD213PS  Y13, Y0, Y2        // p = p*r + 1.0
	VFMADD213PS  Y13, Y0, Y2        // p = p*r + 1.0
	VCVTPS2DQ    Y1, Y1             // n = int32(fn)
	VPADDD       Y14, Y1, Y1        // n + 127
	VPSLLD       $23, Y1, Y1        // 2^n
	VMULPS       Y1, Y2, Y2         // e = p * 2^n
	VMOVUPS      Y2, (SI)
	VADDPS       Y2, Y3, Y3
	ADDQ         $32, SI
	SUBQ         $8, CX
	CMPQ         CX, $8
	JGE          sm2_exp_8

	// 水平求和归约 Y3 -> X3[0]
	VEXTRACTF128 $1, Y3, X1
	VADDPS       X1, X3, X3
	VHADDPS      X3, X3, X3
	VHADDPS      X3, X3, X3

sm2_exp_scalar_check:
	CMPQ CX, $0
	JLE  sm2_scale

sm2_exp_scalar:
	VMOVSS       (SI), X0
	VSUBSS       X4, X0, X0
	VMAXSS       X5, X0, X0
	VMULSS       X6, X0, X1
	VROUNDSS     $0, X1, X1, X1
	VFNMADD231SS X7, X1, X0
	VFNMADD231SS X8, X1, X0
	VMOVAPS      X9, X2
	VFMADD213SS  X10, X0, X2
	VFMADD213SS  X11, X0, X2
	VFMADD213SS  X12, X0, X2
	VFMADD213SS  X13, X0, X2
	VFMADD213SS  X13, X0, X2
	VCVTSS2SI    X1, AX
	ADDL         $127, AX
	SHLL         $23, AX
	VMOVD        AX, X1
	VMULSS       X1, X2, X2
	VMOVSS       X2, (SI)
	VADDSS       X2, X3, X3
	ADDQ         $4, SI
	DECQ         CX
	JNZ          sm2_exp_scalar

	// ==================== Pass 3: 乘以 invSum = 1.0 / sum ====================
sm2_scale:
	VDIVSS       X3, X13, X3
	VBROADCASTSS X3, Y3
	MOVQ         R11, SI
	MOVQ         R10, CX

	CMPQ CX, $8
	JL   sm2_scale_scalar_check

sm2_scale_8:
	VMULPS  (SI), Y3, Y0
	VMOVUPS Y0, (SI)
	ADDQ    $32, SI
	SUBQ    $8, CX
	CMPQ    CX, $8
	JGE     sm2_scale_8

sm2_scale_scalar_check:
	CMPQ CX, $0
	JLE  sm2_done

sm2_scale_scalar:
	VMULSS (SI), X3, X0
	VMOVSS X0, (SI)
	ADDQ   $4, SI
	DECQ   CX
	JNZ    sm2_scale_scalar

sm2_done:
	VZEROUPPER
	RET

// func ssruUpdateAVX512(h, c, gate, xProj *float32, n int)
// AVX-512F 融合 SSRU 状态更新（16 floats/iter + 标量尾）：
//   f    = 1.0 / (1.0 + exp(-gate[i]))
//   c[i] = f * c[i] + (1.0 - f) * xProj[i]
//   h[i] = max(c[i], 0)
TEXT ·ssruUpdateAVX512(SB), NOSPLIT, $0-40
	MOVQ h+0(FP), DI
	MOVQ c+8(FP), SI
	MOVQ gate+16(FP), R8
	MOVQ xProj+24(FP), R9
	MOVQ n+32(FP), CX

	CMPQ CX, $0
	JLE  ssru512_done

	VPXORD       Z4, Z4, Z4               // 0.0
	VBROADCASTSS exp_consts<>+0(SB), Z5   // -88.0
	VBROADCASTSS exp_consts<>+4(SB), Z6   // +88.0
	VBROADCASTSS exp_consts<>+8(SB), Z7   // log2e
	VBROADCASTSS exp_consts<>+12(SB), Z8  // ln2_hi
	VBROADCASTSS exp_consts<>+16(SB), Z9  // ln2_lo
	VBROADCASTSS exp_consts<>+20(SB), Z10 // c5
	VBROADCASTSS exp_consts<>+24(SB), Z11 // c4
	VBROADCASTSS exp_consts<>+28(SB), Z12 // c3
	VBROADCASTSS exp_consts<>+32(SB), Z13 // c2
	VBROADCASTSS exp_consts<>+36(SB), Z14 // 1.0
	VPBROADCASTD exp_consts<>+40(SB), Z16 // 127

	CMPQ CX, $16
	JL   ssru512_scalar_check

ssru512_16:
	VSUBPS       (R8), Z4, Z0       // x = -gate[i]
	VMAXPS       Z5, Z0, Z0         // x = max(x, -88.0)
	VMINPS       Z6, Z0, Z0         // x = min(x, +88.0)
	VMULPS       Z7, Z0, Z1         // z = x * log2e
	VRNDSCALEPS  $0, Z1, Z1         // fn = round(z)
	VFNMADD231PS Z8, Z1, Z0         // r = x - fn * ln2_hi
	VFNMADD231PS Z9, Z1, Z0         // r = r - fn * ln2_lo
	VMOVAPS      Z10, Z2            // p = c5
	VFMADD213PS  Z11, Z0, Z2        // p = p*r + c4
	VFMADD213PS  Z12, Z0, Z2        // p = p*r + c3
	VFMADD213PS  Z13, Z0, Z2        // p = p*r + c2
	VFMADD213PS  Z14, Z0, Z2        // p = p*r + 1.0
	VFMADD213PS  Z14, Z0, Z2        // p = p*r + 1.0
	VCVTPS2DQ    Z1, Z1             // n = int32(fn)
	VPADDD       Z16, Z1, Z1        // n + 127
	VPSLLD       $23, Z1, Z1        // 2^n
	VMULPS       Z1, Z2, Z2         // e = exp(-gate)
	VADDPS       Z14, Z2, Z2        // 1.0 + exp(-gate)
	VDIVPS       Z2, Z14, Z2        // f = 1.0 / (1.0 + exp(-gate))
	VSUBPS       Z2, Z14, Z0        // 1.0 - f
	VMULPS       (R9), Z0, Z0       // (1.0 - f) * xProj
	VFMADD231PS  (SI), Z2, Z0       // ci = f * c + (1.0 - f) * xProj
	VMOVUPS      Z0, (SI)           // c[i] = ci
	VMAXPS       Z4, Z0, Z0         // h[i] = max(ci, 0.0)
	VMOVUPS      Z0, (DI)
	ADDQ         $64, DI
	ADDQ         $64, SI
	ADDQ         $64, R8
	ADDQ         $64, R9
	SUBQ         $16, CX
	CMPQ         CX, $16
	JGE          ssru512_16

ssru512_scalar_check:
	CMPQ CX, $0
	JLE  ssru512_done

ssru512_scalar:
	VSUBSS       (R8), X4, X0
	VMAXSS       X5, X0, X0
	VMINSS       X6, X0, X0
	VMULSS       X7, X0, X1
	VROUNDSS     $0, X1, X1, X1
	VFNMADD231SS X8, X1, X0
	VFNMADD231SS X9, X1, X0
	VMOVAPS      X10, X2
	VFMADD213SS  X11, X0, X2
	VFMADD213SS  X12, X0, X2
	VFMADD213SS  X13, X0, X2
	VFMADD213SS  X14, X0, X2
	VFMADD213SS  X14, X0, X2
	VCVTSS2SI    X1, AX
	ADDL         $127, AX
	SHLL         $23, AX
	VMOVD        AX, X1
	VMULSS       X1, X2, X2
	VADDSS       X14, X2, X2
	VDIVSS       X2, X14, X2
	VSUBSS       X2, X14, X0
	VMULSS       (R9), X0, X0
	VFMADD231SS  (SI), X2, X0
	VMOVSS       X0, (SI)
	VMAXSS       X4, X0, X0
	VMOVSS       X0, (DI)
	ADDQ         $4, DI
	ADDQ         $4, SI
	ADDQ         $4, R8
	ADDQ         $4, R9
	DECQ         CX
	JNZ          ssru512_scalar

ssru512_done:
	VZEROUPPER
	RET

// func ssruUpdateAVX2(h, c, gate, xProj *float32, n int)
// AVX2+FMA 融合 SSRU 状态更新（8 floats/iter + 标量尾）：
//   f    = 1.0 / (1.0 + exp(-gate[i]))
//   c[i] = f * c[i] + (1.0 - f) * xProj[i]
//   h[i] = max(c[i], 0)
TEXT ·ssruUpdateAVX2(SB), NOSPLIT, $0-40
	MOVQ h+0(FP), DI
	MOVQ c+8(FP), SI
	MOVQ gate+16(FP), R8
	MOVQ xProj+24(FP), R9
	MOVQ n+32(FP), CX

	CMPQ CX, $0
	JLE  ssru2_done

	VXORPS       Y3, Y3, Y3               // 0.0
	VBROADCASTSS exp_consts<>+0(SB), Y4   // -88.0
	VBROADCASTSS exp_consts<>+4(SB), Y5   // +88.0
	VBROADCASTSS exp_consts<>+8(SB), Y6   // log2e
	VBROADCASTSS exp_consts<>+12(SB), Y7  // ln2_hi
	VBROADCASTSS exp_consts<>+16(SB), Y8  // ln2_lo
	VBROADCASTSS exp_consts<>+20(SB), Y9  // c5
	VBROADCASTSS exp_consts<>+24(SB), Y10 // c4
	VBROADCASTSS exp_consts<>+28(SB), Y11 // c3
	VBROADCASTSS exp_consts<>+32(SB), Y12 // c2
	VBROADCASTSS exp_consts<>+36(SB), Y13 // 1.0
	VPBROADCASTD exp_consts<>+40(SB), Y14 // 127

	CMPQ CX, $8
	JL   ssru2_scalar_check

ssru2_8:
	VSUBPS       (R8), Y3, Y0       // x = -gate[i]
	VMAXPS       Y4, Y0, Y0         // x = max(x, -88.0)
	VMINPS       Y5, Y0, Y0         // x = min(x, +88.0)
	VMULPS       Y6, Y0, Y1         // z = x * log2e
	VROUNDPS     $0, Y1, Y1         // fn = round(z)
	VFNMADD231PS Y7, Y1, Y0         // r = x - fn * ln2_hi
	VFNMADD231PS Y8, Y1, Y0         // r = r - fn * ln2_lo
	VMOVAPS      Y9, Y2             // p = c5
	VFMADD213PS  Y10, Y0, Y2        // p = p*r + c4
	VFMADD213PS  Y11, Y0, Y2        // p = p*r + c3
	VFMADD213PS  Y12, Y0, Y2        // p = p*r + c2
	VFMADD213PS  Y13, Y0, Y2        // p = p*r + 1.0
	VFMADD213PS  Y13, Y0, Y2        // p = p*r + 1.0
	VCVTPS2DQ    Y1, Y1             // n = int32(fn)
	VPADDD       Y14, Y1, Y1        // n + 127
	VPSLLD       $23, Y1, Y1        // 2^n
	VMULPS       Y1, Y2, Y2         // e = exp(-gate)
	VADDPS       Y13, Y2, Y2        // 1.0 + exp(-gate)
	VDIVPS       Y2, Y13, Y2        // f = 1.0 / (1.0 + exp(-gate))
	VSUBPS       Y2, Y13, Y0        // 1.0 - f
	VMULPS       (R9), Y0, Y0       // (1.0 - f) * xProj
	VFMADD231PS  (SI), Y2, Y0       // ci = f * c + (1.0 - f) * xProj
	VMOVUPS      Y0, (SI)           // c[i] = ci
	VMAXPS       Y3, Y0, Y0         // h[i] = max(ci, 0.0)
	VMOVUPS      Y0, (DI)
	ADDQ         $32, DI
	ADDQ         $32, SI
	ADDQ         $32, R8
	ADDQ         $32, R9
	SUBQ         $8, CX
	CMPQ         CX, $8
	JGE          ssru2_8

ssru2_scalar_check:
	CMPQ CX, $0
	JLE  ssru2_done

ssru2_scalar:
	VSUBSS       (R8), X3, X0
	VMAXSS       X4, X0, X0
	VMINSS       X5, X0, X0
	VMULSS       X6, X0, X1
	VROUNDSS     $0, X1, X1, X1
	VFNMADD231SS X7, X1, X0
	VFNMADD231SS X8, X1, X0
	VMOVAPS      X9, X2
	VFMADD213SS  X10, X0, X2
	VFMADD213SS  X11, X0, X2
	VFMADD213SS  X12, X0, X2
	VFMADD213SS  X13, X0, X2
	VFMADD213SS  X13, X0, X2
	VCVTSS2SI    X1, AX
	ADDL         $127, AX
	SHLL         $23, AX
	VMOVD        AX, X1
	VMULSS       X1, X2, X2
	VADDSS       X13, X2, X2
	VDIVSS       X2, X13, X2
	VSUBSS       X2, X13, X0
	VMULSS       (R9), X0, X0
	VFMADD231SS  (SI), X2, X0
	VMOVSS       X0, (SI)
	VMAXSS       X3, X0, X0
	VMOVSS       X0, (DI)
	ADDQ         $4, DI
	ADDQ         $4, SI
	ADDQ         $4, R8
	ADDQ         $4, R9
	DECQ         CX
	JNZ          ssru2_scalar

ssru2_done:
	VZEROUPPER
	RET
