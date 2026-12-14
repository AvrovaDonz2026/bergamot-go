//go:build amd64

#include "textflag.h"

// =============================================================================
// AVX2 + FMA 汇编内核（dot_avx2_amd64.s）
// =============================================================================
//
// 算法原理（VPABSB + VPSIGNB + VPMADDUBSW 零饱和溢出证明）：
//   AVX2 缺少原生 s8 × s8 -> s32 指令，仅提供 u8 × s8 -> s16 饱和乘加指令 VPMADDUBSW。
//   为安全计算有符号点积 a_k * b_k：
//     1. 利用 |a_k| * (sign(a_k) * b_k) == a_k * b_k，通过 VPABSB 计算 |a_k|（作为 u8），
//        通过 VPSIGNB 将 a_k 的符号转移至 b_k（得到 b'_k = sign(a_k) * b_k）。
//     2. 零饱和溢出证明：
//        由于 PackWeights 与 QuantizeF32 均将输入严格钳制在 [-127, 127]（排除 -128），
//        故 |a_k| ∈ [0, 127] 且 b'_k ∈ [-127, 127]。
//        VPMADDUBSW 对相邻两字节的乘积求和：
//            p = |a_{2i}| * b'_{2i} + |a_{2i+1}| * b'_{2i+1}
//        其最大可能绝对值为：
//            |p| <= 127*127 + 127*127 = 32,258 < 32,767 (INT16_MAX)
//        因此 p ∈ [-32258, +32258] 严格落在 int16 范围内，数学上保证 VPMADDUBSW 永不饱和！
//     3. 随后通过 VPMADDWD（乘以常数 16 x int16(1)）将相邻 int16 无损拓宽相加为 int32，
//        再用 VPADDD 累加。
//
// 寄存器分配表：
//   1) gemvI8AVX2（融合 N 循环 1×4 GEMV，含 1 行尾部，融合反量化与可选 Bias）：
//      GP:  DI = a 基址, SI = b 当前行指针, R10 = bias 指针（可为 0）, R12 = dst 指针
//           CX = 剩余输出行数 n, R9 = kPadded, R11 = 3*kPadded, AX = k 偏移量
//      YMM: Y0..Y3    = 4 行 int32 点积累加器
//           Y4 / Y5   = 激活向量 a / |a|（32B/iter）
//           Y6 / Y7   = 权重加载与双路乘加临时寄存器
//           Y8        = 16 x int16(1) 常量（全函数常驻）
//      XMM: X9..X12   = 归约临时寄存器
//           X15       = invScale 广播常量（全函数常驻）
//   2) dotI8_2x4AVX2（2x4 寄存器分块，零寄存器溢出，2x 权重带宽复用）：
//      GP:  DI/R11 = a0/a1, SI/DX/CX/R8 = b0..b3, R9 = kPadded, R10 = out, AX = k offset
//      YMM: Y0..Y3   = 行 0 的 4 个 int32 累加器，Y4..Y7 = 行 1 的 4 个 int32 累加器
//           Y8/Y9    = a0 / |a0|，Y10/Y11 = a1 / |a1|
//           Y12      = 当前权重向量 b_j，Y13/Y14 = 乘加临时寄存器，Y15 = 16 x int16(1)
//   3) dot4AVX2（1x4 尾行内核）：
//      GP:  DI = a, SI/DX/CX/R8 = b0..b3, R9 = kPadded, R10 = out, AX = k offset
//      YMM: Y0..Y3 = 累加器，Y4/Y5 = a / |a|，Y6 = 临时寄存器，Y8 = 16 x int16(1)
//   4) dot1AVX2（1x1 尾列内核）：
//      GP:  DI = a, SI = b0, R9 = kPadded, AX = k offset / 返回值
//      YMM: Y0 = 累加器，Y4/Y5 = a / |a|，Y6 = 临时寄存器，Y8 = 16 x int16(1)
//   5) quantizeRowAVX2（单行 F32 -> s8 量化，16 floats/iter）：
//      GP:  DI = dst, SI = src, CX = k, AX = 常量构造 / 标量尾转换
//      YMM: Y0/Y1 = 两组 8 floats，Y4 = scale 广播，Y5 = 127.0 广播，Y6 = -127.0 广播
//   6) dotF32AVX2 / axpyF32AVX2（F32 FMA 内核，32 floats/iter 4 路展开）：
//      GP:  DI = a/dst, SI = b/x, CX = n
//      YMM: Y0..Y3 = 4 路累加器/目标向量，Y4..Y7 = 源向量/alpha 广播
// =============================================================================

// func gemvI8AVX2(a *int8, b *int8, bias *float32, dst *float32, n, kPadded int, invScale float32)
// 融合 AVX2 GEMV 内核：将整个 N 循环下沉至汇编，按 4 输出行分块（Y0..Y3）计算无饱和 int8 点积，
// 尾声内联执行 VCVTDQ2PS + VMULPS(invScale) + 可选 VADDPS(bias) 直接写回 dst，
// N%4 余数由单行尾部处理，消除 M==1 与奇数 M 尾行路径的 Go->Asm 调用开销。
// 要求 kPadded 为 32 的倍数且 kPadded > 0。
TEXT ·gemvI8AVX2(SB), NOSPLIT, $0-52
	MOVQ         a+0(FP), DI
	MOVQ         b+8(FP), SI
	MOVQ         bias+16(FP), R10
	MOVQ         dst+24(FP), R12
	MOVQ         n+32(FP), CX
	MOVQ         kPadded+40(FP), R9
	VBROADCASTSS invScale+48(FP), X15

	CMPQ CX, $0
	JLE  gemv2_done
	CMPQ R9, $0
	JLE  gemv2_done

	// Y8 = 16 x int16(1)（全函数常驻）；R11 = 3 * kPadded
	VPCMPEQW Y8, Y8, Y8
	VPSRLW   $15, Y8, Y8
	LEAQ     (R9)(R9*2), R11

	CMPQ CX, $4
	JL   gemv2_tail1_check

gemv2_n4_loop:
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	XORQ  AX, AX

gemv2_n4_kloop:
	VMOVDQU (DI)(AX*1), Y4
	VPABSB  Y4, Y5

	// 行 0
	VMOVDQU    (SI), Y6
	VPSIGNB    Y4, Y6, Y6
	VPMADDUBSW Y6, Y5, Y6
	VPMADDWD   Y8, Y6, Y6
	VPADDD     Y6, Y0, Y0

	// 行 1
	VMOVDQU    (SI)(R9*1), Y7
	VPSIGNB    Y4, Y7, Y7
	VPMADDUBSW Y7, Y5, Y7
	VPMADDWD   Y8, Y7, Y7
	VPADDD     Y7, Y1, Y1

	// 行 2
	VMOVDQU    (SI)(R9*2), Y6
	VPSIGNB    Y4, Y6, Y6
	VPMADDUBSW Y6, Y5, Y6
	VPMADDWD   Y8, Y6, Y6
	VPADDD     Y6, Y2, Y2

	// 行 3
	VMOVDQU    (SI)(R11*1), Y7
	VPSIGNB    Y4, Y7, Y7
	VPMADDUBSW Y7, Y5, Y7
	VPMADDWD   Y8, Y7, Y7
	VPADDD     Y7, Y3, Y3

	ADDQ $32, SI
	ADDQ $32, AX
	CMPQ AX, R9
	JL   gemv2_n4_kloop

	// 循环后 SI = b_base + kPadded，加 3*kPadded 指向 b_base + 4*kPadded
	ADDQ R11, SI

	// 水平归约 Y0..Y3 -> X0 = [sum0, sum1, sum2, sum3]
	VEXTRACTI128 $1, Y0, X9
	VPADDD       X0, X9, X0
	VEXTRACTI128 $1, Y1, X10
	VPADDD       X1, X10, X1
	VEXTRACTI128 $1, Y2, X11
	VPADDD       X2, X11, X2
	VEXTRACTI128 $1, Y3, X12
	VPADDD       X3, X12, X3

	VPHADDD   X1, X0, X0
	VPHADDD   X3, X2, X2
	VPHADDD   X2, X0, X0
	VCVTDQ2PS X0, X0
	VMULPS    X15, X0, X0
	TESTQ     R10, R10
	JZ        gemv2_n4_nobias
	VADDPS    (R10), X0, X0
	ADDQ      $16, R10

gemv2_n4_nobias:
	VMOVUPS X0, (R12)
	ADDQ    $16, R12
	SUBQ    $4, CX
	CMPQ    CX, $4
	JGE     gemv2_n4_loop

gemv2_tail1_check:
	CMPQ CX, $0
	JLE  gemv2_done

gemv2_n1_loop:
	VPXOR Y0, Y0, Y0
	XORQ  AX, AX

gemv2_n1_kloop:
	VMOVDQU    (DI)(AX*1), Y4
	VPABSB     Y4, Y5
	VMOVDQU    (SI), Y6
	VPSIGNB    Y4, Y6, Y6
	VPMADDUBSW Y6, Y5, Y6
	VPMADDWD   Y8, Y6, Y6
	VPADDD     Y6, Y0, Y0
	ADDQ       $32, SI
	ADDQ       $32, AX
	CMPQ       AX, R9
	JL         gemv2_n1_kloop

	// 循环后 SI 已指向下一行权重 (b_base + kPadded)
	VEXTRACTI128 $1, Y0, X9
	VPADDD       X0, X9, X0
	VPHADDD      X0, X0, X0
	VPHADDD      X0, X0, X0

	VCVTDQ2PS X0, X0
	VMULSS    X15, X0, X0
	TESTQ     R10, R10
	JZ        gemv2_n1_nobias
	VADDSS    (R10), X0, X0
	ADDQ      $4, R10

gemv2_n1_nobias:
	VMOVSS X0, (R12)
	ADDQ   $4, R12
	DECQ   CX
	JNZ    gemv2_n1_loop

gemv2_done:
	VZEROUPPER
	RET

// func dotI8_2x4AVX2(a0, a1 *int8, b0, b1, b2, b3 *int8, kPadded int, out *int32)
// 2x4 寄存器分块微内核：计算 2 行 s8 激活 (a0, a1) 与 4 行 s8 权重 (b0..b3) 的 8 个点积，
// 结果按行优先 [2][4] 写入 out[m*4+n]。要求 kPadded 为 32 的倍数。
TEXT ·dotI8_2x4AVX2(SB), NOSPLIT, $0-64
	MOVQ a0+0(FP), DI
	MOVQ a1+8(FP), R11
	MOVQ b0+16(FP), SI
	MOVQ b1+24(FP), DX
	MOVQ b2+32(FP), CX
	MOVQ b3+40(FP), R8
	MOVQ kPadded+48(FP), R9
	MOVQ out+56(FP), R10

	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	VPXOR Y4, Y4, Y4
	VPXOR Y5, Y5, Y5
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7

	// Y15 = 16 x int16(1)
	VPCMPEQW Y15, Y15, Y15
	VPSRLW   $15, Y15, Y15

	XORQ AX, AX
	CMPQ R9, $0
	JLE  done2x4

loop2x4:
	VMOVDQU (DI)(AX*1), Y8   // a0
	VPABSB  Y8, Y9           // |a0|
	VMOVDQU (R11)(AX*1), Y10 // a1
	VPABSB  Y10, Y11         // |a1|

	// 列 0 (b0)
	VMOVDQU    (SI)(AX*1), Y12
	VPSIGNB    Y8, Y12, Y13
	VPSIGNB    Y10, Y12, Y14
	VPMADDUBSW Y13, Y9, Y13
	VPMADDUBSW Y14, Y11, Y14
	VPMADDWD   Y15, Y13, Y13
	VPMADDWD   Y15, Y14, Y14
	VPADDD     Y13, Y0, Y0
	VPADDD     Y14, Y4, Y4

	// 列 1 (b1)
	VMOVDQU    (DX)(AX*1), Y12
	VPSIGNB    Y8, Y12, Y13
	VPSIGNB    Y10, Y12, Y14
	VPMADDUBSW Y13, Y9, Y13
	VPMADDUBSW Y14, Y11, Y14
	VPMADDWD   Y15, Y13, Y13
	VPMADDWD   Y15, Y14, Y14
	VPADDD     Y13, Y1, Y1
	VPADDD     Y14, Y5, Y5

	// 列 2 (b2)
	VMOVDQU    (CX)(AX*1), Y12
	VPSIGNB    Y8, Y12, Y13
	VPSIGNB    Y10, Y12, Y14
	VPMADDUBSW Y13, Y9, Y13
	VPMADDUBSW Y14, Y11, Y14
	VPMADDWD   Y15, Y13, Y13
	VPMADDWD   Y15, Y14, Y14
	VPADDD     Y13, Y2, Y2
	VPADDD     Y14, Y6, Y6

	// 列 3 (b3)
	VMOVDQU    (R8)(AX*1), Y12
	VPSIGNB    Y8, Y12, Y13
	VPSIGNB    Y10, Y12, Y14
	VPMADDUBSW Y13, Y9, Y13
	VPMADDUBSW Y14, Y11, Y14
	VPMADDWD   Y15, Y13, Y13
	VPMADDWD   Y15, Y14, Y14
	VPADDD     Y13, Y3, Y3
	VPADDD     Y14, Y7, Y7

	ADDQ $32, AX
	CMPQ AX, R9
	JL   loop2x4

done2x4:
	// 归约行 0 (Y0..Y3) -> X0 = [r0c0, r0c1, r0c2, r0c3]
	VEXTRACTI128 $1, Y0, X8
	VPADDD       X0, X8, X0
	VEXTRACTI128 $1, Y1, X9
	VPADDD       X1, X9, X1
	VEXTRACTI128 $1, Y2, X10
	VPADDD       X2, X10, X2
	VEXTRACTI128 $1, Y3, X11
	VPADDD       X3, X11, X3
	VPHADDD      X1, X0, X0
	VPHADDD      X3, X2, X2
	VPHADDD      X2, X0, X0
	VMOVDQU      X0, 0(R10)

	// 归约行 1 (Y4..Y7) -> X4 = [r1c0, r1c1, r1c2, r1c3]
	VEXTRACTI128 $1, Y4, X8
	VPADDD       X4, X8, X4
	VEXTRACTI128 $1, Y5, X9
	VPADDD       X5, X9, X5
	VEXTRACTI128 $1, Y6, X10
	VPADDD       X6, X10, X6
	VEXTRACTI128 $1, Y7, X11
	VPADDD       X7, X11, X7
	VPHADDD      X5, X4, X4
	VPHADDD      X7, X6, X6
	VPHADDD      X6, X4, X4
	VMOVDQU      X4, 16(R10)

	VZEROUPPER
	RET

// func dot4AVX2(a *int8, b0, b1, b2, b3 *int8, kPadded int, out *int32)
// 计算 1 行 s8 激活 a 与 4 行 s8 权重 b0..b3 的点积（32 字节/iter）。要求 kPadded 为 32 的倍数。
TEXT ·dot4AVX2(SB), NOSPLIT, $0-56
	MOVQ a+0(FP), DI
	MOVQ b0+8(FP), SI
	MOVQ b1+16(FP), DX
	MOVQ b2+24(FP), CX
	MOVQ b3+32(FP), R8
	MOVQ kPadded+40(FP), R9
	MOVQ out+48(FP), R10

	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3

	// Y8 = 16 x int16(1)
	VPCMPEQW Y8, Y8, Y8
	VPSRLW   $15, Y8, Y8

	XORQ AX, AX
	CMPQ R9, $0
	JLE  done

loop:
	VMOVDQU (DI)(AX*1), Y4
	VPABSB  Y4, Y5

	// 行 0
	VMOVDQU    (SI)(AX*1), Y6
	VPSIGNB    Y4, Y6, Y6
	VPMADDUBSW Y6, Y5, Y6
	VPMADDWD   Y8, Y6, Y6
	VPADDD     Y6, Y0, Y0

	// 行 1
	VMOVDQU    (DX)(AX*1), Y6
	VPSIGNB    Y4, Y6, Y6
	VPMADDUBSW Y6, Y5, Y6
	VPMADDWD   Y8, Y6, Y6
	VPADDD     Y6, Y1, Y1

	// 行 2
	VMOVDQU    (CX)(AX*1), Y6
	VPSIGNB    Y4, Y6, Y6
	VPMADDUBSW Y6, Y5, Y6
	VPMADDWD   Y8, Y6, Y6
	VPADDD     Y6, Y2, Y2

	// 行 3
	VMOVDQU    (R8)(AX*1), Y6
	VPSIGNB    Y4, Y6, Y6
	VPMADDUBSW Y6, Y5, Y6
	VPMADDWD   Y8, Y6, Y6
	VPADDD     Y6, Y3, Y3

	ADDQ $32, AX
	CMPQ AX, R9
	JL   loop

done:
	// 256-bit (Y0..Y3) -> 128-bit (X0..X3)
	VEXTRACTI128 $1, Y0, X4
	VPADDD       X0, X4, X0
	VEXTRACTI128 $1, Y1, X5
	VPADDD       X1, X5, X1
	VEXTRACTI128 $1, Y2, X6
	VPADDD       X2, X6, X2
	VEXTRACTI128 $1, Y3, X7
	VPADDD       X3, X7, X3

	// 4 路水平求和：X0 = [sum0, sum1, sum2, sum3]
	VPHADDD X1, X0, X0
	VPHADDD X3, X2, X2
	VPHADDD X2, X0, X0
	VMOVDQU X0, (R10)

	VZEROUPPER
	RET

// func dot1AVX2(a *int8, b0 *int8, kPadded int) int32
// 计算 1 行 s8 激活 a 与 1 行 s8 权重 b0 的点积。要求 kPadded 为 32 的倍数。
TEXT ·dot1AVX2(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), DI
	MOVQ b0+8(FP), SI
	MOVQ kPadded+16(FP), R9

	VPXOR    Y0, Y0, Y0
	VPCMPEQW Y8, Y8, Y8
	VPSRLW   $15, Y8, Y8

	XORQ AX, AX
	CMPQ R9, $0
	JLE  done1

loop1:
	VMOVDQU    (DI)(AX*1), Y4
	VPABSB     Y4, Y5
	VMOVDQU    (SI)(AX*1), Y6
	VPSIGNB    Y4, Y6, Y6
	VPMADDUBSW Y6, Y5, Y6
	VPMADDWD   Y8, Y6, Y6
	VPADDD     Y6, Y0, Y0

	ADDQ $32, AX
	CMPQ AX, R9
	JL   loop1

done1:
	VEXTRACTI128 $1, Y0, X4
	VPADDD       X0, X4, X0
	VPHADDD      X0, X0, X0
	VPHADDD      X0, X0, X0
	VMOVD        X0, AX
	MOVL         AX, ret+24(FP)

	VZEROUPPER
	RET

// func quantizeRowAVX2(dst *int8, src *float32, k int, scale float32)
// 单行 AVX2 量化内核（双 YMM 处理 16 floats/iter）：
//   VMULPS -> VMINPS/VMAXPS 钳制 [-127, 127] -> VCVTPS2DQ ->
//   VPACKSSDW (按 128-bit lane 打包 int32->int16，lane 交错为 [0..3, 8..11 | 4..7, 12..15]) ->
//   VPERMQ $0xD8 (跨 lane 重排 Qword 为 [0..3, 4..7 | 8..11, 12..15]) ->
//   VEXTRACTI128 + VPACKSSWB (打包为线性 16 x int8)。
// k%16 剩余元素由标量尾部处理，返回前执行 VZEROUPPER。
TEXT ·quantizeRowAVX2(SB), NOSPLIT, $0-28
	MOVQ         dst+0(FP), DI
	MOVQ         src+8(FP), SI
	MOVQ         k+16(FP), CX
	VBROADCASTSS scale+24(FP), Y4

	// 构造常量：Y5 = 127.0f，Y6 = -127.0f
	MOVL         $0x42fe0000, AX
	VMOVD        AX, X5
	VBROADCASTSS X5, Y5
	MOVL         $0xc2fe0000, AX
	VMOVD        AX, X6
	VBROADCASTSS X6, Y6

	CMPQ CX, $16
	JL   q_avx2_scalar_check

q_avx2_loop16:
	VMULPS       0(SI), Y4, Y0
	VMULPS       32(SI), Y4, Y1
	VMINPS       Y5, Y0, Y0
	VMINPS       Y5, Y1, Y1
	VMAXPS       Y6, Y0, Y0
	VMAXPS       Y6, Y1, Y1
	VCVTPS2DQ    Y0, Y0
	VCVTPS2DQ    Y1, Y1
	VPACKSSDW    Y1, Y0, Y0
	VPERMQ       $0xD8, Y0, Y0
	VEXTRACTI128 $1, Y0, X1
	VPACKSSWB    X1, X0, X0
	VMOVDQU      X0, (DI)
	ADDQ         $64, SI
	ADDQ         $16, DI
	SUBQ         $16, CX
	CMPQ         CX, $16
	JGE          q_avx2_loop16

q_avx2_scalar_check:
	CMPQ CX, $0
	JLE  q_avx2_done

q_avx2_scalar:
	VMOVSS    (SI), X0
	VMULSS    X4, X0, X0
	VMINSS    X5, X0, X0
	VMAXSS    X6, X0, X0
	VCVTSS2SI X0, AX
	MOVB      AX, (DI)
	ADDQ      $4, SI
	INCQ      DI
	DECQ      CX
	JNZ       q_avx2_scalar

q_avx2_done:
	VZEROUPPER
	RET

// func dotF32AVX2(a, b *float32, n int) float32
// 使用 AVX2 + FMA VFMADD231PS（4 路展开，32 floats/iter）计算 float32 向量点积。
TEXT ·dotF32AVX2(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), DI
	MOVQ b+8(FP), SI
	MOVQ n+16(FP), CX

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3

	CMPQ CX, $32
	JL   dotf32_avx2_8

dotf32_avx2_32:
	VMOVUPS     0(DI), Y4
	VFMADD231PS 0(SI), Y4, Y0
	VMOVUPS     32(DI), Y5
	VFMADD231PS 32(SI), Y5, Y1
	VMOVUPS     64(DI), Y6
	VFMADD231PS 64(SI), Y6, Y2
	VMOVUPS     96(DI), Y7
	VFMADD231PS 96(SI), Y7, Y3
	ADDQ        $128, DI
	ADDQ        $128, SI
	SUBQ        $32, CX
	CMPQ        CX, $32
	JGE         dotf32_avx2_32

	VADDPS Y1, Y0, Y0
	VADDPS Y3, Y2, Y2
	VADDPS Y2, Y0, Y0

dotf32_avx2_8:
	CMPQ CX, $8
	JL   dotf32_avx2_reduce

dotf32_avx2_8_loop:
	VMOVUPS     (DI), Y4
	VFMADD231PS (SI), Y4, Y0
	ADDQ        $32, DI
	ADDQ        $32, SI
	SUBQ        $8, CX
	CMPQ        CX, $8
	JGE         dotf32_avx2_8_loop

dotf32_avx2_reduce:
	VEXTRACTF128 $1, Y0, X4
	VADDPS       X4, X0, X0
	VHADDPS      X0, X0, X0
	VHADDPS      X0, X0, X0

	CMPQ CX, $0
	JLE  dotf32_avx2_done

dotf32_avx2_scalar:
	VMOVSS      (DI), X4
	VFMADD231SS (SI), X4, X0
	ADDQ        $4, DI
	ADDQ        $4, SI
	DECQ        CX
	JNZ         dotf32_avx2_scalar

dotf32_avx2_done:
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

// func axpyF32AVX2(dst, x *float32, n int, alpha float32)
// 使用 AVX2 + FMA VFMADD231PS（4 路展开，32 floats/iter）计算 dst[i] += alpha * x[i]。
TEXT ·axpyF32AVX2(SB), NOSPLIT, $0-28
	MOVQ         dst+0(FP), DI
	MOVQ         x+8(FP), SI
	MOVQ         n+16(FP), CX
	VBROADCASTSS alpha+24(FP), Y4

	CMPQ CX, $32
	JL   axpy_avx2_8

axpy_avx2_32:
	VMOVUPS     0(DI), Y0
	VFMADD231PS 0(SI), Y4, Y0
	VMOVUPS     Y0, 0(DI)
	VMOVUPS     32(DI), Y1
	VFMADD231PS 32(SI), Y4, Y1
	VMOVUPS     Y1, 32(DI)
	VMOVUPS     64(DI), Y2
	VFMADD231PS 64(SI), Y4, Y2
	VMOVUPS     Y2, 64(DI)
	VMOVUPS     96(DI), Y3
	VFMADD231PS 96(SI), Y4, Y3
	VMOVUPS     Y3, 96(DI)
	ADDQ        $128, DI
	ADDQ        $128, SI
	SUBQ        $32, CX
	CMPQ        CX, $32
	JGE         axpy_avx2_32

axpy_avx2_8:
	CMPQ CX, $8
	JL   axpy_avx2_scalar_check

axpy_avx2_8_loop:
	VMOVUPS     (DI), Y0
	VFMADD231PS (SI), Y4, Y0
	VMOVUPS     Y0, (DI)
	ADDQ        $32, DI
	ADDQ        $32, SI
	SUBQ        $8, CX
	CMPQ        CX, $8
	JGE         axpy_avx2_8_loop

axpy_avx2_scalar_check:
	CMPQ CX, $0
	JLE  axpy_avx2_done

axpy_avx2_scalar:
	VMOVSS      (DI), X0
	VFMADD231SS (SI), X4, X0
	VMOVSS      X0, (DI)
	ADDQ        $4, DI
	ADDQ        $4, SI
	DECQ        CX
	JNZ         axpy_avx2_scalar

axpy_avx2_done:
	VZEROUPPER
	RET
