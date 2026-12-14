//go:build amd64

#include "textflag.h"

// =============================================================================
// AVX-512 VNNI + AVX-512F 汇编内核（dot_avx512_amd64.s）
// =============================================================================
//
// 算法原理（VPDPBUSD + ^0x80 零点偏移 + ColSum 校正）：
//   AVX-512 VNNI 指令 VPDPBUSD 计算 u8 × s8 -> s32 点积累加（单条指令 64 次 MAC）。
//   由于原始激活 a_k 为有符号 int8 ∈ [-127, 127]，量化阶段对每个字节执行异或 0x80
//   （即等价于加 128）：
//       a_u8[k] = a_s8[k] ^ 0x80 = a_s8[k] + 128 ∈ [1, 255]
//   则 VPDPBUSD 累加的结果为：
//       sum_k (a_u8[k] * b_s8[k]) = sum_k ((a_s8[k] + 128) * b_s8[k])
//                                 = sum_k (a_s8[k] * b_s8[k]) + 128 * sum_k (b_s8[k])
//                                 = true_dot + ColSum[n]
//   其中 ColSum[n] = 128 * sum_k(b_s8[n, k]) 已在 PackWeights 阶段预计算，
//   因此在 Go 侧只需减去 ColSum[n] 即可还原零误差的有符号 int8 点积。
//   超出 K 的补齐区 [K, KPadded) 中 a 与 b 均为 0，不产生额外偏移。
//
// 寄存器分配表：
//   1) dotU8S8_4x4AVX512（4x4 寄存器分块，1024 MACs/iter，4x 权重复用）：
//      GP:  DI/R11/R12/R13 = a0..a3, SI/DX/CX/R8 = b0..b3, R9 = kPadded, R10 = out, AX = k offset
//      ZMM: Z0..Z15  = 16 个 int32 累加器（行优先 [4][4]）
//           Z16..Z19 = 4 行激活向量 a0..a3（64B/行）
//           Z20..Z23 = 4 行权重向量 b0..b3（64B/行）
//   2) dot4AVX512（1x4 尾行内核）：
//      GP:  DI = a, SI/DX/CX/R8 = b0..b3, R9 = kPadded, R10 = out, AX = k offset
//      ZMM: Z0..Z3 = 4 个 int32 累加器，Z4 = 激活向量 a，Y4..Y7/X4..X7 = 归约临时寄存器
//   3) dot1AVX512（1x1 尾列内核）：
//      GP:  DI = a, SI = b0, R9 = kPadded, AX = k offset / 返回值
//      ZMM: Z0 = 累加器，Z4 = 激活向量 a
//   4) quantizeRowAVX512（单行 F32 -> u8(s8^0x80) 量化，16 floats/iter）：
//      GP:  DI = dst, SI = src, CX = k, AX = 常量构造 / 标量尾转换
//      ZMM: Z0 = 当前 16 floats，Z4 = scale 广播，Z5 = 127.0 广播，Z6 = -127.0 广播
//      XMM: X0 = 打包后的 16 bytes，X7 = 16 x 0x80 掩码
//   5) dotF32AVX512 / axpyF32AVX512（F32 FMA 内核，64 floats/iter 4 路展开）：
//      GP:  DI = a/dst, SI = b/x, CX = n
//      ZMM: Z0..Z3 = 4 路累加器/目标向量，Z4..Z7 = 源向量/alpha 广播
// =============================================================================

// REDUCE4_AVX512 将 4 个 512-bit int32 累加器 (z0..z3) 水平归约为 4 个标量 int32，
// 并按连续 16 字节写入 off(R10)。使用 Y16..Y19 / X16..X19 作为归约临时寄存器。
#define REDUCE4_AVX512(z0, z1, z2, z3, y0, y1, y2, y3, x0, x1, x2, x3, off) \
	VEXTRACTI64X4 $1, z0, Y16 \
	VPADDD        y0, Y16, y0 \
	VEXTRACTI64X4 $1, z1, Y17 \
	VPADDD        y1, Y17, y1 \
	VEXTRACTI64X4 $1, z2, Y18 \
	VPADDD        y2, Y18, y2 \
	VEXTRACTI64X4 $1, z3, Y19 \
	VPADDD        y3, Y19, y3 \
	VEXTRACTI32X4 $1, y0, X16 \
	VPADDD        x0, X16, x0 \
	VEXTRACTI32X4 $1, y1, X17 \
	VPADDD        x1, X17, x1 \
	VEXTRACTI32X4 $1, y2, X18 \
	VPADDD        x2, X18, x2 \
	VEXTRACTI32X4 $1, y3, X19 \
	VPADDD        x3, X19, x3 \
	VPHADDD       x1, x0, x0  \
	VPHADDD       x3, x2, x2  \
	VPHADDD       x2, x0, x0  \
	VMOVDQU       x0, off(R10)

// func dotU8S8_4x4AVX512(a0, a1, a2, a3 *uint8, b0, b1, b2, b3 *int8, kPadded int, out *int32)
// 4x4 寄存器分块微内核：使用 VPDPBUSD 计算 4 行 u8 激活与 4 行 s8 权重的 16 个点积，
// 结果按行优先 [4][4] 写入 out[m*4+n]。要求 kPadded 为 64 的倍数。
TEXT ·dotU8S8_4x4AVX512(SB), NOSPLIT, $0-80
	MOVQ a0+0(FP), DI
	MOVQ a1+8(FP), R11
	MOVQ a2+16(FP), R12
	MOVQ a3+24(FP), R13
	MOVQ b0+32(FP), SI
	MOVQ b1+40(FP), DX
	MOVQ b2+48(FP), CX
	MOVQ b3+56(FP), R8
	MOVQ kPadded+64(FP), R9
	MOVQ out+72(FP), R10

	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	VPXORD Z2, Z2, Z2
	VPXORD Z3, Z3, Z3
	VPXORD Z4, Z4, Z4
	VPXORD Z5, Z5, Z5
	VPXORD Z6, Z6, Z6
	VPXORD Z7, Z7, Z7
	VPXORD Z8, Z8, Z8
	VPXORD Z9, Z9, Z9
	VPXORD Z10, Z10, Z10
	VPXORD Z11, Z11, Z11
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15

	XORQ AX, AX
	CMPQ R9, $0
	JLE  done4x4

loop4x4:
	VMOVDQU64 (DI)(AX*1), Z16
	VMOVDQU64 (R11)(AX*1), Z17
	VMOVDQU64 (R12)(AX*1), Z18
	VMOVDQU64 (R13)(AX*1), Z19

	VMOVDQU64 (SI)(AX*1), Z20
	VPDPBUSD  Z20, Z16, Z0
	VPDPBUSD  Z20, Z17, Z4
	VPDPBUSD  Z20, Z18, Z8
	VPDPBUSD  Z20, Z19, Z12

	VMOVDQU64 (DX)(AX*1), Z21
	VPDPBUSD  Z21, Z16, Z1
	VPDPBUSD  Z21, Z17, Z5
	VPDPBUSD  Z21, Z18, Z9
	VPDPBUSD  Z21, Z19, Z13

	VMOVDQU64 (CX)(AX*1), Z22
	VPDPBUSD  Z22, Z16, Z2
	VPDPBUSD  Z22, Z17, Z6
	VPDPBUSD  Z22, Z18, Z10
	VPDPBUSD  Z22, Z19, Z14

	VMOVDQU64 (R8)(AX*1), Z23
	VPDPBUSD  Z23, Z16, Z3
	VPDPBUSD  Z23, Z17, Z7
	VPDPBUSD  Z23, Z18, Z11
	VPDPBUSD  Z23, Z19, Z15

	ADDQ $64, AX
	CMPQ AX, R9
	JL   loop4x4

done4x4:
	REDUCE4_AVX512(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, X0, X1, X2, X3, 0)
	REDUCE4_AVX512(Z4, Z5, Z6, Z7, Y4, Y5, Y6, Y7, X4, X5, X6, X7, 16)
	REDUCE4_AVX512(Z8, Z9, Z10, Z11, Y8, Y9, Y10, Y11, X8, X9, X10, X11, 32)
	REDUCE4_AVX512(Z12, Z13, Z14, Z15, Y12, Y13, Y14, Y15, X12, X13, X14, X15, 48)

	VZEROUPPER
	RET

// func dot4AVX512(a *int8, b0, b1, b2, b3 *int8, kPadded int, out *int32)
// 计算 1 行 u8 激活 a 与 4 行 s8 权重 b0..b3 的点积。要求 kPadded 为 64 的倍数。
TEXT ·dot4AVX512(SB), NOSPLIT, $0-56
	MOVQ a+0(FP), DI
	MOVQ b0+8(FP), SI
	MOVQ b1+16(FP), DX
	MOVQ b2+24(FP), CX
	MOVQ b3+32(FP), R8
	MOVQ kPadded+40(FP), R9
	MOVQ out+48(FP), R10

	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	VPXORD Z2, Z2, Z2
	VPXORD Z3, Z3, Z3

	XORQ AX, AX
	CMPQ R9, $0
	JLE  done

loop:
	VMOVDQU64 (DI)(AX*1), Z4
	VPDPBUSD  (SI)(AX*1), Z4, Z0
	VPDPBUSD  (DX)(AX*1), Z4, Z1
	VPDPBUSD  (CX)(AX*1), Z4, Z2
	VPDPBUSD  (R8)(AX*1), Z4, Z3
	ADDQ      $64, AX
	CMPQ      AX, R9
	JL        loop

done:
	// 512-bit (Z0..Z3) -> 256-bit (Y0..Y3)
	VEXTRACTI64X4 $1, Z0, Y4
	VPADDD        Y0, Y4, Y0
	VEXTRACTI64X4 $1, Z1, Y5
	VPADDD        Y1, Y5, Y1
	VEXTRACTI64X4 $1, Z2, Y6
	VPADDD        Y2, Y6, Y2
	VEXTRACTI64X4 $1, Z3, Y7
	VPADDD        Y3, Y7, Y3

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

// func dot1AVX512(a *int8, b0 *int8, kPadded int) int32
// 计算 1 行 u8 激活 a 与 1 行 s8 权重 b0 的点积。要求 kPadded 为 64 的倍数。
TEXT ·dot1AVX512(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), DI
	MOVQ b0+8(FP), SI
	MOVQ kPadded+16(FP), R9

	VPXORD Z0, Z0, Z0

	XORQ AX, AX
	CMPQ R9, $0
	JLE  done1

loop1:
	VMOVDQU64 (DI)(AX*1), Z4
	VPDPBUSD  (SI)(AX*1), Z4, Z0
	ADDQ      $64, AX
	CMPQ      AX, R9
	JL        loop1

done1:
	VEXTRACTI64X4 $1, Z0, Y4
	VPADDD        Y0, Y4, Y0
	VEXTRACTI128  $1, Y0, X4
	VPADDD        X0, X4, X0
	VPHADDD       X0, X0, X0
	VPHADDD       X0, X0, X0
	VMOVD         X0, AX
	MOVL          AX, ret+24(FP)

	VZEROUPPER
	RET

// func quantizeRowAVX512(dst *int8, src *float32, k int, scale float32)
// 单行 AVX-512 量化内核（16 floats/iter）：
//   VMULPS -> VMINPS/VMAXPS 钳制 [-127, 127] -> VCVTPS2DQ 就近偶数舍入 ->
//   VPMOVSDB 饱和窄化至 16 x int8 -> VPXOR 0x80 转为 VNNI u8 偏移格式。
// k%16 剩余元素由标量尾部处理，返回前执行 VZEROUPPER。
TEXT ·quantizeRowAVX512(SB), NOSPLIT, $0-28
	MOVQ         dst+0(FP), DI
	MOVQ         src+8(FP), SI
	MOVQ         k+16(FP), CX
	VBROADCASTSS scale+24(FP), Z4

	// 构造常量：Z5 = 127.0f，Z6 = -127.0f，X7 = 16 x 0x80
	MOVL         $0x42fe0000, AX
	VMOVD        AX, X5
	VBROADCASTSS X5, Z5
	MOVL         $0xc2fe0000, AX
	VMOVD        AX, X6
	VBROADCASTSS X6, Z6
	MOVL         $0x80808080, AX
	VMOVD        AX, X7
	VPBROADCASTD X7, X7

	CMPQ CX, $16
	JL   q_avx512_scalar_check

q_avx512_loop16:
	VMULPS    (SI), Z4, Z0
	VMINPS    Z5, Z0, Z0
	VMAXPS    Z6, Z0, Z0
	VCVTPS2DQ Z0, Z0
	VPMOVSDB  Z0, X0
	VPXOR     X7, X0, X0
	VMOVDQU   X0, (DI)
	ADDQ      $64, SI
	ADDQ      $16, DI
	SUBQ      $16, CX
	CMPQ      CX, $16
	JGE       q_avx512_loop16

q_avx512_scalar_check:
	CMPQ CX, $0
	JLE  q_avx512_done

q_avx512_scalar:
	VMOVSS    (SI), X0
	VMULSS    X4, X0, X0
	VMINSS    X5, X0, X0
	VMAXSS    X6, X0, X0
	VCVTSS2SI X0, AX
	XORL      $0x80, AX
	MOVB      AX, (DI)
	ADDQ      $4, SI
	INCQ      DI
	DECQ      CX
	JNZ       q_avx512_scalar

q_avx512_done:
	VZEROUPPER
	RET

// func dotF32AVX512(a, b *float32, n int) float32
// 使用 AVX-512F VFMADD231PS（4 路展开，64 floats/iter）计算 float32 向量点积。
TEXT ·dotF32AVX512(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), DI
	MOVQ b+8(FP), SI
	MOVQ n+16(FP), CX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3

	CMPQ CX, $64
	JL   dotf32_16

dotf32_64:
	VMOVUPS     0(DI), Z4
	VFMADD231PS 0(SI), Z4, Z0
	VMOVUPS     64(DI), Z5
	VFMADD231PS 64(SI), Z5, Z1
	VMOVUPS     128(DI), Z6
	VFMADD231PS 128(SI), Z6, Z2
	VMOVUPS     192(DI), Z7
	VFMADD231PS 192(SI), Z7, Z3
	ADDQ        $256, DI
	ADDQ        $256, SI
	SUBQ        $64, CX
	CMPQ        CX, $64
	JGE         dotf32_64

	VADDPS Z1, Z0, Z0
	VADDPS Z3, Z2, Z2
	VADDPS Z2, Z0, Z0

dotf32_16:
	CMPQ CX, $16
	JL   dotf32_reduce

dotf32_16_loop:
	VMOVUPS     (DI), Z4
	VFMADD231PS (SI), Z4, Z0
	ADDQ        $64, DI
	ADDQ        $64, SI
	SUBQ        $16, CX
	CMPQ        CX, $16
	JGE         dotf32_16_loop

dotf32_reduce:
	VEXTRACTF64X4 $1, Z0, Y4
	VADDPS        Y4, Y0, Y0
	VEXTRACTF128  $1, Y0, X4
	VADDPS        X4, X0, X0
	VHADDPS       X0, X0, X0
	VHADDPS       X0, X0, X0

	CMPQ CX, $0
	JLE  dotf32_done

dotf32_scalar:
	VMOVSS      (DI), X4
	VFMADD231SS (SI), X4, X0
	ADDQ        $4, DI
	ADDQ        $4, SI
	DECQ        CX
	JNZ         dotf32_scalar

dotf32_done:
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

// func axpyF32AVX512(dst, x *float32, n int, alpha float32)
// 使用 AVX-512F VFMADD231PS（4 路展开，64 floats/iter）计算 dst[i] += alpha * x[i]。
TEXT ·axpyF32AVX512(SB), NOSPLIT, $0-28
	MOVQ         dst+0(FP), DI
	MOVQ         x+8(FP), SI
	MOVQ         n+16(FP), CX
	VBROADCASTSS alpha+24(FP), Z4

	CMPQ CX, $64
	JL   axpy_16

axpy_64:
	VMOVUPS     0(DI), Z0
	VFMADD231PS 0(SI), Z4, Z0
	VMOVUPS     Z0, 0(DI)
	VMOVUPS     64(DI), Z1
	VFMADD231PS 64(SI), Z4, Z1
	VMOVUPS     Z1, 64(DI)
	VMOVUPS     128(DI), Z2
	VFMADD231PS 128(SI), Z4, Z2
	VMOVUPS     Z2, 128(DI)
	VMOVUPS     192(DI), Z3
	VFMADD231PS 192(SI), Z4, Z3
	VMOVUPS     Z3, 192(DI)
	ADDQ        $256, DI
	ADDQ        $256, SI
	SUBQ        $64, CX
	CMPQ        CX, $64
	JGE         axpy_64

axpy_16:
	CMPQ CX, $16
	JL   axpy_scalar_check

axpy_16_loop:
	VMOVUPS     (DI), Z0
	VFMADD231PS (SI), Z4, Z0
	VMOVUPS     Z0, (DI)
	ADDQ        $64, DI
	ADDQ        $64, SI
	SUBQ        $16, CX
	CMPQ        CX, $16
	JGE         axpy_16_loop

axpy_scalar_check:
	CMPQ CX, $0
	JLE  axpy_done

axpy_scalar:
	VMOVSS      (DI), X0
	VFMADD231SS (SI), X4, X0
	VMOVSS      X0, (DI)
	ADDQ        $4, DI
	ADDQ        $4, SI
	DECQ        CX
	JNZ         axpy_scalar

axpy_done:
	VZEROUPPER
	RET
