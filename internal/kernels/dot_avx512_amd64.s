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
//   因此在尾声中减去 ColSum[n] 即可还原零误差的有符号 int8 点积。
//   超出 K 的补齐区 [K, KPadded) 中 a 与 b 均为 0，不产生额外偏移。
//
// 寄存器分配表：
//   1) gemvU8S8AVX512（融合 N 循环 1×8 GEMV，2× K 展开 128B/iter + PREFETCHT0，含 4/1 行尾部）：
//      GP:  DI = a 基址, SI = b[row+0..3] 当前指针, DX = b[row+4..7] 当前指针
//           R8 = colSum 指针, R10 = bias 指针（可为 0）, R12 = dst 指针
//           CX = 剩余输出行数 n, R9 = kPadded, R11 = 3*kPadded, R15 = kPadded &^ 127, AX = k 偏移量
//      ZMM: Z0..Z7  = 8 行 int32 点积累加器
//           Z8, Z9  = 2× K 展开激活向量 a[k], a[k+64]（64B/向量，8 行共享）
//      YMM: Y8..Y11 / X8..X11 = 归约临时寄存器, Y15 / X15 = invScale 广播常量
//   2) gemm4xNAVX512（融合 N 循环 4×6 GEMM，2× K 展开 128B/iter + PREFETCHT0，含 4×4 与 4×1 尾部）：
//      GP:  DI = a0 当前指针, SI = b0 当前指针, BX = b3 当前指针 (SI + 3*kPadded)
//           R8 = colSum 指针, R10 = bias 指针（可为 0）, R12 = dst0 指针
//           DX = dst 行步长 (n*4), R13 = 3*dstStride
//           CX = 剩余输出行数 n, R9 = kPadded, R11 = 3*kPadded, R15 = kPadded &^ 127, AX = k 偏移量
//      ZMM: Z0..Z23  = 24 个 int32 累加器（行优先 [4][6]）
//           Z24..Z27 = 4 行激活向量 a0..a3（64B/行），权重直接采用 VPDPBUSD 内存操作数融合
//      XMM: X28..X31 = invScales[0..3] 广播常量（全函数常驻）
//   3) gemvShortlistAVX512（融合 Shortlist 1×4 收集 GEMV，含 1×1 尾部与 ColSum/反量化/Bias 尾声）：
//      GP:  DI = a, SI/DX/CX/R8 = b0..b3, R9 = kPadded, R11 = kPadded &^ 127,
//           R12 = dst, R13 = activeIdx, R15 = numActive, AX = k 偏移量
//   4) gemm4xShortlistAVX512（融合 Shortlist 4×4 收集 GEMM，含 4×1 尾部与 ColSum/反量化/Bias 尾声）：
//      GP:  DI = a0, SI/DX/CX/R8 = b0..b3, R9 = kPadded, R11 = 3*kPadded,
//           BX = dstStride (numActive*4), R12 = dst0, R13 = activeIdx, R15 = numActive
//   5) quantizeRowAVX512 / dotF32AVX512 / axpyF32AVX512：单行量化与 F32 FMA 内核。
// =============================================================================

// REDUCE4_TO_AVX512 将 4 个 512-bit int32 累加器 (z0..z3) 水平归约至 dx0 = [sum0, sum1, sum2, sum3]。
// 要求 dy0..dy3 / dx0..dx3 位于 Y0..Y15 / X0..X15（满足 VPHADDD VEX 编码要求），
// 使用 Y24..Y27 / X24..X27 作为临时寄存器，完整保留 X28..X31。
#define REDUCE4_TO_AVX512(z0, z1, z2, z3, y0, y1, y2, y3, dy0, dy1, dy2, dy3, dx0, dx1, dx2, dx3) \
	VEXTRACTI64X4 $1, z0, Y24 \
	VPADDD        y0, Y24, dy0 \
	VEXTRACTI64X4 $1, z1, Y25 \
	VPADDD        y1, Y25, dy1 \
	VEXTRACTI64X4 $1, z2, Y26 \
	VPADDD        y2, Y26, dy2 \
	VEXTRACTI64X4 $1, z3, Y27 \
	VPADDD        y3, Y27, dy3 \
	VEXTRACTI32X4 $1, dy0, X24 \
	VPADDD        dx0, X24, dx0 \
	VEXTRACTI32X4 $1, dy1, X25 \
	VPADDD        dx1, X25, dx1 \
	VEXTRACTI32X4 $1, dy2, X26 \
	VPADDD        dx2, X26, dx2 \
	VEXTRACTI32X4 $1, dy3, X27 \
	VPADDD        dx3, X27, dx3 \
	VPHADDD       dx1, dx0, dx0 \
	VPHADDD       dx3, dx2, dx2 \
	VPHADDD       dx2, dx0, dx0

// REDUCE2_TO_AVX512 将 2 个 512-bit int32 累加器 (z0, z1) 水平归约至 dx0 低 64 位 = [sum0, sum1]。
// 要求 dy0..dy1 / dx0..dx1 位于 Y0..Y15 / X0..X15，使用 Y24..Y25 / X24..X25 作为临时寄存器。
#define REDUCE2_TO_AVX512(z0, z1, y0, y1, dy0, dy1, dx0, dx1) \
	VEXTRACTI64X4 $1, z0, Y24 \
	VPADDD        y0, Y24, dy0 \
	VEXTRACTI64X4 $1, z1, Y25 \
	VPADDD        y1, Y25, dy1 \
	VEXTRACTI32X4 $1, dy0, X24 \
	VPADDD        dx0, X24, dx0 \
	VEXTRACTI32X4 $1, dy1, X25 \
	VPADDD        dx1, X25, dx1 \
	VPHADDD       dx1, dx0, dx0 \
	VPHADDD       dx0, dx0, dx0

// REDUCE4_AVX512_REG 将 4 个 512-bit int32 累加器 (z0..z3) 水平归约为 4 个标量 int32，
// 结果留在 x0 = [sum0, sum1, sum2, sum3]。使用 Y16..Y19 / X16..X19 作为临时寄存器。
#define REDUCE4_AVX512_REG(z0, z1, z2, z3, y0, y1, y2, y3, x0, x1, x2, x3) \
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
	VPHADDD       x2, x0, x0

// func gemvU8S8AVX512(a *uint8, b *int8, colSum *int32, bias *float32, dst *float32, n, kPadded int, invScale float32)
// 融合 AVX-512 VNNI GEMV 内核：将整个 N 循环下沉至汇编，外层按 8 输出行分块（Z0..Z7），
// 内层 K 循环按 2× 展开（128 字节/iter）并配合 PREFETCHT0 隐藏 L2/L3 权重访存延迟，
// 尾声内联执行 ColSum 扣除、int32->float32 转换、invScale 乘法与可选 bias 累加。
// 要求 kPadded 为 64 的倍数且 kPadded > 0。
TEXT ·gemvU8S8AVX512(SB), NOSPLIT, $0-60
	MOVQ         a+0(FP), DI
	MOVQ         b+8(FP), SI
	MOVQ         colSum+16(FP), R8
	MOVQ         bias+24(FP), R10
	MOVQ         dst+32(FP), R12
	MOVQ         n+40(FP), CX
	MOVQ         kPadded+48(FP), R9
	VBROADCASTSS invScale+56(FP), Y15

	CMPQ CX, $0
	JLE  gemv512_done
	CMPQ R9, $0
	JLE  gemv512_done

	// R11 = 3 * kPadded；R15 = kPadded &^ 127（2× 展开 128B 循环上界）
	LEAQ (R9)(R9*2), R11
	MOVQ R9, R15
	ANDQ $-128, R15

	CMPQ CX, $8
	JL   gemv512_tail4_check

gemv512_n8_loop:
	// DX = SI + 4 * kPadded（指向第 4..7 行权重）
	LEAQ   (SI)(R9*4), DX
	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	VPXORD Z2, Z2, Z2
	VPXORD Z3, Z3, Z3
	VPXORD Z4, Z4, Z4
	VPXORD Z5, Z5, Z5
	VPXORD Z6, Z6, Z6
	VPXORD Z7, Z7, Z7
	XORQ   AX, AX

	CMPQ AX, R15
	JGE  gemv512_n8_ktail64

gemv512_n8_kloop128:
	VMOVDQU64  0(DI)(AX*1), Z8
	VMOVDQU64  64(DI)(AX*1), Z9
	VPDPBUSD   0(SI), Z8, Z0
	VPDPBUSD   0(SI)(R9*1), Z8, Z1
	VPDPBUSD   0(SI)(R9*2), Z8, Z2
	VPDPBUSD   0(SI)(R11*1), Z8, Z3
	VPDPBUSD   0(DX), Z8, Z4
	VPDPBUSD   0(DX)(R9*1), Z8, Z5
	VPDPBUSD   0(DX)(R9*2), Z8, Z6
	VPDPBUSD   0(DX)(R11*1), Z8, Z7

	VPDPBUSD 64(SI), Z9, Z0
	VPDPBUSD 64(SI)(R9*1), Z9, Z1
	VPDPBUSD 64(SI)(R9*2), Z9, Z2
	VPDPBUSD 64(SI)(R11*1), Z9, Z3
	VPDPBUSD 64(DX), Z9, Z4
	VPDPBUSD 64(DX)(R9*1), Z9, Z5
	VPDPBUSD 64(DX)(R9*2), Z9, Z6
	VPDPBUSD 64(DX)(R11*1), Z9, Z7

	ADDQ $128, SI
	ADDQ $128, DX
	ADDQ $128, AX
	CMPQ AX, R15
	JL   gemv512_n8_kloop128

gemv512_n8_ktail64:
	CMPQ      AX, R9
	JGE       gemv512_n8_kdone
	VMOVDQU64 (DI)(AX*1), Z8
	VPDPBUSD  (SI), Z8, Z0
	VPDPBUSD  (SI)(R9*1), Z8, Z1
	VPDPBUSD  (SI)(R9*2), Z8, Z2
	VPDPBUSD  (SI)(R11*1), Z8, Z3
	VPDPBUSD  (DX), Z8, Z4
	VPDPBUSD  (DX)(R9*1), Z8, Z5
	VPDPBUSD  (DX)(R9*2), Z8, Z6
	VPDPBUSD  (DX)(R11*1), Z8, Z7
	ADDQ      $64, SI
	ADDQ      $64, DX

gemv512_n8_kdone:
	// 循环后 DX = b_base + 5*kPadded，故 DX + 3*kPadded = b_base + 8*kPadded
	LEAQ (DX)(R11*1), SI

	// 水平归约 Z0..Z3 -> X0 = [sum0, sum1, sum2, sum3]
	VEXTRACTI64X4 $1, Z0, Y8
	VPADDD        Y0, Y8, Y0
	VEXTRACTI64X4 $1, Z1, Y9
	VPADDD        Y1, Y9, Y1
	VEXTRACTI64X4 $1, Z2, Y10
	VPADDD        Y2, Y10, Y2
	VEXTRACTI64X4 $1, Z3, Y11
	VPADDD        Y3, Y11, Y3

	VEXTRACTI128 $1, Y0, X8
	VPADDD       X0, X8, X0
	VEXTRACTI128 $1, Y1, X9
	VPADDD       X1, X9, X1
	VEXTRACTI128 $1, Y2, X10
	VPADDD       X2, X10, X2
	VEXTRACTI128 $1, Y3, X11
	VPADDD       X3, X11, X3

	VPHADDD X1, X0, X0
	VPHADDD X3, X2, X2
	VPHADDD X2, X0, X0

	// 水平归约 Z4..Z7 -> X4 = [sum4, sum5, sum6, sum7]
	VEXTRACTI64X4 $1, Z4, Y8
	VPADDD        Y4, Y8, Y4
	VEXTRACTI64X4 $1, Z5, Y9
	VPADDD        Y5, Y9, Y5
	VEXTRACTI64X4 $1, Z6, Y10
	VPADDD        Y6, Y10, Y6
	VEXTRACTI64X4 $1, Z7, Y11
	VPADDD        Y7, Y11, Y7

	VEXTRACTI128 $1, Y4, X8
	VPADDD       X4, X8, X4
	VEXTRACTI128 $1, Y5, X9
	VPADDD       X5, X9, X5
	VEXTRACTI128 $1, Y6, X10
	VPADDD       X6, X10, X6
	VEXTRACTI128 $1, Y7, X11
	VPADDD       X7, X11, X7

	VPHADDD X5, X4, X4
	VPHADDD X7, X6, X6
	VPHADDD X6, X4, X4

	// 合并为 8 x int32 (Y0) 并融合尾声：ColSum 扣除 -> float32 -> *invScale -> +bias
	VINSERTI128 $1, X4, Y0, Y0
	VPSUBD      (R8), Y0, Y0
	VCVTDQ2PS   Y0, Y0
	VMULPS      Y15, Y0, Y0
	TESTQ       R10, R10
	JZ          gemv512_n8_nobias
	VADDPS      (R10), Y0, Y0
	ADDQ        $32, R10

gemv512_n8_nobias:
	VMOVUPS Y0, (R12)
	ADDQ    $32, R8
	ADDQ    $32, R12
	SUBQ    $8, CX
	CMPQ    CX, $8
	JGE     gemv512_n8_loop

gemv512_tail4_check:
	CMPQ CX, $4
	JL   gemv512_tail1_check

	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	VPXORD Z2, Z2, Z2
	VPXORD Z3, Z3, Z3
	XORQ   AX, AX

gemv512_n4_kloop:
	VMOVDQU64 (DI)(AX*1), Z8
	VPDPBUSD  (SI), Z8, Z0
	VPDPBUSD  (SI)(R9*1), Z8, Z1
	VPDPBUSD  (SI)(R9*2), Z8, Z2
	VPDPBUSD  (SI)(R11*1), Z8, Z3
	ADDQ      $64, SI
	ADDQ      $64, AX
	CMPQ      AX, R9
	JL        gemv512_n4_kloop

	// 循环后 SI = b_base + kPadded，加 3*kPadded 指向 b_base + 4*kPadded
	ADDQ R11, SI

	VEXTRACTI64X4 $1, Z0, Y8
	VPADDD        Y0, Y8, Y0
	VEXTRACTI64X4 $1, Z1, Y9
	VPADDD        Y1, Y9, Y1
	VEXTRACTI64X4 $1, Z2, Y10
	VPADDD        Y2, Y10, Y2
	VEXTRACTI64X4 $1, Z3, Y11
	VPADDD        Y3, Y11, Y3

	VEXTRACTI128 $1, Y0, X8
	VPADDD       X0, X8, X0
	VEXTRACTI128 $1, Y1, X9
	VPADDD       X1, X9, X1
	VEXTRACTI128 $1, Y2, X10
	VPADDD       X2, X10, X2
	VEXTRACTI128 $1, Y3, X11
	VPADDD       X3, X11, X3

	VPHADDD   X1, X0, X0
	VPHADDD   X3, X2, X2
	VPHADDD   X2, X0, X0
	VPSUBD    (R8), X0, X0
	VCVTDQ2PS X0, X0
	VMULPS    X15, X0, X0
	TESTQ     R10, R10
	JZ        gemv512_n4_nobias
	VADDPS    (R10), X0, X0
	ADDQ      $16, R10

gemv512_n4_nobias:
	VMOVUPS X0, (R12)
	ADDQ    $16, R8
	ADDQ    $16, R12
	SUBQ    $4, CX

gemv512_tail1_check:
	CMPQ CX, $0
	JLE  gemv512_done

gemv512_n1_loop:
	VPXORD Z0, Z0, Z0
	XORQ   AX, AX

gemv512_n1_kloop:
	VMOVDQU64 (DI)(AX*1), Z8
	VPDPBUSD  (SI), Z8, Z0
	ADDQ      $64, SI
	ADDQ      $64, AX
	CMPQ      AX, R9
	JL        gemv512_n1_kloop

	// 循环后 SI 已指向下一行权重 (b_base + kPadded)
	VEXTRACTI64X4 $1, Z0, Y8
	VPADDD        Y0, Y8, Y0
	VEXTRACTI128  $1, Y0, X8
	VPADDD        X0, X8, X0
	VPHADDD       X0, X0, X0
	VPHADDD       X0, X0, X0

	VMOVD     (R8), X8
	VPSUBD    X8, X0, X0
	VCVTDQ2PS X0, X0
	VMULSS    X15, X0, X0
	TESTQ     R10, R10
	JZ        gemv512_n1_nobias
	VADDSS    (R10), X0, X0
	ADDQ      $4, R10

gemv512_n1_nobias:
	VMOVSS X0, (R12)
	ADDQ   $4, R8
	ADDQ   $4, R12
	DECQ   CX
	JNZ    gemv512_n1_loop

gemv512_done:
	VZEROUPPER
	RET

// func gemm4xNAVX512(a *uint8, b *int8, colSum *int32, bias *float32, dst *float32, invScales *float32, n, kPadded int)
// 融合 AVX-512 VNNI 4×N GEMM 内核（v6 4×6 寄存器分块 + 2× K 展开 + PREFETCHT0）：
//   - 主循环采用 4×6 分块（Z0..Z23 = 24 个累加器，Z24..Z27 = a0..a3），权重行通过 VPDPBUSD
//     直接内存操作数融合，使 N=384/1536 等 6 的倍数维度激活加载次数降低 1.5×；
//   - K 循环 2× 展开至 128B/iter 并插入 PREFETCHT0 预取 b0..b5 权重行，另含 64B 尾部；
//   - N%6 余数由 4×4 与 4×1 尾部无缝衔接，尾声内联扣除 ColSum、反量化与可选 bias。
TEXT ·gemm4xNAVX512(SB), NOSPLIT, $0-64
	MOVQ b+8(FP), SI
	MOVQ colSum+16(FP), R8
	MOVQ bias+24(FP), R10
	MOVQ dst+32(FP), R12
	MOVQ invScales+40(FP), AX
	MOVQ n+48(FP), CX
	MOVQ kPadded+56(FP), R9

	CMPQ CX, $0
	JLE  gemm4xN_done
	CMPQ R9, $0
	JLE  gemm4xN_done

	// 广播 4 行反量化系数 invScales[0..3] 至 X28..X31（全函数常驻）
	VBROADCASTSS 0(AX), X28
	VBROADCASTSS 4(AX), X29
	VBROADCASTSS 8(AX), X30
	VBROADCASTSS 12(AX), X31

	// R11 = 3 * kPadded；R15 = kPadded &^ 127；DX = dstStride (n*4 字节)；R13 = 3 * dstStride
	LEAQ (R9)(R9*2), R11
	MOVQ R9, R15
	ANDQ $-128, R15
	MOVQ CX, DX
	SHLQ $2, DX
	LEAQ (DX)(DX*2), R13

	CMPQ CX, $6
	JL   gemm4xN_tail4_check

gemm4xN_n6_loop:
	MOVQ   a+0(FP), DI
	// BX = SI + 3 * kPadded（指向第 3..5 行权重 b3..b5）
	LEAQ   (SI)(R11*1), BX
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
	VPXORD Z16, Z16, Z16
	VPXORD Z17, Z17, Z17
	VPXORD Z18, Z18, Z18
	VPXORD Z19, Z19, Z19
	VPXORD Z20, Z20, Z20
	VPXORD Z21, Z21, Z21
	VPXORD Z22, Z22, Z22
	VPXORD Z23, Z23, Z23
	XORQ   AX, AX

	CMPQ AX, R15
	JGE  gemm4xN_n6_ktail64

gemm4xN_n6_kloop128:
	// --- 第 1 个 64B 块 ---
	VMOVDQU64 0(DI), Z24
	VMOVDQU64 0(DI)(R9*1), Z25
	VMOVDQU64 0(DI)(R9*2), Z26
	VMOVDQU64 0(DI)(R11*1), Z27

	VMOVDQU64  0(SI), Z28
	VPDPBUSD   Z28, Z24, Z0
	VPDPBUSD   Z28, Z25, Z6
	VPDPBUSD   Z28, Z26, Z12
	VPDPBUSD   Z28, Z27, Z18

	VMOVDQU64  0(SI)(R9*1), Z29
	VPDPBUSD   Z29, Z24, Z1
	VPDPBUSD   Z29, Z25, Z7
	VPDPBUSD   Z29, Z26, Z13
	VPDPBUSD   Z29, Z27, Z19

	VMOVDQU64  0(SI)(R9*2), Z28
	VPDPBUSD   Z28, Z24, Z2
	VPDPBUSD   Z28, Z25, Z8
	VPDPBUSD   Z28, Z26, Z14
	VPDPBUSD   Z28, Z27, Z20

	VMOVDQU64  0(BX), Z29
	VPDPBUSD   Z29, Z24, Z3
	VPDPBUSD   Z29, Z25, Z9
	VPDPBUSD   Z29, Z26, Z15
	VPDPBUSD   Z29, Z27, Z21

	VMOVDQU64  0(BX)(R9*1), Z28
	VPDPBUSD   Z28, Z24, Z4
	VPDPBUSD   Z28, Z25, Z10
	VPDPBUSD   Z28, Z26, Z16
	VPDPBUSD   Z28, Z27, Z22

	VMOVDQU64  0(BX)(R9*2), Z29
	VPDPBUSD   Z29, Z24, Z5
	VPDPBUSD   Z29, Z25, Z11
	VPDPBUSD   Z29, Z26, Z17
	VPDPBUSD   Z29, Z27, Z23

	// --- 第 2 个 64B 块 ---
	VMOVDQU64 64(DI), Z24
	VMOVDQU64 64(DI)(R9*1), Z25
	VMOVDQU64 64(DI)(R9*2), Z26
	VMOVDQU64 64(DI)(R11*1), Z27

	VMOVDQU64 64(SI), Z28
	VPDPBUSD  Z28, Z24, Z0
	VPDPBUSD  Z28, Z25, Z6
	VPDPBUSD  Z28, Z26, Z12
	VPDPBUSD  Z28, Z27, Z18

	VMOVDQU64 64(SI)(R9*1), Z29
	VPDPBUSD  Z29, Z24, Z1
	VPDPBUSD  Z29, Z25, Z7
	VPDPBUSD  Z29, Z26, Z13
	VPDPBUSD  Z29, Z27, Z19

	VMOVDQU64 64(SI)(R9*2), Z28
	VPDPBUSD  Z28, Z24, Z2
	VPDPBUSD  Z28, Z25, Z8
	VPDPBUSD  Z28, Z26, Z14
	VPDPBUSD  Z28, Z27, Z20

	VMOVDQU64 64(BX), Z29
	VPDPBUSD  Z29, Z24, Z3
	VPDPBUSD  Z29, Z25, Z9
	VPDPBUSD  Z29, Z26, Z15
	VPDPBUSD  Z29, Z27, Z21

	VMOVDQU64 64(BX)(R9*1), Z28
	VPDPBUSD  Z28, Z24, Z4
	VPDPBUSD  Z28, Z25, Z10
	VPDPBUSD  Z28, Z26, Z16
	VPDPBUSD  Z28, Z27, Z22

	VMOVDQU64 64(BX)(R9*2), Z29
	VPDPBUSD  Z29, Z24, Z5
	VPDPBUSD  Z29, Z25, Z11
	VPDPBUSD  Z29, Z26, Z17
	VPDPBUSD  Z29, Z27, Z23

	ADDQ $128, DI
	ADDQ $128, SI
	ADDQ $128, BX
	ADDQ $128, AX
	CMPQ AX, R15
	JL   gemm4xN_n6_kloop128

gemm4xN_n6_ktail64:
	CMPQ      AX, R9
	JGE       gemm4xN_n6_kdone
	VMOVDQU64 0(DI), Z24
	VMOVDQU64 0(DI)(R9*1), Z25
	VMOVDQU64 0(DI)(R9*2), Z26
	VMOVDQU64 0(DI)(R11*1), Z27

	VPDPBUSD 0(SI), Z24, Z0
	VPDPBUSD 0(SI), Z25, Z6
	VPDPBUSD 0(SI), Z26, Z12
	VPDPBUSD 0(SI), Z27, Z18

	VPDPBUSD 0(SI)(R9*1), Z24, Z1
	VPDPBUSD 0(SI)(R9*1), Z25, Z7
	VPDPBUSD 0(SI)(R9*1), Z26, Z13
	VPDPBUSD 0(SI)(R9*1), Z27, Z19

	VPDPBUSD 0(SI)(R9*2), Z24, Z2
	VPDPBUSD 0(SI)(R9*2), Z25, Z8
	VPDPBUSD 0(SI)(R9*2), Z26, Z14
	VPDPBUSD 0(SI)(R9*2), Z27, Z20

	VPDPBUSD 0(BX), Z24, Z3
	VPDPBUSD 0(BX), Z25, Z9
	VPDPBUSD 0(BX), Z26, Z15
	VPDPBUSD 0(BX), Z27, Z21

	VPDPBUSD 0(BX)(R9*1), Z24, Z4
	VPDPBUSD 0(BX)(R9*1), Z25, Z10
	VPDPBUSD 0(BX)(R9*1), Z26, Z16
	VPDPBUSD 0(BX)(R9*1), Z27, Z22

	VPDPBUSD 0(BX)(R9*2), Z24, Z5
	VPDPBUSD 0(BX)(R9*2), Z25, Z11
	VPDPBUSD 0(BX)(R9*2), Z26, Z17
	VPDPBUSD 0(BX)(R9*2), Z27, Z23

	ADDQ $64, BX

gemm4xN_n6_kdone:
	// 循环后 BX = b_base + 4*kPadded，故 BX + 2*kPadded = b_base + 6*kPadded
	LEAQ (BX)(R9*2), SI

	// 水平归约 4×6 累加器（结果全部落入 X0..X15，保留 X28..X31）：
	//   列 0..3 -> X0 (row0), X6 (row1), X12 (row2), X2 (row3)
	//   列 4..5 -> X4 (row0), X10 (row1), X1 (row2), X3 (row3)
	REDUCE4_TO_AVX512(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, Y0, Y1, Y2, Y3, X0, X1, X2, X3)
	REDUCE2_TO_AVX512(Z4, Z5, Y4, Y5, Y4, Y5, X4, X5)
	REDUCE4_TO_AVX512(Z6, Z7, Z8, Z9, Y6, Y7, Y8, Y9, Y6, Y7, Y8, Y9, X6, X7, X8, X9)
	REDUCE2_TO_AVX512(Z10, Z11, Y10, Y11, Y10, Y11, X10, X11)
	REDUCE4_TO_AVX512(Z12, Z13, Z14, Z15, Y12, Y13, Y14, Y15, Y12, Y13, Y14, Y15, X12, X13, X14, X15)
	REDUCE2_TO_AVX512(Z16, Z17, Y16, Y17, Y1, Y2, X1, X2)
	REDUCE4_TO_AVX512(Z18, Z19, Z20, Z21, Y18, Y19, Y20, Y21, Y2, Y3, Y5, Y7, X2, X3, X5, X7)
	REDUCE2_TO_AVX512(Z22, Z23, Y22, Y23, Y3, Y5, X3, X5)

	// 融合尾声：扣除 ColSum[n..n+5] -> float32 -> 乘 invScales[0..3]
	VMOVDQU32 0(R8), X24
	VMOVQ     16(R8), X25
	VPSUBD    X24, X0, X0
	VPSUBD    X24, X6, X6
	VPSUBD    X24, X12, X12
	VPSUBD    X24, X2, X2
	VPSUBD    X25, X4, X4
	VPSUBD    X25, X10, X10
	VPSUBD    X25, X1, X1
	VPSUBD    X25, X3, X3

	VCVTDQ2PS X0, X0
	VCVTDQ2PS X6, X6
	VCVTDQ2PS X12, X12
	VCVTDQ2PS X2, X2
	VCVTDQ2PS X4, X4
	VCVTDQ2PS X10, X10
	VCVTDQ2PS X1, X1
	VCVTDQ2PS X3, X3

	MOVQ         invScales+40(FP), AX
	VBROADCASTSS 0(AX), X28
	VBROADCASTSS 4(AX), X29
	VMULPS       X28, X0, X0
	VMULPS       X29, X6, X6
	VMULPS       X30, X12, X12
	VMULPS       X31, X2, X2
	VMULPS X28, X4, X4
	VMULPS X29, X10, X10
	VMULPS X30, X1, X1
	VMULPS X31, X3, X3

	TESTQ   R10, R10
	JZ      gemm4xN_n6_nobias
	VMOVUPS 0(R10), X26
	VMOVQ   16(R10), X27
	VADDPS  X26, X0, X0
	VADDPS  X26, X6, X6
	VADDPS  X26, X12, X12
	VADDPS  X26, X2, X2
	VADDPS  X27, X4, X4
	VADDPS  X27, X10, X10
	VADDPS  X27, X1, X1
	VADDPS  X27, X3, X3
	ADDQ    $24, R10

gemm4xN_n6_nobias:
	VMOVUPS X0, 0(R12)
	VMOVQ   X4, 16(R12)
	VMOVUPS X6, 0(R12)(DX*1)
	VMOVQ   X10, 16(R12)(DX*1)
	VMOVUPS X12, 0(R12)(DX*2)
	VMOVQ   X1, 16(R12)(DX*2)
	VMOVUPS X2, 0(R12)(R13*1)
	VMOVQ   X3, 16(R12)(R13*1)
	ADDQ    $24, R8
	ADDQ    $24, R12
	SUBQ    $6, CX
	CMPQ    CX, $6
	JGE     gemm4xN_n6_loop

gemm4xN_tail4_check:
	CMPQ CX, $4
	JL   gemm4xN_tail1_check

	MOVQ   a+0(FP), DI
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
	XORQ   AX, AX

gemm4xN_n4_kloop:
	VMOVDQU64 (DI), Z24
	VMOVDQU64 (DI)(R9*1), Z25
	VMOVDQU64 (DI)(R9*2), Z26
	VMOVDQU64 (DI)(R11*1), Z27

	VPDPBUSD (SI), Z24, Z0
	VPDPBUSD (SI), Z25, Z4
	VPDPBUSD (SI), Z26, Z8
	VPDPBUSD (SI), Z27, Z12

	VPDPBUSD (SI)(R9*1), Z24, Z1
	VPDPBUSD (SI)(R9*1), Z25, Z5
	VPDPBUSD (SI)(R9*1), Z26, Z9
	VPDPBUSD (SI)(R9*1), Z27, Z13

	VPDPBUSD (SI)(R9*2), Z24, Z2
	VPDPBUSD (SI)(R9*2), Z25, Z6
	VPDPBUSD (SI)(R9*2), Z26, Z10
	VPDPBUSD (SI)(R9*2), Z27, Z14

	VPDPBUSD (SI)(R11*1), Z24, Z3
	VPDPBUSD (SI)(R11*1), Z25, Z7
	VPDPBUSD (SI)(R11*1), Z26, Z11
	VPDPBUSD (SI)(R11*1), Z27, Z15

	ADDQ $64, DI
	ADDQ $64, SI
	ADDQ $64, AX
	CMPQ AX, R9
	JL   gemm4xN_n4_kloop

	// 循环后 SI = b_base + kPadded，加 3*kPadded 指向 b_base + 4*kPadded
	ADDQ R11, SI

	REDUCE4_TO_AVX512(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, Y0, Y1, Y2, Y3, X0, X1, X2, X3)
	REDUCE4_TO_AVX512(Z4, Z5, Z6, Z7, Y4, Y5, Y6, Y7, Y4, Y5, Y6, Y7, X4, X5, X6, X7)
	REDUCE4_TO_AVX512(Z8, Z9, Z10, Z11, Y8, Y9, Y10, Y11, Y8, Y9, Y10, Y11, X8, X9, X10, X11)
	REDUCE4_TO_AVX512(Z12, Z13, Z14, Z15, Y12, Y13, Y14, Y15, Y12, Y13, Y14, Y15, X12, X13, X14, X15)

	VMOVDQU32 (R8), X24
	VPSUBD    X24, X0, X0
	VPSUBD    X24, X4, X4
	VPSUBD    X24, X8, X8
	VPSUBD    X24, X12, X12

	VCVTDQ2PS X0, X0
	VCVTDQ2PS X4, X4
	VCVTDQ2PS X8, X8
	VCVTDQ2PS X12, X12

	VMULPS X28, X0, X0
	VMULPS X29, X4, X4
	VMULPS X30, X8, X8
	VMULPS X31, X12, X12

	TESTQ   R10, R10
	JZ      gemm4xN_n4_nobias
	VMOVUPS (R10), X25
	VADDPS  X25, X0, X0
	VADDPS  X25, X4, X4
	VADDPS  X25, X8, X8
	VADDPS  X25, X12, X12
	ADDQ    $16, R10

gemm4xN_n4_nobias:
	VMOVUPS X0, (R12)
	VMOVUPS X4, (R12)(DX*1)
	VMOVUPS X8, (R12)(DX*2)
	VMOVUPS X12, (R12)(R13*1)
	ADDQ    $16, R8
	ADDQ    $16, R12
	SUBQ    $4, CX

gemm4xN_tail1_check:
	CMPQ CX, $0
	JLE  gemm4xN_done

gemm4xN_n1_loop:
	MOVQ   a+0(FP), DI
	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	VPXORD Z2, Z2, Z2
	VPXORD Z3, Z3, Z3
	XORQ   AX, AX

gemm4xN_n1_kloop:
	VMOVDQU64 (DI), Z24
	VMOVDQU64 (DI)(R9*1), Z25
	VMOVDQU64 (DI)(R9*2), Z26
	VMOVDQU64 (DI)(R11*1), Z27
	VPDPBUSD  (SI), Z24, Z0
	VPDPBUSD  (SI), Z25, Z1
	VPDPBUSD  (SI), Z26, Z2
	VPDPBUSD  (SI), Z27, Z3
	ADDQ      $64, DI
	ADDQ      $64, SI
	ADDQ      $64, AX
	CMPQ      AX, R9
	JL        gemm4xN_n1_kloop

	// 归约 4 行结果至 X0 = [row0, row1, row2, row3]
	REDUCE4_TO_AVX512(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, Y0, Y1, Y2, Y3, X0, X1, X2, X3)

	VPBROADCASTD (R8), X24
	VPSUBD       X24, X0, X0
	VCVTDQ2PS    X0, X0
	MOVQ         invScales+40(FP), AX
	VMULPS       (AX), X0, X0

	TESTQ        R10, R10
	JZ           gemm4xN_n1_nobias
	VBROADCASTSS (R10), X25
	VADDPS       X25, X0, X0
	ADDQ         $4, R10

gemm4xN_n1_nobias:
	VMOVSS  X0, (R12)
	VPEXTRD $1, X0, (R12)(DX*1)
	VPEXTRD $2, X0, (R12)(DX*2)
	VPEXTRD $3, X0, (R12)(R13*1)
	ADDQ    $4, R8
	ADDQ    $4, R12
	DECQ    CX
	JNZ     gemm4xN_n1_loop

gemm4xN_done:
	VZEROUPPER
	RET

// func gemvShortlistAVX512(a *uint8, b *int8, colSum *int32, bias *float32, dst *float32, activeIdx *int32, numActive, kPadded int, invScale float32)
// 融合 AVX-512 VNNI Shortlist GEMV 内核：将 activeIdx 索引收集、4 行分块点积（2× K 展开）、
// ColSum 扣除、invScale 反量化与可选 bias 累加全部融合至单次汇编调用，消除 Go 循环开销。
TEXT ·gemvShortlistAVX512(SB), NOSPLIT, $0-68
	MOVQ         a+0(FP), DI
	MOVQ         dst+32(FP), R12
	MOVQ         activeIdx+40(FP), R13
	MOVQ         numActive+48(FP), R15
	MOVQ         kPadded+56(FP), R9
	VBROADCASTSS invScale+64(FP), X15

	CMPQ R15, $0
	JLE  gvs512_done
	CMPQ R9, $0
	JLE  gvs512_done

	CMPQ R15, $4
	JL   gvs512_tail1_check

gvs512_n4_loop:
	MOVLQSX 0(R13), SI
	MOVLQSX 4(R13), DX
	MOVLQSX 8(R13), CX
	MOVLQSX 12(R13), R8

	// 收集 colSum[n0..n3] -> X12
	MOVQ    colSum+16(FP), R10
	VMOVD   (R10)(SI*4), X12
	VPINSRD $1, (R10)(DX*4), X12, X12
	VPINSRD $2, (R10)(CX*4), X12, X12
	VPINSRD $3, (R10)(R8*4), X12, X12

	// 若 bias != nil，收集 bias[n0..n3] -> X13
	MOVQ    bias+24(FP), R10
	TESTQ   R10, R10
	JZ      gvs512_n4_nobias_load
	VMOVD   (R10)(SI*4), X13
	VPINSRD $1, (R10)(DX*4), X13, X13
	VPINSRD $2, (R10)(CX*4), X13, X13
	VPINSRD $3, (R10)(R8*4), X13, X13

gvs512_n4_nobias_load:
	// 计算 4 行权重地址 b0..b3
	MOVQ  b+8(FP), R11
	IMULQ R9, SI
	IMULQ R9, DX
	IMULQ R9, CX
	IMULQ R9, R8
	ADDQ  R11, SI
	ADDQ  R11, DX
	ADDQ  R11, CX
	ADDQ  R11, R8

	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	VPXORD Z2, Z2, Z2
	VPXORD Z3, Z3, Z3
	XORQ   AX, AX
	MOVQ   R9, R11
	ANDQ   $-128, R11
	CMPQ   AX, R11
	JGE    gvs512_n4_ktail64

gvs512_n4_kloop128:
	VMOVDQU64 0(DI)(AX*1), Z4
	VMOVDQU64 64(DI)(AX*1), Z5
	VPDPBUSD  0(SI)(AX*1), Z4, Z0
	VPDPBUSD  0(DX)(AX*1), Z4, Z1
	VPDPBUSD  0(CX)(AX*1), Z4, Z2
	VPDPBUSD  0(R8)(AX*1), Z4, Z3
	VPDPBUSD  64(SI)(AX*1), Z5, Z0
	VPDPBUSD  64(DX)(AX*1), Z5, Z1
	VPDPBUSD  64(CX)(AX*1), Z5, Z2
	VPDPBUSD  64(R8)(AX*1), Z5, Z3
	ADDQ      $128, AX
	CMPQ      AX, R11
	JL        gvs512_n4_kloop128

gvs512_n4_ktail64:
	CMPQ      AX, R9
	JGE       gvs512_n4_kdone
	VMOVDQU64 (DI)(AX*1), Z4
	VPDPBUSD  (SI)(AX*1), Z4, Z0
	VPDPBUSD  (DX)(AX*1), Z4, Z1
	VPDPBUSD  (CX)(AX*1), Z4, Z2
	VPDPBUSD  (R8)(AX*1), Z4, Z3

gvs512_n4_kdone:
	VEXTRACTI64X4 $1, Z0, Y4
	VPADDD        Y0, Y4, Y0
	VEXTRACTI64X4 $1, Z1, Y5
	VPADDD        Y1, Y5, Y1
	VEXTRACTI64X4 $1, Z2, Y6
	VPADDD        Y2, Y6, Y2
	VEXTRACTI64X4 $1, Z3, Y7
	VPADDD        Y3, Y7, Y3

	VEXTRACTI128 $1, Y0, X4
	VPADDD       X0, X4, X0
	VEXTRACTI128 $1, Y1, X5
	VPADDD       X1, X5, X1
	VEXTRACTI128 $1, Y2, X6
	VPADDD       X2, X6, X2
	VEXTRACTI128 $1, Y3, X7
	VPADDD       X3, X7, X3

	VPHADDD   X1, X0, X0
	VPHADDD   X3, X2, X2
	VPHADDD   X2, X0, X0
	VPSUBD    X12, X0, X0
	VCVTDQ2PS X0, X0
	VMULPS    X15, X0, X0
	TESTQ     R10, R10
	JZ        gvs512_n4_nobias_add
	VADDPS    X13, X0, X0

gvs512_n4_nobias_add:
	VMOVUPS X0, (R12)
	ADDQ    $16, R12
	ADDQ    $16, R13
	SUBQ    $4, R15
	CMPQ    R15, $4
	JGE     gvs512_n4_loop

gvs512_tail1_check:
	CMPQ R15, $0
	JLE  gvs512_done

gvs512_n1_loop:
	MOVLQSX (R13), SI
	MOVQ    colSum+16(FP), R10
	VMOVD   (R10)(SI*4), X12
	MOVQ    bias+24(FP), R10
	TESTQ   R10, R10
	JZ      gvs512_n1_nobias_load
	VMOVSS  (R10)(SI*4), X13

gvs512_n1_nobias_load:
	IMULQ  R9, SI
	ADDQ   b+8(FP), SI
	VPXORD Z0, Z0, Z0
	XORQ   AX, AX

gvs512_n1_kloop:
	VMOVDQU64 (DI)(AX*1), Z4
	VPDPBUSD  (SI)(AX*1), Z4, Z0
	ADDQ      $64, AX
	CMPQ      AX, R9
	JL        gvs512_n1_kloop

	VEXTRACTI64X4 $1, Z0, Y4
	VPADDD        Y0, Y4, Y0
	VEXTRACTI128  $1, Y0, X4
	VPADDD        X0, X4, X0
	VPHADDD       X0, X0, X0
	VPHADDD       X0, X0, X0

	VPSUBD    X12, X0, X0
	VCVTDQ2PS X0, X0
	VMULSS    X15, X0, X0
	TESTQ     R10, R10
	JZ        gvs512_n1_nobias_add
	VADDSS    X13, X0, X0

gvs512_n1_nobias_add:
	VMOVSS X0, (R12)
	ADDQ   $4, R12
	ADDQ   $4, R13
	DECQ   R15
	JNZ    gvs512_n1_loop

gvs512_done:
	VZEROUPPER
	RET

// func gemm4xShortlistAVX512(a *uint8, b *int8, colSum *int32, bias *float32, dst *float32, invScales *float32, activeIdx *int32, numActive, kPadded int)
// 融合 AVX-512 VNNI Shortlist 4×4 GEMM 内核：对连续 4 行激活 a[0..3] 将整个 activeIdx
// 收集循环、4×4 分块计算（2× K 展开）与 ColSum/invScales/bias 尾声下沉至单次汇编调用。
TEXT ·gemm4xShortlistAVX512(SB), NOSPLIT, $0-72
	MOVQ dst+32(FP), R12
	MOVQ invScales+40(FP), AX
	MOVQ activeIdx+48(FP), R13
	MOVQ numActive+56(FP), R15
	MOVQ kPadded+64(FP), R9

	CMPQ R15, $0
	JLE  gms512_done
	CMPQ R9, $0
	JLE  gms512_done

	// 广播 invScales[0..3] 至 X24..X27（全函数常驻）
	VBROADCASTSS 0(AX), X24
	VBROADCASTSS 4(AX), X25
	VBROADCASTSS 8(AX), X26
	VBROADCASTSS 12(AX), X27

	// R11 = 3 * kPadded；BX = dstStride (numActive * 4 字节)
	LEAQ (R9)(R9*2), R11
	MOVQ R15, BX
	SHLQ $2, BX

	CMPQ R15, $4
	JL   gms512_tail1_check

gms512_n4_loop:
	MOVLQSX 0(R13), SI
	MOVLQSX 4(R13), DX
	MOVLQSX 8(R13), CX
	MOVLQSX 12(R13), R8

	// 收集 colSum[n0..n3] -> X0 -> X28（VEX VPINSRD 仅操作 X0..X15）
	MOVQ      colSum+16(FP), R10
	VMOVD     (R10)(SI*4), X0
	VPINSRD   $1, (R10)(DX*4), X0, X0
	VPINSRD   $2, (R10)(CX*4), X0, X0
	VPINSRD   $3, (R10)(R8*4), X0, X0
	VMOVDQA32 X0, X28

	// 若 bias != nil，收集 bias[n0..n3] -> X1 -> X29
	MOVQ      bias+24(FP), R10
	TESTQ     R10, R10
	JZ        gms512_n4_nobias_load
	VMOVD     (R10)(SI*4), X1
	VPINSRD   $1, (R10)(DX*4), X1, X1
	VPINSRD   $2, (R10)(CX*4), X1, X1
	VPINSRD   $3, (R10)(R8*4), X1, X1
	VMOVDQA32 X1, X29

gms512_n4_nobias_load:
	MOVQ  b+8(FP), AX
	IMULQ R9, SI
	IMULQ R9, DX
	IMULQ R9, CX
	IMULQ R9, R8
	ADDQ  AX, SI
	ADDQ  AX, DX
	ADDQ  AX, CX
	ADDQ  AX, R8

	MOVQ   a+0(FP), DI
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
	// R10 暂存 kLimit = kPadded &^ 127（尾声重新加载 bias）
	MOVQ R9, R10
	ANDQ $-128, R10
	CMPQ AX, R10
	JGE  gms512_n4_ktail64

gms512_n4_kloop128:
	// --- 第 1 个 64B 块 ---
	VMOVDQU64 0(DI), Z16
	VMOVDQU64 0(DI)(R9*1), Z17
	VMOVDQU64 0(DI)(R9*2), Z18
	VMOVDQU64 0(DI)(R11*1), Z19

	VPDPBUSD 0(SI), Z16, Z0
	VPDPBUSD 0(SI), Z17, Z4
	VPDPBUSD 0(SI), Z18, Z8
	VPDPBUSD 0(SI), Z19, Z12

	VPDPBUSD 0(DX), Z16, Z1
	VPDPBUSD 0(DX), Z17, Z5
	VPDPBUSD 0(DX), Z18, Z9
	VPDPBUSD 0(DX), Z19, Z13

	VPDPBUSD 0(CX), Z16, Z2
	VPDPBUSD 0(CX), Z17, Z6
	VPDPBUSD 0(CX), Z18, Z10
	VPDPBUSD 0(CX), Z19, Z14

	VPDPBUSD 0(R8), Z16, Z3
	VPDPBUSD 0(R8), Z17, Z7
	VPDPBUSD 0(R8), Z18, Z11
	VPDPBUSD 0(R8), Z19, Z15

	// --- 第 2 个 64B 块 ---
	VMOVDQU64 64(DI), Z16
	VMOVDQU64 64(DI)(R9*1), Z17
	VMOVDQU64 64(DI)(R9*2), Z18
	VMOVDQU64 64(DI)(R11*1), Z19

	VPDPBUSD 64(SI), Z16, Z0
	VPDPBUSD 64(SI), Z17, Z4
	VPDPBUSD 64(SI), Z18, Z8
	VPDPBUSD 64(SI), Z19, Z12

	VPDPBUSD 64(DX), Z16, Z1
	VPDPBUSD 64(DX), Z17, Z5
	VPDPBUSD 64(DX), Z18, Z9
	VPDPBUSD 64(DX), Z19, Z13

	VPDPBUSD 64(CX), Z16, Z2
	VPDPBUSD 64(CX), Z17, Z6
	VPDPBUSD 64(CX), Z18, Z10
	VPDPBUSD 64(CX), Z19, Z14

	VPDPBUSD 64(R8), Z16, Z3
	VPDPBUSD 64(R8), Z17, Z7
	VPDPBUSD 64(R8), Z18, Z11
	VPDPBUSD 64(R8), Z19, Z15

	ADDQ $128, DI
	ADDQ $128, SI
	ADDQ $128, DX
	ADDQ $128, CX
	ADDQ $128, R8
	ADDQ $128, AX
	CMPQ AX, R10
	JL   gms512_n4_kloop128

gms512_n4_ktail64:
	CMPQ      AX, R9
	JGE       gms512_n4_kdone
	VMOVDQU64 0(DI), Z16
	VMOVDQU64 0(DI)(R9*1), Z17
	VMOVDQU64 0(DI)(R9*2), Z18
	VMOVDQU64 0(DI)(R11*1), Z19

	VPDPBUSD 0(SI), Z16, Z0
	VPDPBUSD 0(SI), Z17, Z4
	VPDPBUSD 0(SI), Z18, Z8
	VPDPBUSD 0(SI), Z19, Z12

	VPDPBUSD 0(DX), Z16, Z1
	VPDPBUSD 0(DX), Z17, Z5
	VPDPBUSD 0(DX), Z18, Z9
	VPDPBUSD 0(DX), Z19, Z13

	VPDPBUSD 0(CX), Z16, Z2
	VPDPBUSD 0(CX), Z17, Z6
	VPDPBUSD 0(CX), Z18, Z10
	VPDPBUSD 0(CX), Z19, Z14

	VPDPBUSD 0(R8), Z16, Z3
	VPDPBUSD 0(R8), Z17, Z7
	VPDPBUSD 0(R8), Z18, Z11
	VPDPBUSD 0(R8), Z19, Z15

gms512_n4_kdone:
	REDUCE4_AVX512_REG(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, X0, X1, X2, X3)
	REDUCE4_AVX512_REG(Z4, Z5, Z6, Z7, Y4, Y5, Y6, Y7, X4, X5, X6, X7)
	REDUCE4_AVX512_REG(Z8, Z9, Z10, Z11, Y8, Y9, Y10, Y11, X8, X9, X10, X11)
	REDUCE4_AVX512_REG(Z12, Z13, Z14, Z15, Y12, Y13, Y14, Y15, X12, X13, X14, X15)

	VPSUBD X28, X0, X0
	VPSUBD X28, X4, X4
	VPSUBD X28, X8, X8
	VPSUBD X28, X12, X12

	VCVTDQ2PS X0, X0
	VCVTDQ2PS X4, X4
	VCVTDQ2PS X8, X8
	VCVTDQ2PS X12, X12

	VMULPS X24, X0, X0
	VMULPS X25, X4, X4
	VMULPS X26, X8, X8
	VMULPS X27, X12, X12

	MOVQ   bias+24(FP), R10
	TESTQ  R10, R10
	JZ     gms512_n4_nobias_add
	VADDPS X29, X0, X0
	VADDPS X29, X4, X4
	VADDPS X29, X8, X8
	VADDPS X29, X12, X12

gms512_n4_nobias_add:
	LEAQ    (BX)(BX*2), R10
	VMOVUPS X0, (R12)
	VMOVUPS X4, (R12)(BX*1)
	VMOVUPS X8, (R12)(BX*2)
	VMOVUPS X12, (R12)(R10*1)
	ADDQ    $16, R12
	ADDQ    $16, R13
	SUBQ    $4, R15
	CMPQ    R15, $4
	JGE     gms512_n4_loop

gms512_tail1_check:
	CMPQ R15, $0
	JLE  gms512_done

gms512_n1_loop:
	MOVLQSX      (R13), SI
	MOVQ         colSum+16(FP), R10
	VPBROADCASTD (R10)(SI*4), X28
	MOVQ         bias+24(FP), R10
	TESTQ        R10, R10
	JZ           gms512_n1_nobias_load
	VBROADCASTSS (R10)(SI*4), X29

gms512_n1_nobias_load:
	IMULQ  R9, SI
	ADDQ   b+8(FP), SI
	MOVQ   a+0(FP), DI
	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	VPXORD Z2, Z2, Z2
	VPXORD Z3, Z3, Z3
	XORQ   AX, AX

gms512_n1_kloop:
	VMOVDQU64 (DI), Z16
	VMOVDQU64 (DI)(R9*1), Z17
	VMOVDQU64 (DI)(R9*2), Z18
	VMOVDQU64 (DI)(R11*1), Z19
	VPDPBUSD  (SI), Z16, Z0
	VPDPBUSD  (SI), Z17, Z1
	VPDPBUSD  (SI), Z18, Z2
	VPDPBUSD  (SI), Z19, Z3
	ADDQ      $64, DI
	ADDQ      $64, SI
	ADDQ      $64, AX
	CMPQ      AX, R9
	JL        gms512_n1_kloop

	REDUCE4_AVX512_REG(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, X0, X1, X2, X3)

	VPSUBD    X28, X0, X0
	VCVTDQ2PS X0, X0
	MOVQ      invScales+40(FP), AX
	VMULPS    (AX), X0, X0
	TESTQ     R10, R10
	JZ        gms512_n1_nobias_add
	VADDPS    X29, X0, X0

gms512_n1_nobias_add:
	LEAQ    (BX)(BX*2), R10
	VMOVSS  X0, (R12)
	VPEXTRD $1, X0, (R12)(BX*1)
	VPEXTRD $2, X0, (R12)(BX*2)
	VPEXTRD $3, X0, (R12)(R10*1)
	ADDQ    $4, R12
	ADDQ    $4, R13
	DECQ    R15
	JNZ     gms512_n1_loop

gms512_done:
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
