//go:build arm64

#include "textflag.h"

// =============================================================================
// ARM64 NEON + FEAT_DotProd (SDOT) 汇编内核（dot_neon_arm64.s）
// =============================================================================
//
// ARMv8.2-A FEAT_DotProd SDOT 机器码编码说明：
//   Go 1.24 的 arm64 汇编器尚未内置 VSDOT/SDOT 助记符，故直接以 WORD 宏发射机器码：
//       SDOT Vd.4S, Vn.16B, Vm.16B = 0x4e809400 | (Rm << 16) | (Rn << 5) | Rd
//   其中每条 SDOT 指令将 Vn、Vm 中连续 4 组（每组 4 个）有符号 int8 分别相乘并累加到
//   Vd 的 4 个 int32 lane 中（16 次 MAC/条指令，无溢出、无需零点偏移校正）。
//   同理，quantizeRowNEON 中部分矢量指令（FMUL/FCVTNS/SQXTN/SQXTN2/SMAX）亦通过
//   标准 ARMv8-A A64 机器码 WORD 发射以确保跨 Go 版本稳定编译。
//
// 寄存器分配表：
//   1) dotI8_4x4NEON（4x4 寄存器分块，4x 权重复用，16 bytes/iter）：
//      GP:   R0..R3 = a0..a3, R4..R7 = b0..b3, R8 = kPadded, R9 = out
//      NEON: V0..V15  = 16 个 int32 累加器（行优先 [4][4]）
//            V16..V19 = 4 行激活 a0..a3（16B/行）
//            V20..V23 = 4 行权重 b0..b3（16B/行）
//   2) dot4NEON（1x4 尾行内核）：
//      GP:   R0 = a, R1..R4 = b0..b3, R5 = kPadded, R6 = out
//      NEON: V0..V3 = 累加器，V4 = a，V5..V8 = b0..b3
//   3) dot1NEON（1x1 尾列内核）：
//      GP:   R0 = a / 返回值, R1 = b0, R5 = kPadded
//      NEON: V0 = 累加器，V4 = a，V5 = b0
//   4) quantizeRowNEON（单行 F32 -> s8 量化，16 floats/iter）：
//      GP:   R0 = dst, R1 = src, R2 = k, R3 = 标量转换结果, R4 = 127, R5 = -127
//      NEON: V0..V3 = 4 组 4 floats（共 16 floats），V12 = scale 广播，V13 = 16 x int8(-127)
//   5) dotF32NEON / axpyF32NEON（F32 VFMLA 内核，16 floats/iter 4 路展开）：
//      GP:   R0 = a/dst, R1 = b/x, R2 = n
//      NEON: V0..V3 = 4 路累加器/目标向量，V4..V11 = 源向量，V12 = alpha 广播
// =============================================================================

// 1x4 内核 SDOT 宏：V0..V3 acc, V4 = a, V5..V8 = b0..b3
#define VSDOT_V4_V5_V0 WORD $0x4e859480 // SDOT V0.4S, V4.16B, V5.16B
#define VSDOT_V4_V6_V1 WORD $0x4e869481 // SDOT V1.4S, V4.16B, V6.16B
#define VSDOT_V4_V7_V2 WORD $0x4e879482 // SDOT V2.4S, V4.16B, V7.16B
#define VSDOT_V4_V8_V3 WORD $0x4e889483 // SDOT V3.4S, V4.16B, V8.16B

// 4x4 微内核 SDOT 宏：V0..V15 acc, V16..V19 = a0..a3, V20..V23 = b0..b3
#define VSDOT_V16_V20_V0  WORD $0x4e949600 // SDOT V0.4S, V16.16B, V20.16B
#define VSDOT_V16_V21_V1  WORD $0x4e959601 // SDOT V1.4S, V16.16B, V21.16B
#define VSDOT_V16_V22_V2  WORD $0x4e969602 // SDOT V2.4S, V16.16B, V22.16B
#define VSDOT_V16_V23_V3  WORD $0x4e979603 // SDOT V3.4S, V16.16B, V23.16B
#define VSDOT_V17_V20_V4  WORD $0x4e949624 // SDOT V4.4S, V17.16B, V20.16B
#define VSDOT_V17_V21_V5  WORD $0x4e959625 // SDOT V5.4S, V17.16B, V21.16B
#define VSDOT_V17_V22_V6  WORD $0x4e969626 // SDOT V6.4S, V17.16B, V22.16B
#define VSDOT_V17_V23_V7  WORD $0x4e979627 // SDOT V7.4S, V17.16B, V23.16B
#define VSDOT_V18_V20_V8  WORD $0x4e949648 // SDOT V8.4S, V18.16B, V20.16B
#define VSDOT_V18_V21_V9  WORD $0x4e959649 // SDOT V9.4S, V18.16B, V21.16B
#define VSDOT_V18_V22_V10 WORD $0x4e96964a // SDOT V10.4S, V18.16B, V22.16B
#define VSDOT_V18_V23_V11 WORD $0x4e97964b // SDOT V11.4S, V18.16B, V23.16B
#define VSDOT_V19_V20_V12 WORD $0x4e94966c // SDOT V12.4S, V19.16B, V20.16B
#define VSDOT_V19_V21_V13 WORD $0x4e95966d // SDOT V13.4S, V19.16B, V21.16B
#define VSDOT_V19_V22_V14 WORD $0x4e96966e // SDOT V14.4S, V19.16B, V22.16B
#define VSDOT_V19_V23_V15 WORD $0x4e97966f // SDOT V15.4S, V19.16B, V23.16B

// func dotI8_4x4NEON(a0, a1, a2, a3, b0, b1, b2, b3 *int8, kPadded int, out *int32)
// 4x4 寄存器分块微内核：使用 ARMv8.2-A SDOT 计算 16 个 s8 点积，
// 结果按行优先 [4][4] 写入 out[m*4+n]。要求 kPadded 为 16 的倍数。
TEXT ·dotI8_4x4NEON(SB), NOSPLIT, $0-80
	MOVD a0+0(FP), R0
	MOVD a1+8(FP), R1
	MOVD a2+16(FP), R2
	MOVD a3+24(FP), R3
	MOVD b0+32(FP), R4
	MOVD b1+40(FP), R5
	MOVD b2+48(FP), R6
	MOVD b3+56(FP), R7
	MOVD kPadded+64(FP), R8
	MOVD out+72(FP), R9

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

	CMP $0, R8
	BLE done4x4

loop4x4:
	VLD1.P 16(R0), [V16.B16]
	VLD1.P 16(R1), [V17.B16]
	VLD1.P 16(R2), [V18.B16]
	VLD1.P 16(R3), [V19.B16]
	VLD1.P 16(R4), [V20.B16]
	VLD1.P 16(R5), [V21.B16]
	VLD1.P 16(R6), [V22.B16]
	VLD1.P 16(R7), [V23.B16]

	VSDOT_V16_V20_V0
	VSDOT_V16_V21_V1
	VSDOT_V16_V22_V2
	VSDOT_V16_V23_V3

	VSDOT_V17_V20_V4
	VSDOT_V17_V21_V5
	VSDOT_V17_V22_V6
	VSDOT_V17_V23_V7

	VSDOT_V18_V20_V8
	VSDOT_V18_V21_V9
	VSDOT_V18_V22_V10
	VSDOT_V18_V23_V11

	VSDOT_V19_V20_V12
	VSDOT_V19_V21_V13
	VSDOT_V19_V22_V14
	VSDOT_V19_V23_V15

	SUBS $16, R8, R8
	BGT  loop4x4

done4x4:
	// 对 4 行分别执行两级成对水平归约
	VADDP V1.S4, V0.S4, V0.S4
	VADDP V3.S4, V2.S4, V2.S4
	VADDP V2.S4, V0.S4, V0.S4

	VADDP V5.S4, V4.S4, V4.S4
	VADDP V7.S4, V6.S4, V6.S4
	VADDP V6.S4, V4.S4, V4.S4

	VADDP V9.S4, V8.S4, V8.S4
	VADDP V11.S4, V10.S4, V10.S4
	VADDP V10.S4, V8.S4, V8.S4

	VADDP V13.S4, V12.S4, V12.S4
	VADDP V15.S4, V14.S4, V14.S4
	VADDP V14.S4, V12.S4, V12.S4

	VST1.P [V0.S4], 16(R9)
	VST1.P [V4.S4], 16(R9)
	VST1.P [V8.S4], 16(R9)
	VST1   [V12.S4], (R9)
	RET

// func dot4NEON(a *int8, b0, b1, b2, b3 *int8, kPadded int, out *int32)
// 计算 1 行 s8 激活 a 与 4 行 s8 权重 b0..b3 的点积（16 字节/iter）。要求 kPadded 为 16 的倍数。
TEXT ·dot4NEON(SB), NOSPLIT, $0-56
	MOVD a+0(FP), R0
	MOVD b0+8(FP), R1
	MOVD b1+16(FP), R2
	MOVD b2+24(FP), R3
	MOVD b3+32(FP), R4
	MOVD kPadded+40(FP), R5
	MOVD out+48(FP), R6

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	CMP $0, R5
	BLE done

loop:
	VLD1.P 16(R0), [V4.B16]
	VLD1.P 16(R1), [V5.B16]
	VLD1.P 16(R2), [V6.B16]
	VLD1.P 16(R3), [V7.B16]
	VLD1.P 16(R4), [V8.B16]

	VSDOT_V4_V5_V0
	VSDOT_V4_V6_V1
	VSDOT_V4_V7_V2
	VSDOT_V4_V8_V3

	SUBS $16, R5, R5
	BGT  loop

done:
	// 成对水平归约：V0 = [sum0, sum1, sum2, sum3]
	VADDP V1.S4, V0.S4, V0.S4
	VADDP V3.S4, V2.S4, V2.S4
	VADDP V2.S4, V0.S4, V0.S4
	VST1  [V0.S4], (R6)
	RET

// func dot1NEON(a *int8, b0 *int8, kPadded int) int32
// 计算 1 行 s8 激活 a 与 1 行 s8 权重 b0 的点积。要求 kPadded 为 16 的倍数。
TEXT ·dot1NEON(SB), NOSPLIT, $0-28
	MOVD a+0(FP), R0
	MOVD b0+8(FP), R1
	MOVD kPadded+16(FP), R5

	VEOR V0.B16, V0.B16, V0.B16

	CMP $0, R5
	BLE done1

loop1:
	VLD1.P 16(R0), [V4.B16]
	VLD1.P 16(R1), [V5.B16]
	VSDOT_V4_V5_V0

	SUBS $16, R5, R5
	BGT  loop1

done1:
	VADDP V0.S4, V0.S4, V0.S4
	VADDP V0.S4, V0.S4, V0.S4
	VMOV  V0.S[0], R0
	MOVW  R0, ret+24(FP)
	RET

// func quantizeRowNEON(dst *int8, src *float32, k int, scale float32)
// 单行 ARM64 NEON 量化内核（16 floats/iter）：
//   VLD1 (16 floats) -> FMUL -> FCVTNS (就近偶数舍入+饱和至 int32) ->
//   SQXTN/SQXTN2 (int32->int16) -> SQXTN/SQXTN2 (int16->int8) ->
//   SMAX (-128 钳制至 -127) -> VST1 (16 int8)。
// k%16 剩余元素由标量尾部处理。
TEXT ·quantizeRowNEON(SB), NOSPLIT, $0-28
	MOVD  dst+0(FP), R0
	MOVD  src+8(FP), R1
	MOVD  k+16(FP), R2
	FMOVS scale+24(FP), F12
	VDUP  V12.S[0], V12.S4

	// V13.B16 = 16 x int8(-127)，用于 SMAX 钳制 -128 -> -127
	MOVD $-127, R3
	VDUP R3, V13.B16

	CMP $16, R2
	BLT q_neon_scalar_check

q_neon_16:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]

	// FMUL V0..V3.4S, V0..V3.4S, V12.4S
	WORD $0x6e2cdc00
	WORD $0x6e2cdc21
	WORD $0x6e2cdc42
	WORD $0x6e2cdc63

	// FCVTNS V0..V3.4S, V0..V3.4S（就近偶数舍入并饱和至 signed int32）
	WORD $0x4e21a800
	WORD $0x4e21a821
	WORD $0x4e21a842
	WORD $0x4e21a863

	// SQXTN / SQXTN2：int32 -> int16 饱和窄化
	WORD $0x0e614800 // SQXTN  V0.4H, V0.4S
	WORD $0x4e614820 // SQXTN2 V0.8H, V1.4S
	WORD $0x0e614842 // SQXTN  V2.4H, V2.4S
	WORD $0x4e614862 // SQXTN2 V2.8H, V3.4S

	// SQXTN / SQXTN2：int16 -> int8 饱和窄化
	WORD $0x0e214800 // SQXTN  V0.8B, V0.8H
	WORD $0x4e214840 // SQXTN2 V0.16B, V2.8H

	// SMAX V0.16B, V0.16B, V13.16B：将 -128 钳制至 -127
	WORD $0x4e2d6400

	VST1.P [V0.B16], 16(R0)
	SUB    $16, R2, R2
	CMP    $16, R2
	BGE    q_neon_16

q_neon_scalar_check:
	CMP $0, R2
	BLE q_neon_done

	MOVD $127, R4
	MOVD $-127, R5

q_neon_scalar:
	FMOVS.P 4(R1), F0
	FMULS   F12, F0, F0
	// FCVTNS R3, F0（标量 float32 -> signed int64，就近偶数舍入并饱和）
	WORD    $0x9e200003
	CMP     R4, R3
	CSEL    GT, R4, R3, R3
	CMP     R5, R3
	CSEL    LT, R5, R3, R3
	MOVB.P  R3, 1(R0)
	SUBS    $1, R2, R2
	BGT     q_neon_scalar

q_neon_done:
	RET

// func dotF32NEON(a, b *float32, n int) float32
// 使用 ARM64 NEON VFMLA（4 路展开，16 floats/iter）计算 float32 向量点积。
TEXT ·dotF32NEON(SB), NOSPLIT, $0-28
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD n+16(FP), R2

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	CMP $16, R2
	BLT dotf32_neon_4

dotf32_neon_16:
	VLD1.P 64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R1), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V4.S4, V8.S4, V0.S4
	VFMLA  V5.S4, V9.S4, V1.S4
	VFMLA  V6.S4, V10.S4, V2.S4
	VFMLA  V7.S4, V11.S4, V3.S4
	SUB    $16, R2, R2
	CMP    $16, R2
	BGE    dotf32_neon_16

	// FADD V0.4S, V0.4S, V1.4S; FADD V2.4S, V2.4S, V3.4S; FADD V0.4S, V0.4S, V2.4S
	WORD $0x4e21d400
	WORD $0x4e23d442
	WORD $0x4e22d400

dotf32_neon_4:
	CMP $4, R2
	BLT dotf32_neon_reduce

dotf32_neon_4_loop:
	VLD1.P 16(R0), [V4.S4]
	VLD1.P 16(R1), [V8.S4]
	VFMLA  V4.S4, V8.S4, V0.S4
	SUB    $4, R2, R2
	CMP    $4, R2
	BGE    dotf32_neon_4_loop

dotf32_neon_reduce:
	// 水平求和 V0.S4 -> F0：连续两次 FADDP V0.4S, V0.4S, V0.4S (0x6e20d400)
	WORD $0x6e20d400
	WORD $0x6e20d400

	CMP $0, R2
	BLE dotf32_neon_done

dotf32_neon_scalar:
	FMOVS.P 4(R0), F4
	FMOVS.P 4(R1), F5
	FMADDS  F4, F0, F5, F0
	SUBS    $1, R2, R2
	BGT     dotf32_neon_scalar

dotf32_neon_done:
	FMOVS F0, ret+24(FP)
	RET

// func axpyF32NEON(dst, x *float32, n int, alpha float32)
// 使用 ARM64 NEON VFMLA（4 路展开，16 floats/iter）计算 dst[i] += alpha * x[i]。
TEXT ·axpyF32NEON(SB), NOSPLIT, $0-28
	MOVD  dst+0(FP), R0
	MOVD  x+8(FP), R1
	MOVD  n+16(FP), R2
	FMOVS alpha+24(FP), F12
	VDUP  V12.S[0], V12.S4

	CMP $16, R2
	BLT axpy_neon_4

axpy_neon_16:
	VLD1   (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFMLA  V4.S4, V12.S4, V0.S4
	VFMLA  V5.S4, V12.S4, V1.S4
	VFMLA  V6.S4, V12.S4, V2.S4
	VFMLA  V7.S4, V12.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUB    $16, R2, R2
	CMP    $16, R2
	BGE    axpy_neon_16

axpy_neon_4:
	CMP $4, R2
	BLT axpy_neon_scalar_check

axpy_neon_4_loop:
	VLD1   (R0), [V0.S4]
	VLD1.P 16(R1), [V4.S4]
	VFMLA  V4.S4, V12.S4, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUB    $4, R2, R2
	CMP    $4, R2
	BGE    axpy_neon_4_loop

axpy_neon_scalar_check:
	CMP $0, R2
	BLE axpy_neon_done

axpy_neon_scalar:
	FMOVS   (R0), F0
	FMOVS.P 4(R1), F4
	FMADDS  F4, F0, F12, F0
	FMOVS.P F0, 4(R0)
	SUBS    $1, R2, R2
	BGT     axpy_neon_scalar

axpy_neon_done:
	RET
