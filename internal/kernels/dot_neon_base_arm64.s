//go:build arm64

#include "textflag.h"

// =============================================================================
// ARM64 ARMv8.0 基准 NEON 汇编内核（dot_neon_base_arm64.s）
// =============================================================================
//
// 指令集兼容性与零溢出说明：
//   本文件仅使用 ARMv8.0-A 必选的 Advanced SIMD (NEON) 指令，可在所有 ARM64 CPU
//   （包括无 FEAT_DotProd / FEAT_I8MM 的 Cortex-A53 / Cortex-A72）上原生运行：
//     - SMULL  Vd.8H, Vn.8B,  Vm.8B  = 0x0e20c000 | (Vm << 16) | (Vn << 5) | Vd
//       （低 8 字节有符号 int8 × int8 -> 8 个 int16）
//     - SMULL2 Vd.8H, Vn.16B, Vm.16B = 0x4e20c000 | (Vm << 16) | (Vn << 5) | Vd
//       （高 8 字节有符号 int8 × int8 -> 8 个 int16）
//     - SADALP Vd.4S, Vn.8H          = 0x4e606800 | (Vn << 5) | Vd
//       （将 8 个 int16 成对拓宽至 int32 相加并累加至 Vd.4S）
//   由于每个 SMULL 乘积最大为 127×127 = 16129（即使 -128×-128 = 16384 < 32767），
//   且紧接着通过 SADALP 立即拓宽为 int32 累加，全程绝对不会发生 int16 溢出。
//
// 寄存器分配表：
//   1) dotI8x4NEONBase（1x4 展开，16 bytes/iter）：
//      GP:   R0 = a, R1..R4 = b0..b3, R5 = kPadded, R6 = out
//      NEON: V0..V3   = 4 个 int32x4 累加器（对应 b0..b3）
//            V4       = a 当前 16B 向量
//            V5..V8   = b0..b3 当前 16B 向量
//            V16..V23 = 8 个 int16x8 乘积临时寄存器（每行高低各 1 个，避免写后写停顿）
//   2) dotI8x1NEONBase（1x1 尾列内核，16 bytes/iter）：
//      GP:   R0 = a / 返回值, R1 = b, R5 = kPadded
//      NEON: V0 = int32x4 累加器，V4 = a，V5 = b，V16..V17 = int16x8 乘积临时寄存器
// =============================================================================

#define SMULL_8H(Vn, Vm, Vd)  WORD $(0x0e20c000 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define SMULL2_8H(Vn, Vm, Vd) WORD $(0x4e20c000 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define SADALP_4S(Vn, Vd)     WORD $(0x4e606800 | ((Vn)<<5) | (Vd))

// func dotI8x4NEONBase(a, b0, b1, b2, b3 *int8, kPadded int, out *int32)
// 使用 ARMv8.0 基准 NEON（SMULL/SMULL2 + SADALP）计算 1 行 s8 激活 a 与 4 行 s8 权重
// b0..b3 的点积（16 bytes/iter）。要求 kPadded 为 16 的倍数。
TEXT ·dotI8x4NEONBase(SB), NOSPLIT, $0-56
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
	BLE done4_base

loop4_base:
	VLD1.P 16(R0), [V4.B16]
	VLD1.P 16(R1), [V5.B16]
	VLD1.P 16(R2), [V6.B16]
	VLD1.P 16(R3), [V7.B16]
	VLD1.P 16(R4), [V8.B16]

	// b0: 低 8B 与高 8B 相乘后立即拓宽累加至 V0.4S
	SMULL_8H(4, 5, 16)
	SMULL2_8H(4, 5, 17)
	SADALP_4S(16, 0)
	SADALP_4S(17, 0)

	// b1: 累加至 V1.4S
	SMULL_8H(4, 6, 18)
	SMULL2_8H(4, 6, 19)
	SADALP_4S(18, 1)
	SADALP_4S(19, 1)

	// b2: 累加至 V2.4S
	SMULL_8H(4, 7, 20)
	SMULL2_8H(4, 7, 21)
	SADALP_4S(20, 2)
	SADALP_4S(21, 2)

	// b3: 累加至 V3.4S
	SMULL_8H(4, 8, 22)
	SMULL2_8H(4, 8, 23)
	SADALP_4S(22, 3)
	SADALP_4S(23, 3)

	SUBS $16, R5, R5
	BGT  loop4_base

done4_base:
	// 两级成对水平归约：V0.S4 = [sum0, sum1, sum2, sum3]
	VADDP V1.S4, V0.S4, V0.S4
	VADDP V3.S4, V2.S4, V2.S4
	VADDP V2.S4, V0.S4, V0.S4
	VST1  [V0.S4], (R6)
	RET

// func dotI8x1NEONBase(a, b *int8, kPadded int) int32
// 使用 ARMv8.0 基准 NEON（SMULL/SMULL2 + SADALP）计算 1 行 s8 激活 a 与 1 行 s8 权重 b 的点积。
// 要求 kPadded 为 16 的倍数。
TEXT ·dotI8x1NEONBase(SB), NOSPLIT, $0-28
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD kPadded+16(FP), R5

	VEOR V0.B16, V0.B16, V0.B16

	CMP $0, R5
	BLE done1_base

loop1_base:
	VLD1.P 16(R0), [V4.B16]
	VLD1.P 16(R1), [V5.B16]

	SMULL_8H(4, 5, 16)
	SMULL2_8H(4, 5, 17)
	SADALP_4S(16, 0)
	SADALP_4S(17, 0)

	SUBS $16, R5, R5
	BGT  loop1_base

done1_base:
	VADDP V0.S4, V0.S4, V0.S4
	VADDP V0.S4, V0.S4, V0.S4
	VMOV  V0.S[0], R0
	MOVW  R0, ret+24(FP)
	RET
