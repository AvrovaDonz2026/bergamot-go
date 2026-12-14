//go:build arm64

#include "textflag.h"

// =============================================================================
// ARM64 ARMv8.6-A FEAT_I8MM (SMMLA) 汇编内核（dot_i8mm_arm64.s）
// =============================================================================
//
// ARMv8.6-A FEAT_I8MM SMMLA 机器码编码说明：
//   Go 1.24 的 arm64 汇编器尚未内置 SMMLA 助记符，故直接以 WORD 宏发射机器码：
//       SMMLA Vd.4S, Vn.16B, Vm.16B = 0x4e80a400 | (Vm << 16) | (Vn << 5) | Vd
//   单条 SMMLA 指令执行 2x8 × 8x2 -> 2x2 有符号 int8 矩阵乘累加（32 次 MAC/条指令）：
//     - Vn.16B 视为 2x8 行优先矩阵：行 0 = Vn.D[0]（低 8B），行 1 = Vn.D[1]（高 8B）
//     - Vm.16B 视为 8x2 列优先矩阵：列 0 = Vm.D[0]（低 8B），列 1 = Vm.D[1]（高 8B）
//     - 输出累加至 Vd.4S：[row0·col0, row0·col1, row1·col0, row1·col1]
//   在 4x4 寄存器分块主循环中（16 bytes/iter 展开）：
//     - 每次加载 a0..a3 与 b0..b3 各 16B，利用 VZIP1/VZIP2(.D2) 打包为前后两组 8B 块；
//     - 仅需 8 条 SMMLA 即可完成 4x4 × 16 = 256 次 MAC，累加至仅 4 个寄存器 V0..V3！
//     - 归约输出时仅需 4 条 VZIP1/VZIP2(.D2) 将 V0..V3 重排为行优先 [4][4] 写入 out。
//
// 寄存器分配表（dotI8_4x4I8MM）：
//   GP:
//     R0..R3 = a0..a3（4 行激活指针，每轮步进 16B / 尾部 8B）
//     R4..R7 = b0..b3（4 行权重指针，每轮步进 16B / 尾部 8B）
//     R8     = kPadded（剩余字节数，须为 8 的倍数；打包后恒为 64 的倍数）
//     R9     = out（输出 [16]int32 指针）
//     R10    = 8B 尾部加载临时寄存器
//   NEON:
//     V0     = [a0·b0, a0·b1, a1·b0, a1·b1]（int32x4 累加器）
//     V1     = [a0·b2, a0·b3, a1·b2, a1·b3]（int32x4 累加器）
//     V2     = [a2·b0, a2·b1, a3·b0, a3·b1]（int32x4 累加器）
//     V3     = [a2·b2, a2·b3, a3·b2, a3·b3]（int32x4 累加器）
//     V16..V19 = a0..a3 当前 16B 原始加载缓冲
//     V20..V23 = b0..b3 当前 16B 原始加载缓冲
//     V24..V27 = 低 8B 打包块：[a0_lo,a1_lo], [a2_lo,a3_lo], [b0_lo,b1_lo], [b2_lo,b3_lo]
//     V28..V31 = 高 8B 打包块：[a0_hi,a1_hi], [a2_hi,a3_hi], [b0_hi,b1_hi], [b2_hi,b3_hi]
//     V4..V7   = 最终重排后的行优先输出 [row0..row3]
// =============================================================================

#define SMMLA(Vn, Vm, Vd) WORD $(0x4e80a400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))

// func dotI8_4x4I8MM(a0, a1, a2, a3, b0, b1, b2, b3 *int8, kPadded int, out *int32)
// 4x4 寄存器分块微内核：使用 ARMv8.6-A SMMLA 计算 16 个 s8 点积，
// 结果按行优先 [4][4] 写入 out[m*4+n]。要求 kPadded 为 8 的倍数（常规调用为 64 的倍数）。
TEXT ·dotI8_4x4I8MM(SB), NOSPLIT, $0-80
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

	// 清零 4 个 2x2 int32 累加器（覆盖全部 16 个输出元素）
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	CMP $16, R8
	BLT check8_i8mm

loop16_i8mm:
	// 加载 4 行激活与 4 行权重各 16 字节（共 128B）
	VLD1.P 16(R0), [V16.B16]
	VLD1.P 16(R1), [V17.B16]
	VLD1.P 16(R2), [V18.B16]
	VLD1.P 16(R3), [V19.B16]
	VLD1.P 16(R4), [V20.B16]
	VLD1.P 16(R5), [V21.B16]
	VLD1.P 16(R6), [V22.B16]
	VLD1.P 16(R7), [V23.B16]

	// 将每对向量的低 8B 与高 8B 分别拼接成 SMMLA 所需的 2x8 / 8x2 块：
	// Go arm64 语法 VZIP1 Vm.D2, Vn.D2, Vd.D2 -> Vd = [Vn.D[0], Vm.D[0]]
	// Go arm64 语法 VZIP2 Vm.D2, Vn.D2, Vd.D2 -> Vd = [Vn.D[1], Vm.D[1]]
	VZIP1 V17.D2, V16.D2, V24.D2 // [a0_lo, a1_lo]
	VZIP1 V19.D2, V18.D2, V25.D2 // [a2_lo, a3_lo]
	VZIP1 V21.D2, V20.D2, V26.D2 // [b0_lo, b1_lo]
	VZIP1 V23.D2, V22.D2, V27.D2 // [b2_lo, b3_lo]

	// 低 8B 块：4 条 SMMLA 计算 128 次 MAC
	SMMLA(24, 26, 0) // V0 += [a0,a1]_lo × [b0,b1]_lo
	SMMLA(24, 27, 1) // V1 += [a0,a1]_lo × [b2,b3]_lo
	SMMLA(25, 26, 2) // V2 += [a2,a3]_lo × [b0,b1]_lo
	SMMLA(25, 27, 3) // V3 += [a2,a3]_lo × [b2,b3]_lo

	VZIP2 V17.D2, V16.D2, V28.D2 // [a0_hi, a1_hi]
	VZIP2 V19.D2, V18.D2, V29.D2 // [a2_hi, a3_hi]
	VZIP2 V21.D2, V20.D2, V30.D2 // [b0_hi, b1_hi]
	VZIP2 V23.D2, V22.D2, V31.D2 // [b2_hi, b3_hi]

	// 高 8B 块：4 条 SMMLA 计算 128 次 MAC
	SMMLA(28, 30, 0) // V0 += [a0,a1]_hi × [b0,b1]_hi
	SMMLA(28, 31, 1) // V1 += [a0,a1]_hi × [b2,b3]_hi
	SMMLA(29, 30, 2) // V2 += [a2,a3]_hi × [b0,b1]_hi
	SMMLA(29, 31, 3) // V3 += [a2,a3]_hi × [b2,b3]_hi

	SUB $16, R8, R8
	CMP $16, R8
	BGE loop16_i8mm

check8_i8mm:
	CMP $8, R8
	BLT store_i8mm

	// 8 字节尾部处理（用于非 16 倍数但为 8 倍数的单元测试场景）
	MOVD.P 8(R0), R10
	VMOV   R10, V24.D[0]
	MOVD.P 8(R1), R10
	VMOV   R10, V24.D[1]

	MOVD.P 8(R2), R10
	VMOV   R10, V25.D[0]
	MOVD.P 8(R3), R10
	VMOV   R10, V25.D[1]

	MOVD.P 8(R4), R10
	VMOV   R10, V26.D[0]
	MOVD.P 8(R5), R10
	VMOV   R10, V26.D[1]

	MOVD.P 8(R6), R10
	VMOV   R10, V27.D[0]
	MOVD.P 8(R7), R10
	VMOV   R10, V27.D[1]

	SMMLA(24, 26, 0)
	SMMLA(24, 27, 1)
	SMMLA(25, 26, 2)
	SMMLA(25, 27, 3)

store_i8mm:
	// 将 4 个 2x2 累加器重排为行优先 4x4：
	//   V0.S4 = [a0·b0, a0·b1, a1·b0, a1·b1], V1.S4 = [a0·b2, a0·b3, a1·b2, a1·b3]
	//   V2.S4 = [a2·b0, a2·b1, a3·b0, a3·b1], V3.S4 = [a2·b2, a2·b3, a3·b2, a3·b3]
	VZIP1 V1.D2, V0.D2, V4.D2 // row0 = [a0·b0, a0·b1, a0·b2, a0·b3]
	VZIP2 V1.D2, V0.D2, V5.D2 // row1 = [a1·b0, a1·b1, a1·b2, a1·b3]
	VZIP1 V3.D2, V2.D2, V6.D2 // row2 = [a2·b0, a2·b1, a2·b2, a2·b3]
	VZIP2 V3.D2, V2.D2, V7.D2 // row3 = [a3·b0, a3·b1, a3·b2, a3·b3]

	VST1.P [V4.S4], 16(R9)
	VST1.P [V5.S4], 16(R9)
	VST1.P [V6.S4], 16(R9)
	VST1   [V7.S4], (R9)
	RET
