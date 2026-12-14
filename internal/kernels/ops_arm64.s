//go:build arm64

#include "textflag.h"

// =============================================================================
// ARM64 ARMv8.0 基准 NEON F32 逐元素与归一化汇编内核（ops_arm64.s）
// =============================================================================
//
// 指令集兼容性说明：
//   本文件仅使用 ARMv8.0-A 必选的 Advanced SIMD (NEON) F32 指令，可在所有 ARM64 CPU
//   （从 Cortex-A53 到 Neoverse / Apple Silicon / QEMU -cpu max）上原生运行。
//   部分矢量浮点指令通过标准 ARMv8-A A64 机器码 WORD 宏发射以确保跨 Go 版本稳定编译：
//     - FMAX  Vd.4S, Vn.4S, Vm.4S = 0x4e20f400 | (Vm << 16) | (Vn << 5) | Vd
//     - FADD  Vd.4S, Vn.4S, Vm.4S = 0x4e20d400 | (Vm << 16) | (Vn << 5) | Vd
//     - FSUB  Vd.4S, Vn.4S, Vm.4S = 0x4ea0d400 | (Vm << 16) | (Vn << 5) | Vd
//     - FMUL  Vd.4S, Vn.4S, Vm.4S = 0x6e20dc00 | (Vm << 16) | (Vn << 5) | Vd
//     - FADDP Vd.4S, Vn.4S, Vm.4S = 0x6e20d400 | (Vm << 16) | (Vn << 5) | Vd
//
// 寄存器分配表：
//   1) reluF32NEON（4 路展开，16 floats/iter + 4-float 尾块 + 标量尾部）：
//      GP:   R0 = x 指针, R1 = 剩余元素数 n
//      NEON: V0..V3 = 当前 4 组 4 floats（共 16 floats）
//            V15    = 全零向量（F15 = 0.0）
//   2) layerNormRowNEON（三遍融合单行内核，4 路展开 16 floats/iter，支持原位 dst==src）：
//      GP:   R0 = dst, R1 = src（跨遍保持）, R2 = scale, R3 = bias, R4 = dim（跨遍保持）
//            R5 = 当前遍 src 遍历指针, R6 = 当前遍剩余元素数
//      NEON: V0..V3   = 4 路累加器（Pass 1 均值求和 / Pass 2 中心化平方和）
//            V4..V7   = 4 组 src 向量（Pass 1/2/3）
//            V8..V11  = 4 组 scale 向量（Pass 3）
//            V12      = mean 广播向量（F12 = mean）
//            V13      = invStd 广播向量（F13 = 1/sqrt(var+eps)）
//            F14      = eps, F15 = invDim (1.0/float32(dim))
//            V16..V19 = 4 组 bias 向量 / VFMLA 融合输出向量（Pass 3）
// =============================================================================

#define FMAX_4S(Vn, Vm, Vd)  WORD $(0x4e20f400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FADD_4S(Vn, Vm, Vd)  WORD $(0x4e20d400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FSUB_4S(Vn, Vm, Vd)  WORD $(0x4ea0d400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FMUL_4S(Vn, Vm, Vd)  WORD $(0x6e20dc00 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FADDP_4S(Vn, Vm, Vd) WORD $(0x6e20d400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))

// func reluF32NEON(x *float32, n int)
// 使用 ARMv8.0 基准 NEON（4 路展开 16 floats/iter + 4-float 尾块 + 标量尾部）
// 对 x[0:n] 执行原位 ReLU：x[i] = max(0, x[i])。
TEXT ·reluF32NEON(SB), NOSPLIT, $0-16
	MOVD x+0(FP), R0
	MOVD n+8(FP), R1

	VEOR V15.B16, V15.B16, V15.B16

	CMP $16, R1
	BLT relu_neon_4

relu_neon_16:
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMAX_4S(0, 15, 0)
	FMAX_4S(1, 15, 1)
	FMAX_4S(2, 15, 2)
	FMAX_4S(3, 15, 3)
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUB    $16, R1, R1
	CMP    $16, R1
	BGE    relu_neon_16

relu_neon_4:
	CMP $4, R1
	BLT relu_neon_scalar_check

relu_neon_4_loop:
	VLD1 (R0), [V0.S4]
	FMAX_4S(0, 15, 0)
	VST1.P [V0.S4], 16(R0)
	SUB    $4, R1, R1
	CMP    $4, R1
	BGE    relu_neon_4_loop

relu_neon_scalar_check:
	CMP $0, R1
	BLE relu_neon_done

relu_neon_scalar:
	FMOVS   (R0), F0
	FMAXS   F15, F0, F0
	FMOVS.P F0, 4(R0)
	SUBS    $1, R1, R1
	BGT     relu_neon_scalar

relu_neon_done:
	RET

// func layerNormRowNEON(dst, src, scale, bias *float32, dim int, eps float32)
// 三遍融合 ARMv8.0 基准 NEON 单行层归一化内核（4 路展开 16 floats/iter）：
//   Pass 1: 计算行均值 mean = sum(src) / dim
//   Pass 2: 计算中心化方差 var = sum((src - mean)^2) / dim 与 invStd = 1 / sqrt(var + eps)
//   Pass 3: 融合仿射输出 dst[i] = (src[i] - mean) * invStd * scale[i] + bias[i]
// Pass 1/2 仅只读 src，Pass 3 先加载当前块 src 再写入 dst，天然支持原位 dst == src。
TEXT ·layerNormRowNEON(SB), NOSPLIT, $0-44
	MOVD  dst+0(FP), R0
	MOVD  src+8(FP), R1
	MOVD  scale+16(FP), R2
	MOVD  bias+24(FP), R3
	MOVD  dim+32(FP), R4
	FMOVS eps+40(FP), F14

	CMP $0, R4
	BLE ln_neon_done

	// =========================================================================
	// Pass 1: 4 路展开累加均值
	// =========================================================================
	MOVD R1, R5
	MOVD R4, R6
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	CMP $16, R6
	BLT ln_p1_4

ln_p1_16:
	VLD1.P 64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
	FADD_4S(0, 4, 0)
	FADD_4S(1, 5, 1)
	FADD_4S(2, 6, 2)
	FADD_4S(3, 7, 3)
	SUB    $16, R6, R6
	CMP    $16, R6
	BGE    ln_p1_16

	FADD_4S(0, 1, 0)
	FADD_4S(2, 3, 2)
	FADD_4S(0, 2, 0)

ln_p1_4:
	CMP $4, R6
	BLT ln_p1_reduce

ln_p1_4_loop:
	VLD1.P 16(R5), [V4.S4]
	FADD_4S(0, 4, 0)
	SUB    $4, R6, R6
	CMP    $4, R6
	BGE    ln_p1_4_loop

ln_p1_reduce:
	FADDP_4S(0, 0, 0)
	FADDP_4S(0, 0, 0)

	CMP $0, R6
	BLE ln_p1_mean

ln_p1_scalar:
	FMOVS.P 4(R5), F4
	FADDS   F4, F0, F0
	SUBS    $1, R6, R6
	BGT     ln_p1_scalar

ln_p1_mean:
	// F15 = invDim = 1.0 / float32(dim), F12 = mean = sum * invDim
	SCVTFS R4, F15
	FMOVS  $1.0, F12
	FDIVS  F15, F12, F15
	FMULS  F15, F0, F12
	VDUP   V12.S[0], V12.S4

	// =========================================================================
	// Pass 2: 4 路展开中心化平方和 -> invStd = 1 / sqrt(var + eps)
	// =========================================================================
	MOVD R1, R5
	MOVD R4, R6
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	CMP $16, R6
	BLT ln_p2_4

ln_p2_16:
	VLD1.P 64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
	FSUB_4S(4, 12, 4)
	FSUB_4S(5, 12, 5)
	FSUB_4S(6, 12, 6)
	FSUB_4S(7, 12, 7)
	VFMLA  V4.S4, V4.S4, V0.S4
	VFMLA  V5.S4, V5.S4, V1.S4
	VFMLA  V6.S4, V6.S4, V2.S4
	VFMLA  V7.S4, V7.S4, V3.S4
	SUB    $16, R6, R6
	CMP    $16, R6
	BGE    ln_p2_16

	FADD_4S(0, 1, 0)
	FADD_4S(2, 3, 2)
	FADD_4S(0, 2, 0)

ln_p2_4:
	CMP $4, R6
	BLT ln_p2_reduce

ln_p2_4_loop:
	VLD1.P 16(R5), [V4.S4]
	FSUB_4S(4, 12, 4)
	VFMLA  V4.S4, V4.S4, V0.S4
	SUB    $4, R6, R6
	CMP    $4, R6
	BGE    ln_p2_4_loop

ln_p2_reduce:
	FADDP_4S(0, 0, 0)
	FADDP_4S(0, 0, 0)

	CMP $0, R6
	BLE ln_p2_invstd

ln_p2_scalar:
	FMOVS.P 4(R5), F4
	FSUBS   F12, F4, F4
	FMADDS  F4, F0, F4, F0
	SUBS    $1, R6, R6
	BGT     ln_p2_scalar

ln_p2_invstd:
	// var = sumSq * invDim; invStd = 1.0 / sqrt(var + eps)
	FMULS  F15, F0, F0
	FADDS  F14, F0, F0
	FSQRTS F0, F0
	FMOVS  $1.0, F13
	FDIVS  F0, F13, F13
	VDUP   V13.S[0], V13.S4

	// =========================================================================
	// Pass 3: 4 路展开归一化与仿射变换 dst = (src - mean) * invStd * scale + bias
	// =========================================================================
	MOVD R1, R5
	MOVD R4, R6

	CMP $16, R6
	BLT ln_p3_4

ln_p3_16:
	VLD1.P 64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R2), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1.P 64(R3), [V16.S4, V17.S4, V18.S4, V19.S4]
	FSUB_4S(4, 12, 4)
	FSUB_4S(5, 12, 5)
	FSUB_4S(6, 12, 6)
	FSUB_4S(7, 12, 7)
	FMUL_4S(4, 13, 4)
	FMUL_4S(5, 13, 5)
	FMUL_4S(6, 13, 6)
	FMUL_4S(7, 13, 7)
	VFMLA  V4.S4, V8.S4, V16.S4
	VFMLA  V5.S4, V9.S4, V17.S4
	VFMLA  V6.S4, V10.S4, V18.S4
	VFMLA  V7.S4, V11.S4, V19.S4
	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R0)
	SUB    $16, R6, R6
	CMP    $16, R6
	BGE    ln_p3_16

ln_p3_4:
	CMP $4, R6
	BLT ln_p3_scalar_check

ln_p3_4_loop:
	VLD1.P 16(R5), [V4.S4]
	VLD1.P 16(R2), [V8.S4]
	VLD1.P 16(R3), [V16.S4]
	FSUB_4S(4, 12, 4)
	FMUL_4S(4, 13, 4)
	VFMLA  V4.S4, V8.S4, V16.S4
	VST1.P [V16.S4], 16(R0)
	SUB    $4, R6, R6
	CMP    $4, R6
	BGE    ln_p3_4_loop

ln_p3_scalar_check:
	CMP $0, R6
	BLE ln_neon_done

ln_p3_scalar:
	FMOVS.P 4(R5), F4
	FMOVS.P 4(R2), F8
	FMOVS.P 4(R3), F16
	FSUBS   F12, F4, F4
	FMULS   F13, F4, F4
	FMADDS  F4, F16, F8, F16
	FMOVS.P F16, 4(R0)
	SUBS    $1, R6, R6
	BGT     ln_p3_scalar

ln_neon_done:
	RET
