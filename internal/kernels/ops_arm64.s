//go:build arm64

#include "textflag.h"

// =============================================================================
// ARM64 ARMv8.0 基准 NEON F32 算子与融合注意力汇编内核（ops_arm64.s）
// =============================================================================
//
// 指令集兼容性说明：
//   本文件仅使用 ARMv8.0-A 必选的 Advanced SIMD (NEON) F32 指令，可在所有 ARM64 CPU
//   （从 Cortex-A53 到 Neoverse / Apple Silicon / QEMU -cpu max）上原生运行。
//   部分矢量浮点指令通过标准 ARMv8-A A64 机器码 WORD 宏发射以确保跨 Go 版本稳定编译：
//     - FMAX   Vd.4S, Vn.4S, Vm.4S = 0x4e20f400 | (Vm << 16) | (Vn << 5) | Vd
//     - FMIN   Vd.4S, Vn.4S, Vm.4S = 0x4ea0f400 | (Vm << 16) | (Vn << 5) | Vd
//     - FMAXP  Vd.4S, Vn.4S, Vm.4S = 0x6e20f400 | (Vm << 16) | (Vn << 5) | Vd
//     - FADD   Vd.4S, Vn.4S, Vm.4S = 0x4e20d400 | (Vm << 16) | (Vn << 5) | Vd
//     - FSUB   Vd.4S, Vn.4S, Vm.4S = 0x4ea0d400 | (Vm << 16) | (Vn << 5) | Vd
//     - FMUL   Vd.4S, Vn.4S, Vm.4S = 0x6e20dc00 | (Vm << 16) | (Vn << 5) | Vd
//     - FDIV   Vd.4S, Vn.4S, Vm.4S = 0x6e20fc00 | (Vm << 16) | (Vn << 5) | Vd
//     - FADDP  Vd.4S, Vn.4S, Vm.4S = 0x6e20d400 | (Vm << 16) | (Vn << 5) | Vd
//     - FNEG   Vd.4S, Vn.4S        = 0x6ea0f800 | (Vn << 5)  | Vd
//     - FCVTNS Vd.4S, Vn.4S        = 0x4e21a800 | (Vn << 5)  | Vd
//     - SCVTF  Vd.4S, Vn.4S        = 0x4e21d800 | (Vn << 5)  | Vd
//
// 提供的内核列表：
//   1) reluF32NEON       : 原位 ReLU（4 路展开 16 floats/iter）
//   2) layerNormRowNEON  : 三遍融合单行 LayerNorm（4 路展开 16 floats/iter，支持 dst==src）
//   3) qktScaleNEON      : 融合注意力 QK^T * scale（headDim=48 驻留 V0..V11 / headDim=64 驻留 V0..V15）
//   4) pvAccumNEON       : 融合注意力 P * V 累加（headDim=48 驻留 V0..V11 / headDim=64 驻留 V0..V15）
//   5) softmaxNEON       : 三遍原位 Softmax（NEON 4-wide Cody-Waite + 5 次 Chebyshev expf）
//   6) maxAndSumExpNEON  : 只读计算 max(x) 与 sum(exp(x-max))，供 LogSoftmaxInPlace 使用
//   7) subScalarNEON     : 原位 x[i] -= val（4 路展开 16 floats/iter）
//   8) ssruUpdateNEON    : 融合 SSRU 状态更新（NEON 4-wide sigmoid + 线性插值 + ReLU）
// =============================================================================

#define FMAX_4S(Vn, Vm, Vd)   WORD $(0x4e20f400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FMIN_4S(Vn, Vm, Vd)   WORD $(0x4ea0f400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FMAXP_4S(Vn, Vm, Vd)  WORD $(0x6e20f400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FADD_4S(Vn, Vm, Vd)   WORD $(0x4e20d400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FSUB_4S(Vn, Vm, Vd)   WORD $(0x4ea0d400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FMUL_4S(Vn, Vm, Vd)   WORD $(0x6e20dc00 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FDIV_4S(Vn, Vm, Vd)   WORD $(0x6e20fc00 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FADDP_4S(Vn, Vm, Vd)  WORD $(0x6e20d400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FNEG_4S(Vn, Vd)       WORD $(0x6ea0f800 | ((Vn)<<5)  | (Vd))
#define FCVTNS_4S(Vn, Vd)     WORD $(0x4e21a800 | ((Vn)<<5)  | (Vd))
#define SCVTF_4S(Vn, Vd)      WORD $(0x4e21d800 | ((Vn)<<5)  | (Vd))

// expConstTable<> 保存 NEON 4-wide FastExpF32 所需的 11 个常量（按 V20..V30 顺序排列）：
//   V20 = -87.33654    (minClamp: 保证 n >= -126，无非规格化数分支)
//   V21 =  88.0        (maxClamp)
//   V22 =  1.44269504  (log2(e))
//   V23 = -0.69314575  (-ln2Hi)
//   V24 = -1.4286068e-6(-ln2Lo)
//   V25 =  0.008369149 (c5)
//   V26 =  0.041917507 (c4)
//   V27 =  0.166665047 (c3)
//   V28 =  0.499988705 (c2)
//   V29 =  1.0         (c1 = c0 = 1.0)
//   V30 =  127 (int32) (IEEE-754 float32 指数偏置)
DATA expConstTable<>+0(SB)/4,  $0xc2aeac4f
DATA expConstTable<>+4(SB)/4,  $0x42b00000
DATA expConstTable<>+8(SB)/4,  $0x3fb8aa3b
DATA expConstTable<>+12(SB)/4, $0xbf317200
DATA expConstTable<>+16(SB)/4, $0xb5bfbe8e
DATA expConstTable<>+20(SB)/4, $0x3c091ec1
DATA expConstTable<>+24(SB)/4, $0x3d2bb1b1
DATA expConstTable<>+28(SB)/4, $0x3e2aaa3e
DATA expConstTable<>+32(SB)/4, $0x3efffe85
DATA expConstTable<>+36(SB)/4, $0x3f800000
DATA expConstTable<>+40(SB)/4, $0x0000007f
GLOBL expConstTable<>(SB), RODATA|NOPTR, $44

// LOAD_EXP_CONSTS(Rtmp) 将 11 个常量广播加载到 V20..V30。
#define LOAD_EXP_CONSTS(Rtmp) \
	MOVD    $expConstTable<>(SB), Rtmp; \
	VLD1R.P 4(Rtmp), [V20.S4]; \
	VLD1R.P 4(Rtmp), [V21.S4]; \
	VLD1R.P 4(Rtmp), [V22.S4]; \
	VLD1R.P 4(Rtmp), [V23.S4]; \
	VLD1R.P 4(Rtmp), [V24.S4]; \
	VLD1R.P 4(Rtmp), [V25.S4]; \
	VLD1R.P 4(Rtmp), [V26.S4]; \
	VLD1R.P 4(Rtmp), [V27.S4]; \
	VLD1R.P 4(Rtmp), [V28.S4]; \
	VLD1R.P 4(Rtmp), [V29.S4]; \
	VLD1R   (Rtmp),  [V30.S4]

// EXP_V4 计算 V4.S4 = exp(V4.S4)，使用 V5, V6, V7 作为临时寄存器，依赖 V20..V30 常量。
#define EXP_V4 \
	FMAX_4S(4, 20, 4); \
	FMIN_4S(4, 21, 4); \
	FMUL_4S(4, 22, 5); \
	FCVTNS_4S(5, 6); \
	SCVTF_4S(6, 5); \
	VFMLA V23.S4, V5.S4, V4.S4; \
	VFMLA V24.S4, V5.S4, V4.S4; \
	VORR  V26.B16, V26.B16, V7.B16; \
	VFMLA V25.S4, V4.S4, V7.S4; \
	VORR  V27.B16, V27.B16, V5.B16; \
	VFMLA V4.S4, V7.S4, V5.S4; \
	VORR  V28.B16, V28.B16, V7.B16; \
	VFMLA V4.S4, V5.S4, V7.S4; \
	VORR  V29.B16, V29.B16, V5.B16; \
	VFMLA V4.S4, V7.S4, V5.S4; \
	VORR  V29.B16, V29.B16, V7.B16; \
	VFMLA V4.S4, V5.S4, V7.S4; \
	VADD  V30.S4, V6.S4, V6.S4; \
	VSHL  $23, V6.S4, V6.S4; \
	FMUL_4S(7, 6, 4)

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

// func qktScaleNEON(scores, q, k *float32, seqLen, headDim, kStride int, scale float32)
// 融合注意力 QK^T * scale 内核（仅支持 headDim == 48 或 headDim == 64）：
//   在 t=0..seqLen-1 循环之前一次性将 q[:headDim] 驻留到 V0..V11 (48) 或 V0..V15 (64)，
//   循环内流式加载 K 行并用 4 路累加器 V20..V23 完成所有 seqLen 个缩放点积。
TEXT ·qktScaleNEON(SB), NOSPLIT, $0-52
	MOVD  scores+0(FP), R0
	MOVD  q+8(FP), R1
	MOVD  k+16(FP), R2
	MOVD  seqLen+24(FP), R3
	MOVD  headDim+32(FP), R4
	MOVD  kStride+40(FP), R5
	FMOVS scale+48(FP), F31

	CMP $0, R3
	BLE qkt_done

	// R5 = kStride * 4 (bytes)
	LSL $2, R5, R5

	CMP $48, R4
	BEQ qkt_48
	CMP $64, R4
	BEQ qkt_64
	RET

qkt_48:
	// 一次性驻留 q[0:48] 至 V0..V11
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1   (R1),   [V8.S4, V9.S4, V10.S4, V11.S4]

qkt_48_loop:
	MOVD   R2, R6
	ADD    R5, R2, R2

	VLD1.P 64(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	FMUL_4S(0, 16, 20)
	FMUL_4S(1, 17, 21)
	FMUL_4S(2, 18, 22)
	FMUL_4S(3, 19, 23)

	VLD1.P 64(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V4.S4, V16.S4, V20.S4
	VFMLA  V5.S4, V17.S4, V21.S4
	VFMLA  V6.S4, V18.S4, V22.S4
	VFMLA  V7.S4, V19.S4, V23.S4

	VLD1   (R6),   [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V8.S4,  V16.S4, V20.S4
	VFMLA  V9.S4,  V17.S4, V21.S4
	VFMLA  V10.S4, V18.S4, V22.S4
	VFMLA  V11.S4, V19.S4, V23.S4

	FADD_4S(20, 21, 20)
	FADD_4S(22, 23, 22)
	FADD_4S(20, 22, 20)
	FADDP_4S(20, 20, 20)
	FADDP_4S(20, 20, 20)
	FMULS   F31, F20, F20
	FMOVS.P F20, 4(R0)

	SUBS $1, R3, R3
	BGT  qkt_48_loop
	RET

qkt_64:
	// 一次性驻留 q[0:64] 至 V0..V15
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R1), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1   (R1),   [V12.S4, V13.S4, V14.S4, V15.S4]

qkt_64_loop:
	MOVD   R2, R6
	ADD    R5, R2, R2

	VLD1.P 64(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	FMUL_4S(0, 16, 20)
	FMUL_4S(1, 17, 21)
	FMUL_4S(2, 18, 22)
	FMUL_4S(3, 19, 23)

	VLD1.P 64(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V4.S4, V16.S4, V20.S4
	VFMLA  V5.S4, V17.S4, V21.S4
	VFMLA  V6.S4, V18.S4, V22.S4
	VFMLA  V7.S4, V19.S4, V23.S4

	VLD1.P 64(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V8.S4,  V16.S4, V20.S4
	VFMLA  V9.S4,  V17.S4, V21.S4
	VFMLA  V10.S4, V18.S4, V22.S4
	VFMLA  V11.S4, V19.S4, V23.S4

	VLD1   (R6),   [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V12.S4, V16.S4, V20.S4
	VFMLA  V13.S4, V17.S4, V21.S4
	VFMLA  V14.S4, V18.S4, V22.S4
	VFMLA  V15.S4, V19.S4, V23.S4

	FADD_4S(20, 21, 20)
	FADD_4S(22, 23, 22)
	FADD_4S(20, 22, 20)
	FADDP_4S(20, 20, 20)
	FADDP_4S(20, 20, 20)
	FMULS   F31, F20, F20
	FMOVS.P F20, 4(R0)

	SUBS $1, R3, R3
	BGT  qkt_64_loop

qkt_done:
	RET

// func pvAccumNEON(out, scores, v *float32, seqLen, headDim, vStride int)
// 融合注意力 P * V 累加内核（仅支持 headDim == 48 或 headDim == 64）：
//   在寄存器 V0..V11 (48) 或 V0..V15 (64) 中零初始化累加器，
//   循环 t=0..seqLen-1（跳过零权重）以 VDUP + VFMLA 累加，最后一次性写回 out[:headDim]。
TEXT ·pvAccumNEON(SB), NOSPLIT, $0-48
	MOVD out+0(FP), R0
	MOVD scores+8(FP), R1
	MOVD v+16(FP), R2
	MOVD seqLen+24(FP), R3
	MOVD headDim+32(FP), R4
	MOVD vStride+40(FP), R5

	CMP $0, R3
	BLE pv_done

	// R5 = vStride * 4 (bytes)
	LSL $2, R5, R5

	CMP $48, R4
	BEQ pv_48
	CMP $64, R4
	BEQ pv_64
	RET

pv_48:
	VEOR V0.B16,  V0.B16,  V0.B16
	VEOR V1.B16,  V1.B16,  V1.B16
	VEOR V2.B16,  V2.B16,  V2.B16
	VEOR V3.B16,  V3.B16,  V3.B16
	VEOR V4.B16,  V4.B16,  V4.B16
	VEOR V5.B16,  V5.B16,  V5.B16
	VEOR V6.B16,  V6.B16,  V6.B16
	VEOR V7.B16,  V7.B16,  V7.B16
	VEOR V8.B16,  V8.B16,  V8.B16
	VEOR V9.B16,  V9.B16,  V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16

pv_48_loop:
	FMOVS.P 4(R1), F20
	MOVD    R2, R6
	ADD     R5, R2, R2
	FCMPS   $(0.0), F20
	BEQ     pv_48_next

	VDUP   V20.S[0], V20.S4
	VLD1.P 64(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V20.S4, V16.S4, V0.S4
	VFMLA  V20.S4, V17.S4, V1.S4
	VFMLA  V20.S4, V18.S4, V2.S4
	VFMLA  V20.S4, V19.S4, V3.S4

	VLD1.P 64(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V20.S4, V16.S4, V4.S4
	VFMLA  V20.S4, V17.S4, V5.S4
	VFMLA  V20.S4, V18.S4, V6.S4
	VFMLA  V20.S4, V19.S4, V7.S4

	VLD1   (R6),   [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V20.S4, V16.S4, V8.S4
	VFMLA  V20.S4, V17.S4, V9.S4
	VFMLA  V20.S4, V18.S4, V10.S4
	VFMLA  V20.S4, V19.S4, V11.S4

pv_48_next:
	SUBS $1, R3, R3
	BGT  pv_48_loop

	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)
	VST1   [V8.S4, V9.S4, V10.S4, V11.S4], (R0)
	RET

pv_64:
	VEOR V0.B16,  V0.B16,  V0.B16
	VEOR V1.B16,  V1.B16,  V1.B16
	VEOR V2.B16,  V2.B16,  V2.B16
	VEOR V3.B16,  V3.B16,  V3.B16
	VEOR V4.B16,  V4.B16,  V4.B16
	VEOR V5.B16,  V5.B16,  V5.B16
	VEOR V6.B16,  V6.B16,  V6.B16
	VEOR V7.B16,  V7.B16,  V7.B16
	VEOR V8.B16,  V8.B16,  V8.B16
	VEOR V9.B16,  V9.B16,  V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

pv_64_loop:
	FMOVS.P 4(R1), F20
	MOVD    R2, R6
	ADD     R5, R2, R2
	FCMPS   $(0.0), F20
	BEQ     pv_64_next

	VDUP   V20.S[0], V20.S4
	VLD1.P 64(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V20.S4, V16.S4, V0.S4
	VFMLA  V20.S4, V17.S4, V1.S4
	VFMLA  V20.S4, V18.S4, V2.S4
	VFMLA  V20.S4, V19.S4, V3.S4

	VLD1.P 64(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V20.S4, V16.S4, V4.S4
	VFMLA  V20.S4, V17.S4, V5.S4
	VFMLA  V20.S4, V18.S4, V6.S4
	VFMLA  V20.S4, V19.S4, V7.S4

	VLD1.P 64(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V20.S4, V16.S4, V8.S4
	VFMLA  V20.S4, V17.S4, V9.S4
	VFMLA  V20.S4, V18.S4, V10.S4
	VFMLA  V20.S4, V19.S4, V11.S4

	VLD1   (R6),   [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA  V20.S4, V16.S4, V12.S4
	VFMLA  V20.S4, V17.S4, V13.S4
	VFMLA  V20.S4, V18.S4, V14.S4
	VFMLA  V20.S4, V19.S4, V15.S4

pv_64_next:
	SUBS $1, R3, R3
	BGT  pv_64_loop

	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	VST1   [V12.S4, V13.S4, V14.S4, V15.S4], (R0)

pv_done:
	RET

// func subScalarNEON(x *float32, n int, val float32)
// 对 x[0:n] 执行原位标量减法：x[i] -= val（4 路展开 16 floats/iter + 4-float + 标量尾）。
TEXT ·subScalarNEON(SB), NOSPLIT, $0-20
	MOVD  x+0(FP), R0
	MOVD  n+8(FP), R1
	FMOVS val+16(FP), F15
	VDUP  V15.S[0], V15.S4

	CMP $16, R1
	BLT sub_neon_4

sub_neon_16:
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	FSUB_4S(0, 15, 0)
	FSUB_4S(1, 15, 1)
	FSUB_4S(2, 15, 2)
	FSUB_4S(3, 15, 3)
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUB    $16, R1, R1
	CMP    $16, R1
	BGE    sub_neon_16

sub_neon_4:
	CMP $4, R1
	BLT sub_neon_scalar_check

sub_neon_4_loop:
	VLD1 (R0), [V0.S4]
	FSUB_4S(0, 15, 0)
	VST1.P [V0.S4], 16(R0)
	SUB    $4, R1, R1
	CMP    $4, R1
	BGE    sub_neon_4_loop

sub_neon_scalar_check:
	CMP $0, R1
	BLE sub_neon_done

sub_neon_scalar:
	FMOVS   (R0), F0
	FSUBS   F15, F0, F0
	FMOVS.P F0, 4(R0)
	SUBS    $1, R1, R1
	BGT     sub_neon_scalar

sub_neon_done:
	RET

// func softmaxNEON(x *float32, n int)
// 三遍原位 Softmax（ARMv8.0 基准 NEON）：
//   Pass 1: 4 路展开求 maxVal
//   Pass 2: NEON 4-wide FastExpF32 计算 x[i] = exp(x[i] - maxVal) 并累加 sumExp
//   Pass 3: 4 路展开乘以 invSum = 1.0 / sumExp
TEXT ·softmaxNEON(SB), NOSPLIT, $0-16
	MOVD x+0(FP), R0
	MOVD n+8(FP), R1

	CMP $0, R1
	BLE sm_done

	// =========================================================================
	// Pass 1: 4 路展开求 maxVal
	// =========================================================================
	MOVD  R0, R5
	MOVD  R1, R6
	VLD1R (R0), [V0.S4]
	VORR  V0.B16, V0.B16, V1.B16
	VORR  V0.B16, V0.B16, V2.B16
	VORR  V0.B16, V0.B16, V3.B16

	CMP $16, R6
	BLT sm_p1_4

sm_p1_16:
	VLD1.P 64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
	FMAX_4S(0, 4, 0)
	FMAX_4S(1, 5, 1)
	FMAX_4S(2, 6, 2)
	FMAX_4S(3, 7, 3)
	SUB    $16, R6, R6
	CMP    $16, R6
	BGE    sm_p1_16

	FMAX_4S(0, 1, 0)
	FMAX_4S(2, 3, 2)
	FMAX_4S(0, 2, 0)

sm_p1_4:
	CMP $4, R6
	BLT sm_p1_reduce

sm_p1_4_loop:
	VLD1.P 16(R5), [V4.S4]
	FMAX_4S(0, 4, 0)
	SUB    $4, R6, R6
	CMP    $4, R6
	BGE    sm_p1_4_loop

sm_p1_reduce:
	FMAXP_4S(0, 0, 0)
	FMAXP_4S(0, 0, 0)

	CMP $0, R6
	BLE sm_p1_bcast

sm_p1_scalar:
	FMOVS.P 4(R5), F4
	FMAXS   F4, F0, F0
	SUBS    $1, R6, R6
	BGT     sm_p1_scalar

sm_p1_bcast:
	// V12 = maxVal broadcast
	VDUP V0.S[0], V12.S4

	// =========================================================================
	// Pass 2: NEON 4-wide exp(x - maxVal) 与 sumExp 累加
	// =========================================================================
	LOAD_EXP_CONSTS(R9)
	MOVD R0, R5
	MOVD R1, R6
	VEOR V0.B16, V0.B16, V0.B16

	CMP $4, R6
	BLT sm_p2_reduce

sm_p2_4_loop:
	VLD1   (R5), [V4.S4]
	FSUB_4S(4, 12, 4)
	EXP_V4
	VST1.P [V4.S4], 16(R5)
	FADD_4S(0, 4, 0)
	SUB    $4, R6, R6
	CMP    $4, R6
	BGE    sm_p2_4_loop

sm_p2_reduce:
	FADDP_4S(0, 0, 0)
	FADDP_4S(0, 0, 0)

	CMP $0, R6
	BLE sm_p3_setup

sm_p2_scalar:
	FMOVS   (R5), F4
	FSUBS   F12, F4, F4
	VDUP    V4.S[0], V4.S4
	EXP_V4
	FMOVS.P F4, 4(R5)
	FADDS   F4, F0, F0
	SUBS    $1, R6, R6
	BGT     sm_p2_scalar

sm_p3_setup:
	// V12 = invSum = 1.0 / sumExp
	FMOVS $1.0, F12
	FDIVS F0, F12, F12
	VDUP  V12.S[0], V12.S4

	// =========================================================================
	// Pass 3: 4 路展开归一化 x[i] *= invSum
	// =========================================================================
	MOVD R0, R5
	MOVD R1, R6

	CMP $16, R6
	BLT sm_p3_4

sm_p3_16:
	VLD1 (R5), [V4.S4, V5.S4, V6.S4, V7.S4]
	FMUL_4S(4, 12, 4)
	FMUL_4S(5, 12, 5)
	FMUL_4S(6, 12, 6)
	FMUL_4S(7, 12, 7)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R5)
	SUB    $16, R6, R6
	CMP    $16, R6
	BGE    sm_p3_16

sm_p3_4:
	CMP $4, R6
	BLT sm_p3_scalar_check

sm_p3_4_loop:
	VLD1 (R5), [V4.S4]
	FMUL_4S(4, 12, 4)
	VST1.P [V4.S4], 16(R5)
	SUB    $4, R6, R6
	CMP    $4, R6
	BGE    sm_p3_4_loop

sm_p3_scalar_check:
	CMP $0, R6
	BLE sm_done

sm_p3_scalar:
	FMOVS   (R5), F4
	FMULS   F12, F4, F4
	FMOVS.P F4, 4(R5)
	SUBS    $1, R6, R6
	BGT     sm_p3_scalar

sm_done:
	RET

// func maxAndSumExpNEON(x *float32, n int) (maxVal, sumExp float32)
// 只读扫描 x[0:n]，返回 maxVal = max(x) 与 sumExp = sum(exp(x[i] - maxVal))，
// 不修改输入数组，供 LogSoftmaxInPlace 与 subScalarNEON 配合使用。
TEXT ·maxAndSumExpNEON(SB), NOSPLIT, $0-24
	MOVD x+0(FP), R0
	MOVD n+8(FP), R1

	CMP $0, R1
	BLE mse_zero

	// Pass 1: 4 路展开求 maxVal
	MOVD  R0, R5
	MOVD  R1, R6
	VLD1R (R0), [V0.S4]
	VORR  V0.B16, V0.B16, V1.B16
	VORR  V0.B16, V0.B16, V2.B16
	VORR  V0.B16, V0.B16, V3.B16

	CMP $16, R6
	BLT mse_p1_4

mse_p1_16:
	VLD1.P 64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
	FMAX_4S(0, 4, 0)
	FMAX_4S(1, 5, 1)
	FMAX_4S(2, 6, 2)
	FMAX_4S(3, 7, 3)
	SUB    $16, R6, R6
	CMP    $16, R6
	BGE    mse_p1_16

	FMAX_4S(0, 1, 0)
	FMAX_4S(2, 3, 2)
	FMAX_4S(0, 2, 0)

mse_p1_4:
	CMP $4, R6
	BLT mse_p1_reduce

mse_p1_4_loop:
	VLD1.P 16(R5), [V4.S4]
	FMAX_4S(0, 4, 0)
	SUB    $4, R6, R6
	CMP    $4, R6
	BGE    mse_p1_4_loop

mse_p1_reduce:
	FMAXP_4S(0, 0, 0)
	FMAXP_4S(0, 0, 0)

	CMP $0, R6
	BLE mse_p1_bcast

mse_p1_scalar:
	FMOVS.P 4(R5), F4
	FMAXS   F4, F0, F0
	SUBS    $1, R6, R6
	BGT     mse_p1_scalar

mse_p1_bcast:
	VDUP V0.S[0], V12.S4

	// Pass 2: 只读 NEON 4-wide sum(exp(x - maxVal))
	LOAD_EXP_CONSTS(R9)
	MOVD R0, R5
	MOVD R1, R6
	VEOR V0.B16, V0.B16, V0.B16

	CMP $4, R6
	BLT mse_p2_reduce

mse_p2_4_loop:
	VLD1.P 16(R5), [V4.S4]
	FSUB_4S(4, 12, 4)
	EXP_V4
	FADD_4S(0, 4, 0)
	SUB    $4, R6, R6
	CMP    $4, R6
	BGE    mse_p2_4_loop

mse_p2_reduce:
	FADDP_4S(0, 0, 0)
	FADDP_4S(0, 0, 0)

	CMP $0, R6
	BLE mse_store

mse_p2_scalar:
	FMOVS.P 4(R5), F4
	FSUBS   F12, F4, F4
	VDUP    V4.S[0], V4.S4
	EXP_V4
	FADDS   F4, F0, F0
	SUBS    $1, R6, R6
	BGT     mse_p2_scalar

mse_store:
	FMOVS F12, maxVal+16(FP)
	FMOVS F0,  sumExp+20(FP)
	RET

mse_zero:
	MOVW ZR, maxVal+16(FP)
	MOVW ZR, sumExp+20(FP)
	RET

// func ssruUpdateNEON(h, c, gate, xProj *float32, n int)
// 融合 SSRU 门控循环状态更新（ARMv8.0 基准 NEON，4 floats/iter + 标量尾）：
//   f = 1 / (1 + exp(-gate[i]))
//   c[i] = xProj[i] + f * (c[i] - xProj[i]) = f*c[i] + (1-f)*xProj[i]
//   h[i] = max(c[i], 0)
TEXT ·ssruUpdateNEON(SB), NOSPLIT, $0-40
	MOVD h+0(FP), R0
	MOVD c+8(FP), R1
	MOVD gate+16(FP), R2
	MOVD xProj+24(FP), R3
	MOVD n+32(FP), R4

	CMP $0, R4
	BLE ssru_done

	VEOR V15.B16, V15.B16, V15.B16
	LOAD_EXP_CONSTS(R9)

	CMP $4, R4
	BLT ssru_scalar_check

ssru_4_loop:
	VLD1.P 16(R2), [V4.S4]
	FNEG_4S(4, 4)
	EXP_V4
	FADD_4S(4, 29, 4)
	FDIV_4S(29, 4, 4)

	VLD1   (R1),   [V8.S4]
	VLD1.P 16(R3), [V9.S4]
	FSUB_4S(8, 9, 8)
	VFMLA  V4.S4, V8.S4, V9.S4
	VST1.P [V9.S4], 16(R1)
	FMAX_4S(9, 15, 9)
	VST1.P [V9.S4], 16(R0)

	SUB $4, R4, R4
	CMP $4, R4
	BGE ssru_4_loop

ssru_scalar_check:
	CMP $0, R4
	BLE ssru_done

ssru_scalar:
	FMOVS.P 4(R2), F4
	FNEGS   F4, F4
	VDUP    V4.S[0], V4.S4
	EXP_V4
	FADDS   F29, F4, F4
	FDIVS   F4, F29, F4

	FMOVS   (R1), F8
	FMOVS.P 4(R3), F9
	FSUBS   F9, F8, F8
	FMADDS  F4, F9, F8, F9
	FMOVS.P F9, 4(R1)
	FMAXS   F15, F9, F9
	FMOVS.P F9, 4(R0)

	SUBS $1, R4, R4
	BGT  ssru_scalar

ssru_done:
	RET
