//go:build arm64

package kernels

import (
	"fmt"

	"golang.org/x/sys/cpu"
)

// Default 为当前 CPU 支持的最优 SIMD 后端实例，在包初始化时按三层优先级自动选择：
//   1. i8mm      (ARMv8.6-A FEAT_I8MM SMMLA，32 MAC/指令)
//   2. neon      (ARMv8.2-A FEAT_DotProd SDOT，16 MAC/指令)
//   3. neon-base (ARMv8.0-A 基准 NEON SMULL+SADALP，所有 ARM64 CPU 恒支持)
var Default Backend

// hasARM64I8MM 检查 ARM64 CPU 是否支持 ARMv8.6-A FEAT_I8MM（SMMLA 指令）。
func hasARM64I8MM() bool {
	return cpu.ARM64.HasI8MM
}

// hasNEONDotProd 检查 ARM64 CPU 是否支持 ARMv8.2-A FEAT_DotProd（SDOT 指令）。
func hasNEONDotProd() bool {
	return cpu.ARM64.HasASIMDDP
}

func init() {
	switch {
	case hasARM64I8MM():
		Default = newI8MMBackend()
	case hasNEONDotProd():
		Default = newNEONBackend()
	default:
		Default = newNEONBaseBackend()
	}
}

// DotF32 使用 ARM64 NEON VFMLA 指令计算向量点积。
func DotF32(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	if n == 0 {
		return 0
	}
	return dotF32NEON(&a[0], &b[0], n)
}

// AxpyF32 使用 ARM64 NEON VFMLA 指令计算 dst[i] += alpha * x[i]。
func AxpyF32(dst, x []float32, alpha float32) {
	n := len(dst)
	if len(x) < n {
		n = len(x)
	}
	if n == 0 {
		return
	}
	axpyF32NEON(&dst[0], &x[0], n, alpha)
}

// SelectBackend 按名称返回指定后端（"auto"、"i8mm"、"neon"、"neon-base"、"generic" 等）；
// 若当前 CPU 或架构不支持该后端，则返回错误。
func SelectBackend(name string) (Backend, error) {
	switch name {
	case "auto", "":
		return Default, nil
	case "i8mm":
		if !hasARM64I8MM() {
			return nil, fmt.Errorf("kernels: i8mm backend not supported on this CPU")
		}
		return newI8MMBackend(), nil
	case "neon":
		if !hasNEONDotProd() {
			return nil, fmt.Errorf("kernels: neon dotprod backend not supported on this CPU")
		}
		return newNEONBackend(), nil
	case "neon-base":
		return newNEONBaseBackend(), nil
	case "avx512":
		return nil, fmt.Errorf("kernels: avx512 backend is only supported on amd64")
	case "avx2":
		return nil, fmt.Errorf("kernels: avx2 backend is only supported on amd64")
	case "generic":
		return newGenericBackend(), nil
	default:
		return nil, fmt.Errorf("kernels: unknown backend %q", name)
	}
}
