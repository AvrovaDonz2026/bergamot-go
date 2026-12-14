//go:build arm64

package kernels

import (
	"fmt"

	"golang.org/x/sys/cpu"
)

// Default 为当前 CPU 支持的最优 SIMD 后端实例，在包初始化时自动选择。
var Default Backend

// hasNEONDotProd 检查 ARM64 CPU 是否支持 ARMv8.2-A FEAT_DotProd（SDOT 指令）。
func hasNEONDotProd() bool {
	return cpu.ARM64.HasASIMDDP
}

func init() {
	if hasNEONDotProd() {
		Default = newNEONBackend()
	} else {
		Default = newGenericBackend()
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

// SelectBackend 按名称返回指定后端（"auto"、"avx512"、"avx2"、"neon"、"generic"）；
// 若当前 CPU 或架构不支持该后端，则返回错误。
func SelectBackend(name string) (Backend, error) {
	switch name {
	case "auto", "":
		return Default, nil
	case "neon":
		if !hasNEONDotProd() {
			return nil, fmt.Errorf("kernels: neon dotprod backend not supported on this CPU")
		}
		return newNEONBackend(), nil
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
