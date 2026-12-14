//go:build amd64

package kernels

import (
	"fmt"

	"golang.org/x/sys/cpu"
)

// Default 为当前 CPU 支持的最优 SIMD 后端实例，在包初始化时自动选择。
var Default Backend

var (
	useAVX512F32 bool // CPU 支持 AVX-512F 时启用 512-bit F32 FMA 内核
	useAVX2F32   bool // CPU 支持 AVX2 + FMA 时启用 256-bit F32 FMA 内核
)

// hasAVX512VNNI 检查是否同时具备 AVX-512F、BW、VL 与 VNNI 扩展。
func hasAVX512VNNI() bool {
	return cpu.X86.HasAVX512F && cpu.X86.HasAVX512BW && cpu.X86.HasAVX512VL && cpu.X86.HasAVX512VNNI
}

func init() {
	useAVX512F32 = cpu.X86.HasAVX512F
	useAVX2F32 = cpu.X86.HasAVX2 && cpu.X86.HasFMA

	switch {
	case hasAVX512VNNI():
		Default = newAVX512Backend()
	case cpu.X86.HasAVX2:
		Default = newAVX2Backend()
	default:
		Default = newGenericBackend()
	}
}

// DotF32 使用当前 CPU 支持的最优 SIMD 指令（AVX-512F / AVX2+FMA / generic）计算向量点积。
func DotF32(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	if n == 0 {
		return 0
	}
	if useAVX512F32 {
		return dotF32AVX512(&a[0], &b[0], n)
	}
	if useAVX2F32 {
		return dotF32AVX2(&a[0], &b[0], n)
	}
	return dotF32Generic(a[:n], b[:n])
}

// AxpyF32 使用当前 CPU 支持的最优 SIMD 指令计算 dst[i] += alpha * x[i]。
func AxpyF32(dst, x []float32, alpha float32) {
	n := len(dst)
	if len(x) < n {
		n = len(x)
	}
	if n == 0 {
		return
	}
	if useAVX512F32 {
		axpyF32AVX512(&dst[0], &x[0], n, alpha)
		return
	}
	if useAVX2F32 {
		axpyF32AVX2(&dst[0], &x[0], n, alpha)
		return
	}
	axpyF32Generic(dst[:n], x[:n], alpha)
}

// SelectBackend 按名称返回指定后端（"auto"、"avx512"、"avx2"、"neon"、"generic"）；
// 若当前 CPU 或架构不支持该后端，则返回错误。
func SelectBackend(name string) (Backend, error) {
	switch name {
	case "auto", "":
		return Default, nil
	case "avx512":
		if !hasAVX512VNNI() {
			return nil, fmt.Errorf("kernels: avx512 vnni backend not supported on this CPU")
		}
		return newAVX512Backend(), nil
	case "avx2":
		if !cpu.X86.HasAVX2 {
			return nil, fmt.Errorf("kernels: avx2 backend not supported on this CPU")
		}
		return newAVX2Backend(), nil
	case "neon":
		return nil, fmt.Errorf("kernels: neon backend is only supported on arm64")
	case "generic":
		return newGenericBackend(), nil
	default:
		return nil, fmt.Errorf("kernels: unknown backend %q", name)
	}
}
