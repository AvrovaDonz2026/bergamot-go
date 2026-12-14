//go:build !amd64 && !arm64

package kernels

import "fmt"

// Default 在非 amd64/arm64 架构上默认指向通用标量后端。
var Default Backend = newGenericBackend()

// DotF32 使用通用标量实现计算向量点积。
func DotF32(a, b []float32) float32 {
	return dotF32Generic(a, b)
}

// AxpyF32 使用通用标量实现计算 dst[i] += alpha * x[i]。
func AxpyF32(dst, x []float32, alpha float32) {
	axpyF32Generic(dst, x, alpha)
}

// SelectBackend 按名称返回指定后端；非 amd64/arm64 架构仅支持 "auto" 与 "generic"。
func SelectBackend(name string) (Backend, error) {
	switch name {
	case "auto", "":
		return Default, nil
	case "generic":
		return newGenericBackend(), nil
	case "avx512", "avx2":
		return nil, fmt.Errorf("kernels: %s backend is only supported on amd64", name)
	case "neon":
		return nil, fmt.Errorf("kernels: neon backend is only supported on arm64")
	default:
		return nil, fmt.Errorf("kernels: unknown backend %q", name)
	}
}
