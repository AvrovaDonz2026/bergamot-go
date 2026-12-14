// Package marian 实现 Marian/Bergamot v1 二进制量化模型 (.bin) 的零依赖解析。
// 支持读取内嵌的 special:model.yml 架构配置、float32 参数与 intgemm8 量化权重及其尾随缩放因子。
package marian

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

// Marian v1 二进制格式张量数据类型标识（对应 marian::Type 枚举编码）。
const (
	DTypeInt8     uint64 = 0x0101 // 原始字节流（如 special:model.yml YAML 文本）
	DTypeFloat32  uint64 = 0x0404 // IEEE-754 little-endian float32（bias、LayerNorm、*_QuantMultA 标量等）
	DTypeIntGemm8 uint64 = 0x4101 // intgemm 8-bit 量化权重：前 nElem 字节为 int8，末尾附加 4 字节 float32 QuantMult
)

// Tensor 表示从 Marian v1 二进制模型文件中解析出的单个张量。
type Tensor struct {
	Name      string
	DType     uint64
	Shape     []int
	Int8Data  []int8    // 仅 DTypeIntGemm8 (0x4101) 填充，长度为 prod(Shape)
	FloatData []float32 // 仅 DTypeFloat32 (0x0404) 填充，长度为 prod(Shape)
	QuantMult float32   // DTypeIntGemm8 为末尾 4 字节 trailing scale；标量 DTypeFloat32 为 FloatData[0]
	RawBytes  []byte    // DTypeInt8 (0x0101，如 special:model.yml) 或未知类型的原始字节
}

// ModelFile 保存解析后的模型超参配置以及按名称索引的全部张量。
type ModelFile struct {
	Config  Config
	Tensors map[string]*Tensor
}

// rawHeader 对应 Marian v1 文件头中每个张量的 32 字节元数据记录（全 little-endian uint64）。
type rawHeader struct {
	nameLen  uint64 // 张量名称字节长度（含末尾 '\x00' 填充）
	dtype    uint64 // 数据类型标识（DType*）
	shapeLen uint64 // 维度个数（ndim）
	dataLen  uint64 // 张量载荷总字节数（含 intgemm8 尾随 4 字节 scale）
}

// Load 读取并解析 Marian v1 二进制模型文件。
//
// Marian v1 二进制布局（全小端序）：
//  1. [0..8)   version (uint64, 必须为 1)
//  2. [8..16)  numHeaders (uint64, 张量总数)
//  3. [numHeaders * 32B] rawHeader 数组 (nameLen, dtype, shapeLen, dataLen)
//  4. 名称区：依次存放 numHeaders 个 null-padded UTF-8 张量名
//  5. 形状区：依次存放每个张量的 shapeLen 个 int32 维度值
//  6. 对齐区：padLen (uint64) + padLen 字节填充（保证数据区按 256 字节对齐）
//  7. 数据区：依次存放每个张量的 dataLen 字节载荷；其中 intgemm8 (0x4101) 布局为
//     [nElem 字节 int8 权重] + [4 字节 float32 trailing QuantMult 量化系数]
func Load(path string) (*ModelFile, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("marian: read file: %w", err)
	}
	if len(data) < 16 {
		return nil, fmt.Errorf("marian: file too small (%d bytes)", len(data))
	}

	version := binary.LittleEndian.Uint64(data[0:8])
	if version != 1 {
		return nil, fmt.Errorf("marian: unsupported binary version %d", version)
	}
	numHeaders := binary.LittleEndian.Uint64(data[8:16])
	off := uint64(16)

	headerBytes := numHeaders * 32
	if off+headerBytes > uint64(len(data)) {
		return nil, fmt.Errorf("marian: truncated headers")
	}

	headers := make([]rawHeader, numHeaders)
	for i := uint64(0); i < numHeaders; i++ {
		headers[i] = rawHeader{
			nameLen:  binary.LittleEndian.Uint64(data[off : off+8]),
			dtype:    binary.LittleEndian.Uint64(data[off+8 : off+16]),
			shapeLen: binary.LittleEndian.Uint64(data[off+16 : off+24]),
			dataLen:  binary.LittleEndian.Uint64(data[off+24 : off+32]),
		}
		off += 32
	}

	names := make([]string, numHeaders)
	for i, h := range headers {
		if off+h.nameLen > uint64(len(data)) {
			return nil, fmt.Errorf("marian: truncated tensor name at index %d", i)
		}
		rawName := data[off : off+h.nameLen]
		off += h.nameLen
		names[i] = string(bytes.TrimRight(rawName, "\x00"))
	}

	shapes := make([][]int, numHeaders)
	for i, h := range headers {
		byteLen := h.shapeLen * 4
		if off+byteLen > uint64(len(data)) {
			return nil, fmt.Errorf("marian: truncated shape at index %d (%s)", i, names[i])
		}
		sh := make([]int, h.shapeLen)
		for d := uint64(0); d < h.shapeLen; d++ {
			sh[d] = int(int32(binary.LittleEndian.Uint32(data[off : off+4])))
			off += 4
		}
		shapes[i] = sh
	}

	if off+8 > uint64(len(data)) {
		return nil, fmt.Errorf("marian: truncated padLen")
	}
	padLen := binary.LittleEndian.Uint64(data[off : off+8])
	off += 8
	if off+padLen > uint64(len(data)) {
		return nil, fmt.Errorf("marian: truncated padding")
	}
	off += padLen

	mf := &ModelFile{
		Tensors: make(map[string]*Tensor, numHeaders),
	}

	for i, h := range headers {
		if off+h.dataLen > uint64(len(data)) {
			return nil, fmt.Errorf("marian: truncated tensor data for %q", names[i])
		}
		raw := data[off : off+h.dataLen]
		off += h.dataLen

		nElem := uint64(1)
		for _, dim := range shapes[i] {
			if dim < 0 {
				return nil, fmt.Errorf("marian: negative dimension %d in %q", dim, names[i])
			}
			nElem *= uint64(dim)
		}

		t := &Tensor{
			Name:  names[i],
			DType: h.dtype,
			Shape: shapes[i],
		}

		switch h.dtype {
		case DTypeIntGemm8:
			if nElem > uint64(len(raw)) {
				return nil, fmt.Errorf("marian: intgemm8 tensor %q dataLen %d < nElem %d", t.Name, len(raw), nElem)
			}
			t.Int8Data = make([]int8, nElem)
			for j := uint64(0); j < nElem; j++ {
				t.Int8Data[j] = int8(raw[j])
			}
			// intgemm8 载荷末尾 4 字节存储该权重矩阵的静态量化缩放因子 QuantMult。
			if uint64(len(raw)) >= nElem+4 {
				t.QuantMult = math.Float32frombits(binary.LittleEndian.Uint32(raw[nElem : nElem+4]))
			}
		case DTypeFloat32:
			if nElem*4 > uint64(len(raw)) {
				return nil, fmt.Errorf("marian: float32 tensor %q dataLen %d < nElem*4 %d", t.Name, len(raw), nElem*4)
			}
			t.FloatData = make([]float32, nElem)
			for j := uint64(0); j < nElem; j++ {
				t.FloatData[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[j*4 : j*4+4]))
			}
			if nElem == 1 {
				t.QuantMult = t.FloatData[0]
			}
		case DTypeInt8:
			t.RawBytes = make([]byte, len(raw))
			copy(t.RawBytes, raw)
		default:
			t.RawBytes = make([]byte, len(raw))
			copy(t.RawBytes, raw)
		}

		mf.Tensors[t.Name] = t
	}

	if ymlTensor, ok := mf.Tensors["special:model.yml"]; ok {
		cfg, err := parseConfig(ymlTensor.RawBytes)
		if err != nil {
			return nil, fmt.Errorf("marian: parse special:model.yml: %w", err)
		}
		mf.Config = cfg
	}

	return mf, nil
}

// GetQuantMultA 查询权重 weightName 对应的静态激活量化乘子（张量名 weightName + "_QuantMultA"）。
// 若模型未包含静态激活缩放因子则返回 0，推理层将回退为动态 per-row 量化。
func (m *ModelFile) GetQuantMultA(weightName string) float32 {
	if t, ok := m.Tensors[weightName+"_QuantMultA"]; ok {
		return t.QuantMult
	}
	return 0
}
