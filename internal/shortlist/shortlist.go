// Package shortlist 实现 Marian BinaryShortlist (.s2t.bin) 词法短名单加载与过滤。
// 通过将源句 token 映射为候选目标词子集，将解码器输出投影从全词表 (~32K) 缩减至数百词，显著降低推理开销。
package shortlist

import (
	"encoding/binary"
	"fmt"
	"os"
	"slices"
)

// Shortlist 保存 Marian BinaryShortlist 的 CSR (Compressed Sparse Row) 稀疏映射表。
// 加载后内部数组只读，可安全地被多个 goroutine 并发查询。
type Shortlist struct {
	Magic0          uint64   // 文件魔数低 64 位
	Magic1          uint64   // 文件魔数高 64 位
	FirstNum        uint64   // 始终保留的高频目标词前缀个数 [0 .. FirstNum-1]
	BestNum         uint64   // 每个源词最多映射的候选目标词数（用于容量预估）
	wordToOffset    []uint64 // CSR 行指针数组：源词 tok 的候选区间为 [wordToOffset[tok], wordToOffset[tok+1])
	offsetToWordIds []uint32 // CSR 列索引数组：连续存放所有源词对应的目标 token ID
}

// Load 读取并解析 Marian BinaryShortlist (.s2t.bin) 文件。
//
// 二进制 CSR 布局（全小端序）：
//  1. [0..48)  固定 48 字节文件头：Magic0, Magic1, FirstNum, BestNum, w2oSize, o2wSize（各 uint64）
//  2. [w2oSize * 8B] wordToOffset ([]uint64)，长度通常为 SrcVocabSize + 1
//  3. [o2wSize * 4B] offsetToWordIds ([]uint32)，紧缩存储所有候选目标 token ID
func Load(path string) (*Shortlist, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("shortlist: read file: %w", err)
	}
	if len(data) < 48 {
		return nil, fmt.Errorf("shortlist: file too small (%d bytes)", len(data))
	}

	s := &Shortlist{
		Magic0:   binary.LittleEndian.Uint64(data[0:8]),
		Magic1:   binary.LittleEndian.Uint64(data[8:16]),
		FirstNum: binary.LittleEndian.Uint64(data[16:24]),
		BestNum:  binary.LittleEndian.Uint64(data[24:32]),
	}
	w2oSize := binary.LittleEndian.Uint64(data[32:40])
	o2wSize := binary.LittleEndian.Uint64(data[40:48])

	expectedSize := uint64(48) + w2oSize*8 + o2wSize*4
	if uint64(len(data)) < expectedSize {
		return nil, fmt.Errorf("shortlist: truncated file: got %d bytes, need at least %d", len(data), expectedSize)
	}

	off := uint64(48)
	s.wordToOffset = make([]uint64, w2oSize)
	for i := uint64(0); i < w2oSize; i++ {
		s.wordToOffset[i] = binary.LittleEndian.Uint64(data[off : off+8])
		off += 8
	}

	s.offsetToWordIds = make([]uint32, o2wSize)
	for i := uint64(0); i < o2wSize; i++ {
		s.offsetToWordIds[i] = binary.LittleEndian.Uint32(data[off : off+4])
		off += 4
	}

	return s, nil
}

// Filter 根据源序列 srcTokens 查表返回去重且升序排列的候选目标 token ID 列表。
// 结果始终包含前 FirstNum 个高频基础词 [0 .. FirstNum-1]，并合并每个 srcToken
// 在 CSR 区间 offsetToWordIds[wordToOffset[tok] : wordToOffset[tok+1]] 中的映射目标词。
func (s *Shortlist) Filter(srcTokens []int32) []int32 {
	capHint := int(s.FirstNum) + len(srcTokens)*int(s.BestNum)
	seen := make(map[int32]struct{}, capHint)

	for i := uint64(0); i < s.FirstNum; i++ {
		seen[int32(i)] = struct{}{}
	}

	w2oLen := uint64(len(s.wordToOffset))
	o2wLen := uint64(len(s.offsetToWordIds))
	for _, tok := range srcTokens {
		if tok < 0 {
			continue
		}
		idx := uint64(tok)
		if idx+1 >= w2oLen {
			continue
		}
		start := s.wordToOffset[idx]
		end := s.wordToOffset[idx+1]
		if start > end || end > o2wLen {
			continue
		}
		for i := start; i < end; i++ {
			seen[int32(s.offsetToWordIds[i])] = struct{}{}
		}
	}

	out := make([]int32, 0, len(seen))
	for id := range seen {
		out = append(out, id)
	}
	slices.Sort(out)
	return out
}
