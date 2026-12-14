// Package spm 实现零依赖的 SentencePiece Unigram LM 分词器。
// 支持直接解析 .spm (ModelProto) 二进制 Protobuf 文件、nmt_nfkc 文本归一化、
// 基于前缀 Trie 的 Viterbi DP 最优切分，以及 UTF-8 byte-fallback 编解码。
package spm

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// SentencePiece 词表项类型常量（对应 sentencepiece_model.proto 中的 SentencePiece.Type）。
const (
	PieceTypeNormal      int32 = 1 // 普通子词
	PieceTypeUnknown     int32 = 2 // 未知词 (<unk>)
	PieceTypeControl     int32 = 3 // 控制符号 (<s>, </s> 等)
	PieceTypeUserDefined int32 = 4 // 用户自定义符号（Viterbi 得分固定为 0.0）
	PieceTypeUnused      int32 = 5 // 保留未用符号
	PieceTypeByte        int32 = 6 // 单字节回退符号 (<0x00>..<0xFF>)

	spaceMarker = "▁" // U+2581，SentencePiece 词首/空格转义符
)

type sentencePiece struct {
	piece string
	score float32
	ptype int32
}

type trieNode struct {
	children map[byte]*trieNode
	id       int32
	score    float32
	hasVal   bool
}

// Tokenizer 实现零依赖的 SentencePiece Unigram LM 分词器。
// 构建完成后内部状态只读，可安全地被多个 goroutine 并发调用。
type Tokenizer struct {
	pieces                 []sentencePiece
	byteTokens             [256]int32
	hasByteFallback        bool
	unkID                  int32
	bosID                  int32
	eosID                  int32
	padID                  int32
	unkSurface             string
	normalizerName         string
	nmtNFKC                bool
	addDummyPrefix         bool
	removeExtraWhitespaces bool
	escapeWhitespaces      bool
	minScore               float32
	root                   *trieNode
}

// protoField 表示从 Protobuf 字节流中解出的单个字段（仅支持 varint / fixed64 / bytes / fixed32）。
type protoField struct {
	num      uint64
	wireType uint64
	varint   uint64
	fixed32  uint32
	fixed64  uint64
	bytes    []byte
}

func readVarint(b []byte, pos int) (uint64, int, error) {
	var val uint64
	var shift uint
	for {
		if pos >= len(b) {
			return 0, pos, fmt.Errorf("spm: unexpected EOF reading varint")
		}
		c := b[pos]
		pos++
		val |= uint64(c&0x7f) << shift
		if c&0x80 == 0 {
			return val, pos, nil
		}
		shift += 7
		if shift >= 64 {
			return 0, pos, fmt.Errorf("spm: varint overflow")
		}
	}
}

// parseProtoFields 手写解析标准 Protobuf wire format：
//   - tag = (field_number << 3) | wire_type
//   - wireType 0: varint (bool / int32 / enum)
//   - wireType 1: 64-bit little-endian (fixed64 / double)
//   - wireType 2: length-delimited (string / bytes / embedded message)
//   - wireType 5: 32-bit little-endian (fixed32 / float32)
func parseProtoFields(b []byte) ([]protoField, error) {
	var fields []protoField
	pos := 0
	for pos < len(b) {
		tag, next, err := readVarint(b, pos)
		if err != nil {
			return nil, err
		}
		pos = next
		f := protoField{
			num:      tag >> 3,
			wireType: tag & 7,
		}
		switch f.wireType {
		case 0: // varint
			v, next, err := readVarint(b, pos)
			if err != nil {
				return nil, err
			}
			f.varint = v
			pos = next
		case 1: // 64-bit
			if pos+8 > len(b) {
				return nil, fmt.Errorf("spm: unexpected EOF reading fixed64")
			}
			f.fixed64 = binary.LittleEndian.Uint64(b[pos : pos+8])
			pos += 8
		case 2: // length-delimited
			ln, next, err := readVarint(b, pos)
			if err != nil {
				return nil, err
			}
			pos = next
			if pos+int(ln) > len(b) {
				return nil, fmt.Errorf("spm: unexpected EOF reading length-delimited field %d", f.num)
			}
			f.bytes = b[pos : pos+int(ln)]
			pos += int(ln)
		case 5: // 32-bit
			if pos+4 > len(b) {
				return nil, fmt.Errorf("spm: unexpected EOF reading fixed32")
			}
			f.fixed32 = binary.LittleEndian.Uint32(b[pos : pos+4])
			pos += 4
		default:
			return nil, fmt.Errorf("spm: unsupported wire type %d", f.wireType)
		}
		fields = append(fields, f)
	}
	return fields, nil
}

// Load 读取并解析 SentencePiece ModelProto (.spm) 模型文件，并构建字节级前缀 Trie。
//
// ModelProto 核心 Protobuf 字段编号：
//   - field 1 (repeated SentencePiece): #1 piece(string), #2 score(float32), #3 type(enum)
//   - field 2 (TrainerSpec): #35 byte_fallback, #40 unk_id, #41 bos_id, #42 eos_id, #43 pad_id, #44 unk_surface
//   - field 3 (NormalizerSpec): #1 name(string, 如 "nmt_nfkc"), #3 add_dummy_prefix, #4 remove_extra_whitespaces, #5 escape_whitespaces
func Load(path string) (*Tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("spm: read file: %w", err)
	}

	topFields, err := parseProtoFields(data)
	if err != nil {
		return nil, fmt.Errorf("spm: parse ModelProto: %w", err)
	}

	t := &Tokenizer{
		unkID:                  0,
		bosID:                  1,
		eosID:                  2,
		padID:                  -1,
		unkSurface:             " ⁇ ",
		addDummyPrefix:         true,
		removeExtraWhitespaces: true,
		escapeWhitespaces:      true,
		minScore:               0,
		root:                   &trieNode{id: -1},
	}
	for i := range t.byteTokens {
		t.byteTokens[i] = -1
	}

	for _, f := range topFields {
		switch f.num {
		case 1: // repeated SentencePiece pieces
			pFields, err := parseProtoFields(f.bytes)
			if err != nil {
				return nil, fmt.Errorf("spm: parse SentencePiece: %w", err)
			}
			sp := sentencePiece{ptype: PieceTypeNormal}
			for _, pf := range pFields {
				switch pf.num {
				case 1:
					sp.piece = string(pf.bytes)
				case 2:
					sp.score = math.Float32frombits(pf.fixed32)
				case 3:
					sp.ptype = int32(pf.varint)
				}
			}
			t.pieces = append(t.pieces, sp)

		case 2: // TrainerSpec
			tsFields, err := parseProtoFields(f.bytes)
			if err != nil {
				return nil, fmt.Errorf("spm: parse TrainerSpec: %w", err)
			}
			for _, tf := range tsFields {
				switch tf.num {
				case 35: // byte_fallback
					t.hasByteFallback = tf.varint != 0
				case 40: // unk_id
					t.unkID = int32(tf.varint)
				case 41: // bos_id
					t.bosID = int32(tf.varint)
				case 42: // eos_id
					t.eosID = int32(tf.varint)
				case 43: // pad_id
					t.padID = int32(tf.varint)
				case 44: // unk_surface
					t.unkSurface = string(tf.bytes)
				}
			}

		case 3: // NormalizerSpec
			nsFields, err := parseProtoFields(f.bytes)
			if err != nil {
				return nil, fmt.Errorf("spm: parse NormalizerSpec: %w", err)
			}
			for _, nf := range nsFields {
				switch nf.num {
				case 1: // name (e.g. "nmt_nfkc", "nfkc")
					t.normalizerName = string(nf.bytes)
					if strings.Contains(t.normalizerName, "nfkc") {
						t.nmtNFKC = true
					}
				case 3: // add_dummy_prefix
					t.addDummyPrefix = nf.varint != 0
				case 4: // remove_extra_whitespaces
					t.removeExtraWhitespaces = nf.varint != 0
				case 5: // escape_whitespaces
					t.escapeWhitespaces = nf.varint != 0
				}
			}
		}
	}

	if len(t.pieces) == 0 {
		return nil, fmt.Errorf("spm: no pieces found in %q", path)
	}

	// 将 Normal 与 UserDefined 词条插入字节前缀 Trie，同时建立 <0xXX> 字节回退查表。
	hasNormal := false
	for id, sp := range t.pieces {
		switch sp.ptype {
		case PieceTypeNormal, PieceTypeUserDefined:
			if sp.piece == "" {
				continue
			}
			score := sp.score
			if sp.ptype == PieceTypeUserDefined {
				score = 0.0
			} else {
				if !hasNormal || score < t.minScore {
					t.minScore = score
					hasNormal = true
				}
			}
			t.insertTrie(sp.piece, int32(id), score)
		case PieceTypeByte:
			if b, ok := parseBytePiece(sp.piece); ok {
				t.byteTokens[b] = int32(id)
				t.hasByteFallback = true
			}
		}
	}

	return t, nil
}

func (t *Tokenizer) insertTrie(piece string, id int32, score float32) {
	node := t.root
	for i := 0; i < len(piece); i++ {
		b := piece[i]
		if node.children == nil {
			node.children = make(map[byte]*trieNode)
		}
		next, ok := node.children[b]
		if !ok {
			next = &trieNode{id: -1}
			node.children[b] = next
		}
		node = next
	}
	node.id = id
	node.score = score
	node.hasVal = true
}

func parseBytePiece(s string) (byte, bool) {
	if len(s) == 6 && strings.HasPrefix(s, "<0x") && strings.HasSuffix(s, ">") {
		v, err := strconv.ParseUint(s[3:5], 16, 8)
		if err == nil {
			return byte(v), true
		}
	}
	return 0, false
}

// VocabSize 返回词表总大小。
func (t *Tokenizer) VocabSize() int { return len(t.pieces) }

// EOSID 返回句子结束符 (</s>) 的 token ID。
func (t *Tokenizer) EOSID() int32 { return t.eosID }

// UNKID 返回未知词 (<unk>) 的 token ID。
func (t *Tokenizer) UNKID() int32 { return t.unkID }

// BOSID 返回句子起始符 (<s>) 的 token ID（未启用时为 -1）。
func (t *Tokenizer) BOSID() int32 { return t.bosID }

// PADID 返回填充符 (<pad>) 的 token ID（未启用时为 -1）。
func (t *Tokenizer) PADID() int32 { return t.padID }

// Piece 返回指定 token ID 对应的子词字符串；越界时返回空串。
func (t *Tokenizer) Piece(id int32) string {
	if id < 0 || int(id) >= len(t.pieces) {
		return ""
	}
	return t.pieces[id].piece
}

// normalizeNMTNFKCRune 执行 SentencePiece nmt_nfkc 对全角 ASCII 与全角空格的归一化：
//   - U+FF01..U+FF5E（全角标点/数字/字母，如 ！，：；？（）０-９Ａ-Ｚａ-ｚ）-> U+0021..U+007E
//   - U+3000（表意文字全角空格）-> ASCII 空格 ' '
//   - 汉字标点 U+3002（。）与 U+3001（、）不在该区间内，保持原样。
func normalizeNMTNFKCRune(r rune) rune {
	if r >= 0xFF01 && r <= 0xFF5E {
		return r - 0xFEE0
	}
	if r == 0x3000 {
		return ' '
	}
	return r
}

// normalize 按 NormalizerSpec 对输入文本执行全角归一化、空白折叠与 ▁ 前缀转义。
func (t *Tokenizer) normalize(text string) string {
	if text == "" {
		return ""
	}
	var sb strings.Builder
	sb.Grow(len(text) + 4)

	if t.removeExtraWhitespaces {
		inSpace := false
		started := false
		for _, r := range text {
			if t.nmtNFKC {
				r = normalizeNMTNFKCRune(r)
			}
			if unicode.IsSpace(r) {
				if started {
					inSpace = true
				}
				continue
			}
			if !started {
				if t.addDummyPrefix {
					if t.escapeWhitespaces {
						sb.WriteString(spaceMarker)
					} else {
						sb.WriteByte(' ')
					}
				}
				started = true
			} else if inSpace {
				if t.escapeWhitespaces {
					sb.WriteString(spaceMarker)
				} else {
					sb.WriteByte(' ')
				}
				inSpace = false
			}
			sb.WriteRune(r)
		}
		return sb.String()
	}

	if t.addDummyPrefix {
		if t.escapeWhitespaces {
			sb.WriteString(spaceMarker)
		} else {
			sb.WriteByte(' ')
		}
	}
	for _, r := range text {
		if t.nmtNFKC {
			r = normalizeNMTNFKCRune(r)
		}
		if r == ' ' && t.escapeWhitespaces {
			sb.WriteString(spaceMarker)
		} else {
			sb.WriteRune(r)
		}
	}
	return sb.String()
}

// Encode 使用 Unigram LM Viterbi DP 将输入文本切分为 token ID 序列。
//
// 算法要点：
//   - 状态定义：bestScore[pos] 为前缀 norm[:pos] 的最大对数概率和，bestPrev/bestID 记录回溯指针。
//   - 状态转移：按 UTF-8 rune 边界 i 推进，沿前缀 Trie 枚举所有匹配子词 norm[i:end]，
//     执行松弛 bestScore[end] = max(bestScore[end], bestScore[i] + piece.score)。
//   - 未登录字符回退：若单字符 norm[i:i+runeSize] 不在词表中，则以 unkScore = minScore - 10.0 转移，
//     并在回溯阶段展开为 UTF-8 byte-fallback (<0xXX>) 序列（或合并连续 <unk>）。
//   - 本方法不会自动追加 EOS；翻译调用方需按模型要求手动附加 EOSID()。
func (t *Tokenizer) Encode(text string) []int32 {
	norm := t.normalize(text)
	n := len(norm)
	if n == 0 {
		return nil
	}

	const unkPenalty float32 = 10.0
	unkScore := t.minScore - unkPenalty
	negInf := float32(math.Inf(-1))

	bestScore := make([]float32, n+1)
	bestPrev := make([]int, n+1)
	bestID := make([]int32, n+1)
	for i := 1; i <= n; i++ {
		bestScore[i] = negInf
		bestPrev[i] = -1
		bestID[i] = -1
	}

	for i := 0; i < n; {
		_, runeSize := utf8.DecodeRuneInString(norm[i:])
		if bestScore[i] == negInf {
			i += runeSize
			continue
		}

		// 从字节偏移 i 出发沿前缀 Trie 匹配所有可能子词。
		node := t.root
		matchedSingleRune := false
		for j := i; j < n; j++ {
			next, ok := node.children[norm[j]]
			if !ok {
				break
			}
			node = next
			if node.hasVal {
				end := j + 1
				if end == i+runeSize {
					matchedSingleRune = true
				}
				cand := bestScore[i] + node.score
				if cand > bestScore[end] {
					bestScore[end] = cand
					bestPrev[end] = i
					bestID[end] = node.id
				}
			}
		}

		// 单字符兜底转移（回溯时展开为 byte tokens 或 UNK）。
		if !matchedSingleRune {
			end := i + runeSize
			cand := bestScore[i] + unkScore
			if cand > bestScore[end] {
				bestScore[end] = cand
				bestPrev[end] = i
				bestID[end] = -1
			}
		}

		i += runeSize
	}

	// 从终点 n 反向回溯最优路径至 0。
	type span struct {
		start int
		end   int
		id    int32
	}
	var rev []span
	for pos := n; pos > 0; {
		prev := bestPrev[pos]
		if prev < 0 {
			// 防御性兜底：每个 rune 都有单字符转移，正常情况下不会触发。
			prev = pos - 1
		}
		rev = append(rev, span{start: prev, end: pos, id: bestID[pos]})
		pos = prev
	}

	out := make([]int32, 0, len(rev))
	prevWasUnk := false
	for k := len(rev) - 1; k >= 0; k-- {
		sp := rev[k]
		if sp.id >= 0 {
			out = append(out, sp.id)
			prevWasUnk = false
			continue
		}
		if t.hasByteFallback {
			for idx := sp.start; idx < sp.end; idx++ {
				bt := t.byteTokens[norm[idx]]
				if bt >= 0 {
					out = append(out, bt)
				} else {
					out = append(out, t.unkID)
				}
			}
			prevWasUnk = false
		} else if !prevWasUnk {
			out = append(out, t.unkID)
			prevWasUnk = true
		}
	}

	return out
}

// Decode 将 token ID 序列还原为 UTF-8 字符串，自动跳过控制符、还原 <0xXX> 字节序列，
// 并将 ▁ 替换为空格（若启用 addDummyPrefix 则去除首部前导空格）。
func (t *Tokenizer) Decode(ids []int32) string {
	var buf []byte
	for _, id := range ids {
		if id < 0 || int(id) >= len(t.pieces) {
			continue
		}
		if id == t.eosID || id == t.bosID || id == t.padID {
			continue
		}
		sp := t.pieces[id]
		switch sp.ptype {
		case PieceTypeControl, PieceTypeUnused:
			continue
		case PieceTypeUnknown:
			buf = append(buf, t.unkSurface...)
		case PieceTypeByte:
			if b, ok := parseBytePiece(sp.piece); ok {
				buf = append(buf, b)
			}
		default:
			buf = append(buf, sp.piece...)
		}
	}

	s := string(buf)
	if t.escapeWhitespaces {
		s = strings.ReplaceAll(s, spaceMarker, " ")
	}
	if t.addDummyPrefix {
		s = strings.TrimPrefix(s, " ")
	}
	return s
}
