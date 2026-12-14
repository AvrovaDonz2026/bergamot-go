// Package splitter 提供面向多语言（CJK 与拉丁/西里尔语）的无损分句与译文重组能力。
//
// 核心设计目标：
//  1. Split 将输入文本切分为可并行翻译的 Segment 列表，同时保留每个片段后的原始空白与换行（TrailingSep）。
//  2. 避免误切英文缩写（如 Mr.、Dr.、e.g.、U.S.）、小数（3.14）以及 URL（https://...）。
//  3. Join 在还原原始段落换行的同时，自动处理 CJK → 拉丁语跨句拼接缺失空格的问题，并保持 CJK → CJK 无空格拼接。
package splitter

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// Segment 表示切分后的单个句子或段落片段，以及紧随其后的原始空白分隔符。
type Segment struct {
	Text        string // 待翻译的句子正文（纯空白前导段时可为空）
	TrailingSep string // 紧跟在该片段后的原始空格/制表符/换行符，用于 Join 无损还原排版
}

// nonBreakingAbbrevs 记录小写形式（不含末尾句点）的不触发断句的常见英文缩写。
var nonBreakingAbbrevs = map[string]bool{
	"mr": true, "mrs": true, "ms": true, "dr": true, "prof": true,
	"sr": true, "jr": true, "st": true, "vs": true, "etc": true,
	"fig": true, "no": true, "vol": true, "inc": true, "ltd": true,
	"co": true, "corp": true, "dept": true, "approx": true, "est": true,
	"gov": true, "gen": true, "col": true, "lt": true, "sgt": true,
	"capt": true, "rev": true, "hon": true, "pres": true, "sen": true,
	"rep": true, "ave": true, "blvd": true, "rd": true, "ln": true,
	"mt": true, "ft": true, "jan": true, "feb": true, "mar": true,
	"apr": true, "jun": true, "jul": true, "aug": true, "sep": true,
	"sept": true, "oct": true, "nov": true, "dec": true,
	"e.g": true, "i.e": true, "u.s": true, "u.k": true, "u.s.a": true,
	"ph.d": true, "a.m": true, "p.m": true,
}

// Split 将多语言文本切分为可独立翻译的 Segment 切片，并在 TrailingSep 中完整保留空白与换行。
// 对同一段原文直接执行 Join(Split(text), 原文各段) 可实现字节级无损还原。
func Split(text string) []Segment {
	if text == "" {
		return nil
	}

	var segments []Segment
	n := len(text)
	i := 0

	// 保留前导空白为独立空文本段，确保 Join 能够完整还原首行缩进与空行。
	leadEnd := consumeWhitespace(text, 0)
	if leadEnd > 0 {
		segments = append(segments, Segment{
			Text:        "",
			TrailingSep: text[:leadEnd],
		})
		i = leadEnd
		if i >= n {
			return segments
		}
	}

	segStart := i
	for i < n {
		r, size := utf8.DecodeRuneInString(text[i:])

		// 换行符始终强制切分，以严格保留段落边界与空行结构。
		if r == '\n' || r == '\r' {
			segText := strings.TrimRightFunc(text[segStart:i], isInlineSpace)
			// 将换行前的行内空白一并归入 TrailingSep，避免带入模型输入。
			sepStart := segStart + len(segText)
			sepEnd := consumeWhitespace(text, sepStart)
			segments = append(segments, Segment{
				Text:        segText,
				TrailingSep: text[sepStart:sepEnd],
			})
			i = sepEnd
			segStart = i
			continue
		}

		// CJK 句末标点：。！？；
		if isCJKSentenceEnd(r) {
			j := i + size
			// 合并连续句末标点（如 ！？、！！）。
			for j < n {
				nr, nsize := utf8.DecodeRuneInString(text[j:])
				if isCJKSentenceEnd(nr) || nr == '!' || nr == '?' {
					j += nsize
				} else {
					break
				}
			}
			// 将紧随其后的右引号/右括号归入当前句。
			for j < n {
				nr, nsize := utf8.DecodeRuneInString(text[j:])
				if isClosingBracketOrQuote(nr) {
					j += nsize
				} else {
					break
				}
			}
			sepEnd := consumeWhitespace(text, j)
			segments = append(segments, Segment{
				Text:        text[segStart:j],
				TrailingSep: text[j:sepEnd],
			})
			i = sepEnd
			segStart = i
			continue
		}

		// 拉丁/西里尔/欧洲语系句末标点：. ! ?
		if r == '.' || r == '!' || r == '?' {
			// 若当前处于 URL token 内，整体跳过 URL 内部句点。
			if urlEnd := matchURLFromTokenStart(text, segStart, i); urlEnd > i {
				// 若 URL 末尾紧跟句末标点（如 "https://example.com!"），允许在该标点后断句。
				lastR, lastSize := utf8.DecodeLastRuneInString(text[i:urlEnd])
				if (lastR == '.' || lastR == '!' || lastR == '?') && urlEnd > i+lastSize {
					i = urlEnd - lastSize
					r, size = utf8.DecodeRuneInString(text[i:])
				} else {
					i = urlEnd
					continue
				}
			}

			// 合并连续 . ! ?（如 "..."、"?!"、"!!"）。
			punctStart := i
			j := i + size
			for j < n {
				nr, nsize := utf8.DecodeRuneInString(text[j:])
				if nr == '.' || nr == '!' || nr == '?' {
					j += nsize
				} else {
					break
				}
			}
			punctEnd := j

			// 吸收紧随标点后的右引号/右括号。
			for j < n {
				nr, nsize := utf8.DecodeRuneInString(text[j:])
				if isClosingBracketOrQuote(nr) {
					j += nsize
				} else {
					break
				}
			}

			// 拉丁语系句末标点后必须跟随空白、换行或 EOF 才视为有效句边界。
			if j < n {
				nextR, _ := utf8.DecodeRuneInString(text[j:])
				if !unicode.IsSpace(nextR) {
					i = punctEnd
					continue
				}
			}

			// 单个句点需排除小数（3.14）与非断句缩写（Dr.、U.S.、e.g.）。
			if r == '.' && punctEnd-punctStart == 1 {
				if isDecimalContext(text, punctStart) || isNonBreakingAbbrev(text, segStart, punctStart) {
					i = punctEnd
					continue
				}
			}

			sepEnd := consumeWhitespace(text, j)
			segments = append(segments, Segment{
				Text:        text[segStart:j],
				TrailingSep: text[j:sepEnd],
			})
			i = sepEnd
			segStart = i
			continue
		}

		i += size
	}

	// 处理末尾未带句末标点的剩余文本。
	if segStart < n {
		segText := strings.TrimRightFunc(text[segStart:], unicode.IsSpace)
		sepStart := segStart + len(segText)
		segments = append(segments, Segment{
			Text:        segText,
			TrailingSep: text[sepStart:],
		})
	}

	return segments
}

// Join 将各片段译文与原始 TrailingSep 重组为完整输出文本。
//
// 当原文为 CJK（如中文句号 "。" 后无空格，导致 TrailingSep == ""）且译文为拉丁语系
// （如英文/德文）时，若前一段译文以 ASCII 标点/字母数字结尾且下一段译文以 ASCII
// 字母数字/引号/括号开头，Join 会自动在两句之间补入单个空格 " "，同时保持
// CJK → CJK 拼接不引入多余空格。
func Join(segments []Segment, translated []string) string {
	if len(segments) == 0 {
		return ""
	}
	textAt := func(idx int) string {
		if idx < len(translated) {
			return translated[idx]
		}
		return segments[idx].Text
	}

	var b strings.Builder
	for i, seg := range segments {
		cur := textAt(i)
		b.WriteString(cur)
		if seg.TrailingSep != "" {
			b.WriteString(seg.TrailingSep)
		} else if i+1 < len(segments) {
			next := textAt(i + 1)
			if needsInterSentenceSpace(cur, next) {
				b.WriteByte(' ')
			}
		}
	}
	return b.String()
}

// needsInterSentenceSpace 判断两个 TrailingSep 为空的非空相邻译文段之间是否需要补入空格。
func needsInterSentenceSpace(prev, next string) bool {
	if prev == "" || next == "" {
		return false
	}
	lastR, _ := utf8.DecodeLastRuneInString(prev)
	firstR, _ := utf8.DecodeRuneInString(next)
	return isASCIIJoinEnd(lastR) && isASCIIJoinStart(firstR)
}

func isASCIIJoinEnd(r rune) bool {
	if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
		return true
	}
	switch r {
	case '.', '!', '?', ';', ':', ',', '"', '\'', ')', ']':
		return true
	default:
		return false
	}
}

func isASCIIJoinStart(r rune) bool {
	if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
		return true
	}
	switch r {
	case '"', '\'', '(', '[':
		return true
	default:
		// 兼容德语/法语等带变音符的拉丁首字母（如 Über、Étude），同时对 CJK 返回 false。
		return unicode.Is(unicode.Latin, r)
	}
}

func isInlineSpace(r rune) bool {
	return r != '\n' && r != '\r' && unicode.IsSpace(r)
}

func consumeWhitespace(s string, pos int) int {
	for pos < len(s) {
		r, size := utf8.DecodeRuneInString(s[pos:])
		if !unicode.IsSpace(r) {
			break
		}
		pos += size
	}
	return pos
}

func isCJKSentenceEnd(r rune) bool {
	switch r {
	case '。', '！', '？', '；':
		return true
	default:
		return false
	}
}

func isClosingBracketOrQuote(r rune) bool {
	switch r {
	case '」', '』', '”', '’', '）', '】', '》', '〕', '〉', ')', ']', '"', '\'', '»':
		return true
	default:
		return false
	}
}

func isDecimalContext(text string, dotIdx int) bool {
	if dotIdx <= 0 || dotIdx+1 >= len(text) {
		return false
	}
	prevR, _ := utf8.DecodeLastRuneInString(text[:dotIdx])
	nextR, _ := utf8.DecodeRuneInString(text[dotIdx+1:])
	return unicode.IsDigit(prevR) && unicode.IsDigit(nextR)
}

// isNonBreakingAbbrev 判断 dotIdx 之前的词是否为常见非断句缩写、点分首字母缩写（U.S.、e.g.）
// 或单个大写首字母（如 "J. K. Rowling" 中的 "J."）。
func isNonBreakingAbbrev(text string, segStart, dotIdx int) bool {
	tokStart := dotIdx
	for tokStart > segStart {
		r, size := utf8.DecodeLastRuneInString(text[segStart:tokStart])
		if unicode.IsSpace(r) {
			break
		}
		tokStart -= size
	}
	token := text[tokStart:dotIdx]
	token = strings.TrimLeft(token, "([\"'“‘«（【《")
	if token == "" {
		return false
	}

	lower := strings.ToLower(token)
	if nonBreakingAbbrevs[lower] {
		return true
	}

	// 单个大写拉丁字母缩写，例如 "J." in "J. Smith"
	if len(token) == 1 && token[0] >= 'A' && token[0] <= 'Z' {
		return true
	}

	// 点分缩写，例如 "U.S" (+ '.')、"A.B.C"、"e.g"、"i.e"
	if isDottedAcronym(token) {
		return true
	}

	return false
}

// isDottedAcronym 匹配 "U.S"、"U.S.A"、"e.g"、"i.e" 等点分单字母缩写模式。
func isDottedAcronym(s string) bool {
	if !strings.ContainsRune(s, '.') {
		return false
	}
	parts := strings.Split(s, ".")
	if len(parts) < 2 {
		return false
	}
	for _, p := range parts {
		if len(p) != 1 {
			return false
		}
		c := p[0]
		if !((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
			return false
		}
	}
	return true
}

// matchURLFromTokenStart 检查包含 pos 的当前空白分隔 token 是否以 URL 前缀开头
// （http://、https://、ftp://、www.）；若匹配则返回该 token 的结束字节偏移，否则返回 0。
func matchURLFromTokenStart(text string, segStart, pos int) int {
	tokStart := pos
	for tokStart > segStart {
		r, size := utf8.DecodeLastRuneInString(text[segStart:tokStart])
		if unicode.IsSpace(r) {
			break
		}
		tokStart -= size
	}
	tokPrefix := strings.TrimLeft(text[tokStart:], "([\"'“‘«<（【《")
	lowerPrefix := strings.ToLower(tokPrefix)
	if !strings.HasPrefix(lowerPrefix, "http://") &&
		!strings.HasPrefix(lowerPrefix, "https://") &&
		!strings.HasPrefix(lowerPrefix, "ftp://") &&
		!strings.HasPrefix(lowerPrefix, "www.") {
		return 0
	}
	tokEnd := pos
	for tokEnd < len(text) {
		r, size := utf8.DecodeRuneInString(text[tokEnd:])
		if unicode.IsSpace(r) {
			break
		}
		tokEnd += size
	}
	return tokEnd
}
