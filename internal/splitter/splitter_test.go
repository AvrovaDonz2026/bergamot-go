package splitter

import (
	"reflect"
	"testing"
)

func identityTexts(segs []Segment) []string {
	out := make([]string, len(segs))
	for i, s := range segs {
		out[i] = s.Text
	}
	return out
}

func TestSplitEmptyAndWhitespace(t *testing.T) {
	if got := Split(""); len(got) != 0 {
		t.Fatalf("Split(\"\") = %#v, want empty", got)
	}
	if got := Join(nil, nil); got != "" {
		t.Fatalf("Join(nil, nil) = %q, want \"\"", got)
	}

	ws := "   \n\n\t  "
	segs := Split(ws)
	want := []Segment{{Text: "", TrailingSep: ws}}
	if !reflect.DeepEqual(segs, want) {
		t.Fatalf("Split(%q) = %#v, want %#v", ws, segs, want)
	}
	if joined := Join(segs, identityTexts(segs)); joined != ws {
		t.Fatalf("roundtrip whitespace = %q, want %q", joined, ws)
	}
}

func TestSplitSingleSentence(t *testing.T) {
	input := "Hello, world!"
	segs := Split(input)
	want := []Segment{{Text: "Hello, world!", TrailingSep: ""}}
	if !reflect.DeepEqual(segs, want) {
		t.Fatalf("Split(%q) = %#v, want %#v", input, segs, want)
	}
	if got := Join(segs, []string{"Hallo, Welt!"}); got != "Hallo, Welt!" {
		t.Fatalf("Join = %q, want %q", got, "Hallo, Welt!")
	}
}

func TestSplitLatinAbbreviationsDecimalsURLs(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  []Segment
	}{
		{
			name:  "titles and initials",
			input: "Mr. and Mrs. Smith met Dr. Watson and Prof. J. K. Rowling. They talked for hours!",
			want: []Segment{
				{Text: "Mr. and Mrs. Smith met Dr. Watson and Prof. J. K. Rowling.", TrailingSep: " "},
				{Text: "They talked for hours!", TrailingSep: ""},
			},
		},
		{
			name:  "common abbreviations and countries",
			input: "We visited St. Louis, U.S. vs. London, U.K. for research, e.g. NLP, i.e. translation, etc. It was great.",
			want: []Segment{
				{Text: "We visited St. Louis, U.S. vs. London, U.K. for research, e.g. NLP, i.e. translation, etc. It was great.", TrailingSep: ""},
			},
		},
		{
			name:  "Sr Jr Ms and decimals",
			input: "Ms. Davis and Robert Jr. measured pi as 3.14159 and e as 2.718. Did Sr. agree?",
			want: []Segment{
				{Text: "Ms. Davis and Robert Jr. measured pi as 3.14159 and e as 2.718.", TrailingSep: " "},
				{Text: "Did Sr. agree?", TrailingSep: ""},
			},
		},
		{
			name:  "URLs inside and at end of sentences",
			input: "Visit https://example.com/search?q=go&lang=en.de for docs. See also www.mozilla.org! Thanks.",
			want: []Segment{
				{Text: "Visit https://example.com/search?q=go&lang=en.de for docs.", TrailingSep: " "},
				{Text: "See also www.mozilla.org!", TrailingSep: " "},
				{Text: "Thanks.", TrailingSep: ""},
			},
		},
		{
			name:  "Cyrillic sentences",
			input: "Привет, мир! Как дела? Всё хорошо.",
			want: []Segment{
				{Text: "Привет, мир!", TrailingSep: " "},
				{Text: "Как дела?", TrailingSep: " "},
				{Text: "Всё хорошо.", TrailingSep: ""},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := Split(tc.input)
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("Split(%q):\ngot:  %#v\nwant: %#v", tc.input, got, tc.want)
			}
			if roundtrip := Join(got, identityTexts(got)); roundtrip != tc.input {
				t.Fatalf("roundtrip mismatch:\ngot:  %q\nwant: %q", roundtrip, tc.input)
			}
		})
	}
}

func TestSplitCJKWithClosingQuotesAndBrackets(t *testing.T) {
	input := "今天天气很好！他说：“我们去公园吧。”（我也想去。）真的吗？是的；走吧！「太棒了！」《红楼梦》很有名。"
	got := Split(input)
	want := []Segment{
		{Text: "今天天气很好！", TrailingSep: ""},
		{Text: "他说：“我们去公园吧。”", TrailingSep: ""},
		{Text: "（我也想去。）", TrailingSep: ""},
		{Text: "真的吗？", TrailingSep: ""},
		{Text: "是的；", TrailingSep: ""},
		{Text: "走吧！", TrailingSep: ""},
		{Text: "「太棒了！」", TrailingSep: ""},
		{Text: "《红楼梦》很有名。", TrailingSep: ""},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Split CJK:\ngot:  %#v\nwant: %#v", got, want)
	}
	if roundtrip := Join(got, identityTexts(got)); roundtrip != input {
		t.Fatalf("roundtrip mismatch:\ngot:  %q\nwant: %q", roundtrip, input)
	}
}

func TestSplitMultiParagraphMixedCJKAndEnglish(t *testing.T) {
	input := "Title Line\n\nDr. Chen paid $3.14 in the U.S. Then she checked https://example.org/a.b.\n\n第一句。第二句！\n第三句？"
	got := Split(input)
	want := []Segment{
		{Text: "Title Line", TrailingSep: "\n\n"},
		{Text: "Dr. Chen paid $3.14 in the U.S. Then she checked https://example.org/a.b.", TrailingSep: "\n\n"},
		{Text: "第一句。", TrailingSep: ""},
		{Text: "第二句！", TrailingSep: "\n"},
		{Text: "第三句？", TrailingSep: ""},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Split mixed:\ngot:  %#v\nwant: %#v", got, want)
	}
	if roundtrip := Join(got, identityTexts(got)); roundtrip != input {
		t.Fatalf("roundtrip mismatch:\ngot:  %q\nwant: %q", roundtrip, input)
	}

	translated := []string{
		"Titelzeile",
		"Dr. Chen zahlte $3.14 in den USA. Dann prüfte sie https://example.org/a.b.",
		"Erster Satz.",
		"Zweiter Satz!",
		"Dritter Satz?",
	}
	// CJK 句号/感叹号间原文无空格，译为德文后 Join 应自动补入单个空格，同时保留换行。
	wantJoined := "Titelzeile\n\nDr. Chen zahlte $3.14 in den USA. Dann prüfte sie https://example.org/a.b.\n\nErster Satz. Zweiter Satz!\nDritter Satz?"
	if joined := Join(got, translated); joined != wantJoined {
		t.Fatalf("Join translated:\ngot:  %q\nwant: %q", joined, wantJoined)
	}
}

func TestJoinCJKToLatinAndCJKToCJK(t *testing.T) {
	src := "你好，世界。这是一个引擎。"
	segs := Split(src)
	if len(segs) != 2 || segs[0].TrailingSep != "" || segs[1].TrailingSep != "" {
		t.Fatalf("unexpected Split(%q) = %#v", src, segs)
	}

	// 1. CJK -> 英文：TrailingSep 为空时自动插入单个空格。
	enJoined := Join(segs, []string{"Hello, world.", "This is an engine."})
	if enJoined != "Hello, world. This is an engine." {
		t.Fatalf("CJK->EN Join = %q, want %q", enJoined, "Hello, world. This is an engine.")
	}

	// 2. CJK -> 德文（含引号/括号/数字边界）：同样自动插入单个空格。
	srcMulti := "第一句！第二句（说明）。第三句？"
	segsMulti := Split(srcMulti)
	deJoined := Join(segsMulti, []string{"Erster Satz!", "Zweiter Satz (Hinweis).", `"Dritter Satz?"`})
	wantDe := `Erster Satz! Zweiter Satz (Hinweis). "Dritter Satz?"`
	if deJoined != wantDe {
		t.Fatalf("CJK->DE Join = %q, want %q", deJoined, wantDe)
	}

	// 3. CJK -> CJK（中文 -> 日文 / 中文 -> 中文）：保持无空格紧密拼接。
	jaJoined := Join(segs, []string{"こんにちは、世界。", "これはエンジンです。"})
	if jaJoined != "こんにちは、世界。これはエンジンです。" {
		t.Fatalf("CJK->JA Join = %q, want %q", jaJoined, "こんにちは、世界。これはエンジンです。")
	}

	// 4. 若译文某段为空，不应凭空插入多余空格。
	emptyNext := Join(segs, []string{"Hello, world.", ""})
	if emptyNext != "Hello, world." {
		t.Fatalf("CJK->EN with empty second segment = %q, want %q", emptyNext, "Hello, world.")
	}
}

func TestSplitLeadingAndTrailingWhitespace(t *testing.T) {
	input := "\n  First sentence.  Second sentence.\n\n"
	got := Split(input)
	want := []Segment{
		{Text: "", TrailingSep: "\n  "},
		{Text: "First sentence.", TrailingSep: "  "},
		{Text: "Second sentence.", TrailingSep: "\n\n"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Split leading/trailing:\ngot:  %#v\nwant: %#v", got, want)
	}
	if roundtrip := Join(got, identityTexts(got)); roundtrip != input {
		t.Fatalf("roundtrip mismatch:\ngot:  %q\nwant: %q", roundtrip, input)
	}
}
