package spm

import (
	"strings"
	"testing"

	"github.com/AvrovaDonz2026/bergamot-go/internal/testmodel"
)

func TestLoadAndRoundTripRealVocab(t *testing.T) {
	testVocabPath := testmodel.Path(t, "ende/vocab.ende.spm")
	tok, err := Load(testVocabPath)
	if err != nil {
		t.Fatalf("Load(%q) failed: %v", testVocabPath, err)
	}

	if got := tok.VocabSize(); got != 32000 {
		t.Errorf("VocabSize() = %d, want 32000", got)
	}
	if got := tok.EOSID(); got != 0 {
		t.Errorf("EOSID() = %d, want 0", got)
	}
	if got := tok.UNKID(); got != 1 {
		t.Errorf("UNKID() = %d, want 1", got)
	}
	if got := tok.BOSID(); got != -1 {
		t.Errorf("BOSID() = %d, want -1", got)
	}
	if got := tok.PADID(); got != -1 {
		t.Errorf("PADID() = %d, want -1", got)
	}

	t.Logf("vocab.ende.spm: VocabSize=%d EOSID=%d UNKID=%d BOSID=%d PADID=%d normalizer=%q nmtNFKC=%v addDummyPrefix=%v removeExtraWhitespaces=%v byteFallback=%v",
		tok.VocabSize(), tok.EOSID(), tok.UNKID(), tok.BOSID(), tok.PADID(),
		tok.normalizerName, tok.nmtNFKC, tok.addDummyPrefix, tok.removeExtraWhitespaces, tok.hasByteFallback)

	cases := []struct {
		name string
		in   string
		want string
	}{
		{"simple_en", "Hello, world!", "Hello, world!"},
		{"sentence_en", "The quick brown fox jumps over the lazy dog.", "The quick brown fox jumps over the lazy dog."},
		{"german_umlauts", "Grüße aus München! Straße, Öl, Überlegung.", "Grüße aus München! Straße, Öl, Überlegung."},
		{"extra_spaces", "  Hello   from   Firefox  Translations!  ", "Hello from Firefox Translations!"},
		{"byte_fallback_cjk", "Hello 世界!", "Hello 世界!"},
		{"empty", "", ""},
		{"whitespace_only", "   \t\n  ", ""},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ids := tok.Encode(tc.in)
			// Verify EOS is NOT appended by Encode
			for _, id := range ids {
				if id == tok.EOSID() {
					t.Errorf("Encode(%q) unexpectedly contained EOSID %d", tc.in, tok.EOSID())
				}
			}
			got := tok.Decode(ids)
			if got != tc.want {
				t.Errorf("Decode(Encode(%q)) = %q, want %q (ids=%v)", tc.in, got, tc.want, ids)
			}
			// Verify Decode strips EOS if appended
			withEOS := append(append([]int32{}, ids...), tok.EOSID())
			if gotEOS := tok.Decode(withEOS); gotEOS != tc.want {
				t.Errorf("Decode(ids+EOS) = %q, want %q", gotEOS, tc.want)
			}
			pieces := make([]string, len(ids))
			for i, id := range ids {
				pieces[i] = tok.Piece(id)
			}
			t.Logf("%s: ids=%v pieces=%q", tc.name, ids, pieces)
		})
	}
}

func TestNMTNFKCFullwidthChinesePunctuation(t *testing.T) {
	testZhVocabPath := testmodel.Path(t, "zh-Hans-en/vocab.zhen.spm")
	tok, err := Load(testZhVocabPath)
	if err != nil {
		t.Fatalf("Load(%q) failed: %v", testZhVocabPath, err)
	}
	if !tok.nmtNFKC {
		t.Fatalf("expected nmtNFKC=true for %q (normalizerName=%q)", testZhVocabPath, tok.normalizerName)
	}

	// 验证 "你好，世界！" 经 nmt_nfkc 归一化后不再产生 byte-fallback (<0xEF><0xBC>...)。
	ids := tok.Encode("你好，世界！")
	pieces := make([]string, len(ids))
	for i, id := range ids {
		pieces[i] = tok.Piece(id)
		if strings.HasPrefix(pieces[i], "<0x") {
			t.Errorf("unexpected byte-fallback piece %q in Encode(\"你好，世界！\"): pieces=%q", pieces[i], pieces)
		}
	}
	got := tok.Decode(ids)
	if got != "你好,世界!" {
		t.Errorf("Decode(Encode(\"你好，世界！\")) = %q, want %q (pieces=%q)", got, "你好,世界!", pieces)
	}
	t.Logf("你好，世界！ -> ids=%v pieces=%q decode=%q", ids, pieces, got)

	// 验证句号 "。"、顿号 "、" 保持不变，全角空格 U+3000 归一化为空格，全角括号/问号/数字转半角。
	gotPreserved := tok.Decode(tok.Encode("一、二、三。　测试（２０２６）？"))
	wantPreserved := "一、二、三。 测试(2026)?"
	if gotPreserved != wantPreserved {
		t.Errorf("got %q, want %q", gotPreserved, wantPreserved)
	}
}
