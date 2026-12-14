package hub

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestNormalizeLang(t *testing.T) {
	tests := []struct {
		in   string
		want string
	}{
		{"zh", "zh-Hans"},
		{"zh-cn", "zh-Hans"},
		{"zh_cn", "zh-Hans"},
		{"zh-CN", "zh-Hans"},
		{"zh_CN", "zh-Hans"},
		{"zh-hans", "zh-Hans"},
		{"zh-Hans", "zh-Hans"},
		{"zh-tw", "zh-Hant"},
		{"zh-hk", "zh-Hant"},
		{"zh_TW", "zh-Hant"},
		{"zh-hant", "zh-Hant"},
		{"zh-Hant", "zh-Hant"},
		{"EN", "en"},
		{"DE", "de"},
		{"  Fr  ", "fr"},
		{"", ""},
	}
	for _, tc := range tests {
		if got := NormalizeLang(tc.in); got != tc.want {
			t.Errorf("NormalizeLang(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func realModelDataDir(t *testing.T) string {
	t.Helper()
	// From internal/hub, ../../../model_data resolves to /working_dir/c_90fae79fbe925f18/model_data
	// (which is ../model_data from the project root).
	candidates := []string{
		filepath.Clean(filepath.Join("..", "..", "..", "model_data")),
		filepath.Clean(filepath.Join("..", "model_data")),
	}
	for _, c := range candidates {
		if info, err := os.Stat(c); err == nil && info.IsDir() {
			return c
		}
	}
	t.Fatalf("real model_data directory not found in %v", candidates)
	return ""
}

func TestRealModelDataDiscoverAndPivotRoute(t *testing.T) {
	modelsDir := realModelDataDir(t)

	// 1. DiscoverPair(modelsDir, "en", "de") finds ende
	ende, err := DiscoverPair(modelsDir, "en", "de")
	if err != nil {
		t.Fatalf("DiscoverPair(en, de) error: %v", err)
	}
	if ende.Pair != "en-de" {
		t.Errorf("ende.Pair = %q, want %q", ende.Pair, "en-de")
	}
	if filepath.Base(filepath.Dir(ende.ModelPath)) != "ende" {
		t.Errorf("ende.ModelPath = %q, want inside ende/", ende.ModelPath)
	}
	if ende.SrcVocabPath == "" || ende.SrcVocabPath != ende.TrgVocabPath {
		t.Errorf("expected joint vocab for ende, got src=%q trg=%q", ende.SrcVocabPath, ende.TrgVocabPath)
	}
	if ende.ShortlistPath == "" {
		t.Errorf("expected shortlist for ende, got empty")
	}

	// 2. DiscoverPair(modelsDir, "zh", "en") normalizes zh -> zh-Hans and finds zh-Hans-en
	zhen, err := DiscoverPair(modelsDir, "zh", "en")
	if err != nil {
		t.Fatalf("DiscoverPair(zh, en) error: %v", err)
	}
	if zhen.Pair != "zh-Hans-en" {
		t.Errorf("zhen.Pair = %q, want %q", zhen.Pair, "zh-Hans-en")
	}
	if filepath.Base(filepath.Dir(zhen.ModelPath)) != "zh-Hans-en" {
		t.Errorf("zhen.ModelPath = %q, want inside zh-Hans-en/", zhen.ModelPath)
	}
	if zhen.SrcVocabPath == "" || zhen.SrcVocabPath != zhen.TrgVocabPath {
		t.Errorf("expected joint vocab for zh-Hans-en, got src=%q trg=%q", zhen.SrcVocabPath, zhen.TrgVocabPath)
	}
	if zhen.ShortlistPath == "" {
		t.Errorf("expected shortlist for zh-Hans-en, got empty")
	}

	// 3. ResolveRoute(modelsDir, "zh", "de") returns 2-hop pivot route [zh-Hans-en, ende]
	route, err := ResolveRoute(modelsDir, "zh", "de")
	if err != nil {
		t.Fatalf("ResolveRoute(zh, de) error: %v", err)
	}
	if len(route) != 2 {
		t.Fatalf("ResolveRoute(zh, de) returned %d hops, want 2: %#v", len(route), route)
	}
	if route[0].Pair != "zh-Hans-en" || filepath.Base(filepath.Dir(route[0].ModelPath)) != "zh-Hans-en" {
		t.Errorf("hop 0 = %#v, want zh-Hans-en", route[0])
	}
	if route[1].Pair != "en-de" || filepath.Base(filepath.Dir(route[1].ModelPath)) != "ende" {
		t.Errorf("hop 1 = %#v, want en-de (in ende/)", route[1])
	}

	// 4. Direct ResolveRoute(modelsDir, "EN", "DE") returns 1-hop route
	directRoute, err := ResolveRoute(modelsDir, "EN", "DE")
	if err != nil {
		t.Fatalf("ResolveRoute(EN, DE) error: %v", err)
	}
	if len(directRoute) != 1 || directRoute[0].Pair != "en-de" {
		t.Fatalf("ResolveRoute(EN, DE) = %#v, want single en-de hop", directRoute)
	}

	// 5. ListLocalPairs finds both ende (en-de) and zh-Hans-en
	pairs, err := ListLocalPairs(modelsDir)
	if err != nil {
		t.Fatalf("ListLocalPairs error: %v", err)
	}
	if len(pairs) < 2 {
		t.Fatalf("ListLocalPairs returned %d pairs, want >= 2", len(pairs))
	}
	found := map[string]bool{}
	for _, p := range pairs {
		found[p.Pair] = true
	}
	if !found["en-de"] || !found["zh-Hans-en"] {
		t.Errorf("ListLocalPairs missing expected pairs; found=%v", found)
	}
}

func TestDiscoverPairSplitVocabAndOptionalShortlist(t *testing.T) {
	tmp := t.TempDir()
	pairDir := filepath.Join(tmp, "en-ja")
	if err := os.MkdirAll(pairDir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"model.enja.intgemm.alphas.bin",
		"srcvocab.enja.spm",
		"trgvocab.enja.spm",
	} {
		if err := os.WriteFile(filepath.Join(pairDir, name), []byte("stub"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	pf, err := DiscoverPair(tmp, "en", "ja")
	if err != nil {
		t.Fatalf("DiscoverPair(en, ja) error: %v", err)
	}
	if pf.SrcVocabPath == pf.TrgVocabPath {
		t.Errorf("expected distinct split vocabs, got %q", pf.SrcVocabPath)
	}
	if !strings.HasSuffix(pf.SrcVocabPath, "srcvocab.enja.spm") || !strings.HasSuffix(pf.TrgVocabPath, "trgvocab.enja.spm") {
		t.Errorf("unexpected vocab paths: src=%q trg=%q", pf.SrcVocabPath, pf.TrgVocabPath)
	}
	if pf.ShortlistPath != "" {
		t.Errorf("expected empty ShortlistPath when lex*.bin absent, got %q", pf.ShortlistPath)
	}

	// Missing route should error cleanly.
	if _, err := ResolveRoute(tmp, "ja", "de"); err == nil {
		t.Errorf("expected error for missing route ja->de, got nil")
	}
	if _, err := ResolveRoute(tmp, "en", "en"); err == nil {
		t.Errorf("expected error for identical src/tgt en->en, got nil")
	}
}

func gzipBytes(t *testing.T, data []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	if _, err := gz.Write(data); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestDownloadPairWithMockHuggingFace(t *testing.T) {
	modelPayload := []byte("FAKE_MARIAN_MODEL_BYTES")
	srcVocabPayload := []byte("FAKE_SRC_VOCAB")
	trgVocabPayload := []byte("FAKE_TRG_VOCAB")
	lexPayload := []byte("FAKE_LEX_SHORTLIST")

	files := map[string][]byte{
		"/serzhserg98/marian-mt-int8/resolve/main/en-ja/model.enja.intgemm.alphas.bin.gz": gzipBytes(t, modelPayload),
		"/serzhserg98/marian-mt-int8/resolve/main/en-ja/srcvocab.enja.spm.gz":             gzipBytes(t, srcVocabPayload),
		"/serzhserg98/marian-mt-int8/resolve/main/en-ja/trgvocab.enja.spm.gz":             gzipBytes(t, trgVocabPayload),
		"/serzhserg98/marian-mt-int8/resolve/main/en-ja/lex.50.50.enja.s2t.bin.gz":        gzipBytes(t, lexPayload),
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") == "" {
			t.Errorf("missing User-Agent header on request %s", r.URL.Path)
		}
		if r.URL.Path == "/api/models/serzhserg98/marian-mt-int8/tree/main/en-ja" {
			entries := []hfTreeEntry{
				{Type: "file", Path: "en-ja/model.enja.intgemm.alphas.bin.gz"},
				{Type: "file", Path: "en-ja/srcvocab.enja.spm.gz"},
				{Type: "file", Path: "en-ja/trgvocab.enja.spm.gz"},
				{Type: "file", Path: "en-ja/lex.50.50.enja.s2t.bin.gz"},
				{Type: "file", Path: "en-ja/README.md"},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(entries)
			return
		}
		if body, ok := files[r.URL.Path]; ok {
			_, _ = w.Write(body)
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	origAPI, origResolve, origClient := hfAPIBaseURL, hfResolveURL, httpClient
	hfAPIBaseURL = srv.URL + "/api/models"
	hfResolveURL = srv.URL
	httpClient = srv.Client()
	defer func() {
		hfAPIBaseURL, hfResolveURL, httpClient = origAPI, origResolve, origClient
	}()

	tmp := t.TempDir()
	pf, err := DownloadPair(tmp, "EN", "JA")
	if err != nil {
		t.Fatalf("DownloadPair(EN, JA) error: %v", err)
	}
	if pf.Pair != "en-ja" {
		t.Errorf("pf.Pair = %q, want en-ja", pf.Pair)
	}

	gotModel, err := os.ReadFile(pf.ModelPath)
	if err != nil || !bytes.Equal(gotModel, modelPayload) {
		t.Errorf("model file mismatch: err=%v got=%q", err, gotModel)
	}
	gotSrc, err := os.ReadFile(pf.SrcVocabPath)
	if err != nil || !bytes.Equal(gotSrc, srcVocabPayload) {
		t.Errorf("srcvocab file mismatch: err=%v got=%q", err, gotSrc)
	}
	gotTrg, err := os.ReadFile(pf.TrgVocabPath)
	if err != nil || !bytes.Equal(gotTrg, trgVocabPayload) {
		t.Errorf("trgvocab file mismatch: err=%v got=%q", err, gotTrg)
	}
	gotLex, err := os.ReadFile(pf.ShortlistPath)
	if err != nil || !bytes.Equal(gotLex, lexPayload) {
		t.Errorf("shortlist file mismatch: err=%v got=%q", err, gotLex)
	}
}
