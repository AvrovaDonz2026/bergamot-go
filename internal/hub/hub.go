// Package hub 负责多语言翻译模型的语言代码归一化、本地目录发现、
// 两跳英语 Pivot 路由解析，以及纯 Go（net/http + compress/gzip）模型下载与原子落盘。
//
// 本包所有导出函数均无可变共享状态（测试期覆盖的包级 HTTP hook 除外），
// 并发下载的互斥同步由上层 engine.Engine.loadMu 统一协调。
package hub

import (
	"compress/gzip"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// PairFiles 保存单个翻译语种对在本地磁盘上发现的模型、词表与 Shortlist 路径。
type PairFiles struct {
	Pair          string // 规范语种对名称，例如 "en-de"、"zh-Hans-en"
	ModelPath     string // Marian v1 二进制权重文件（model*.bin）
	SrcVocabPath  string // 源端 SentencePiece 词表（srcvocab*.spm 或联合 vocab*.spm）
	TrgVocabPath  string // 目标端 SentencePiece 词表（联合词表时与 SrcVocabPath 相同）
	ShortlistPath string // 可选词表裁剪文件（lex*.bin），不存在时为空字符串
}

const (
	defaultHFRepo    = "serzhserg98/marian-mt-int8"
	defaultHFAPIBase = "https://huggingface.co/api/models"
	defaultHFResolve = "https://huggingface.co"
	defaultUserAgent = "Mozilla/5.0 (compatible; bergamot-go/1.0; +https://huggingface.co/serzhserg98/marian-mt-int8)"
)

// 包级测试 hook：仅在单元测试中替换，用于对接本地 httptest.Server。
var (
	hfAPIBaseURL = defaultHFAPIBase
	hfResolveURL = defaultHFResolve
	hfRepo       = defaultHFRepo
	httpClient   = http.DefaultClient
)

// NormalizeLang 将常见语言代码别名归一化为 Firefox/Bergamot 规范形式：
//   - "zh" / "zh-cn" / "zh_cn" / "zh-hans" / "zh-sg" -> "zh-Hans"
//   - "zh-tw" / "zh-hk" / "zh-hant" / "zh-mo"        -> "zh-Hant"
//   - 其余代码去除首尾空白并转为小写（如 "EN" -> "en"、"DE" -> "de"）。
func NormalizeLang(lang string) string {
	s := strings.TrimSpace(lang)
	if s == "" {
		return ""
	}
	canonical := strings.ToLower(strings.ReplaceAll(s, "_", "-"))
	switch canonical {
	case "zh", "zh-cn", "zh-hans", "zh-sg":
		return "zh-Hans"
	case "zh-tw", "zh-hk", "zh-hant", "zh-mo":
		return "zh-Hant"
	default:
		return strings.ToLower(s)
	}
}

// DiscoverPair 在 modelsDir 中查找匹配 "<src>-<tgt>" 或 "<src><tgt>" 的模型子目录
// （例如 "en-de"、"ende"、"zh-Hans-en"、"zhen"），并解析其中的：
//   - model*.bin（必需）
//   - srcvocab*.spm + trgvocab*.spm 或联合 vocab*.spm（必需）
//   - lex*.bin（可选）
func DiscoverPair(modelsDir, src, tgt string) (*PairFiles, error) {
	normSrc := NormalizeLang(src)
	normTgt := NormalizeLang(tgt)
	if normSrc == "" || normTgt == "" {
		return nil, fmt.Errorf("hub: invalid language pair %q -> %q", src, tgt)
	}

	canonicalPair := normSrc + "-" + normTgt
	candidates := candidateDirNames(normSrc, normTgt)

	// 1. 优先按候选目录名直接精确探测。
	for _, name := range candidates {
		dir := filepath.Join(modelsDir, name)
		info, err := os.Stat(dir)
		if err == nil && info.IsDir() {
			pf, err := inspectPairDir(dir, canonicalPair)
			if err == nil {
				return pf, nil
			}
			return nil, fmt.Errorf("hub: found directory %q for %s, but invalid model files: %w", dir, canonicalPair, err)
		}
	}

	// 2. 回退到大小写不敏感扫描，兼容大小写敏感文件系统上的非规范目录名。
	entries, err := os.ReadDir(modelsDir)
	if err != nil {
		return nil, fmt.Errorf("hub: read models dir %q: %w", modelsDir, err)
	}
	lowerCandidates := make(map[string]bool, len(candidates))
	for _, c := range candidates {
		lowerCandidates[strings.ToLower(c)] = true
	}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		if lowerCandidates[strings.ToLower(entry.Name())] {
			dir := filepath.Join(modelsDir, entry.Name())
			pf, err := inspectPairDir(dir, canonicalPair)
			if err == nil {
				return pf, nil
			}
			return nil, fmt.Errorf("hub: found directory %q for %s, but invalid model files: %w", dir, canonicalPair, err)
		}
	}

	return nil, fmt.Errorf("hub: model pair %s not found in %q", canonicalPair, modelsDir)
}

func candidateDirNames(normSrc, normTgt string) []string {
	seen := make(map[string]bool)
	var out []string
	add := func(s string) {
		if s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	add(normSrc + "-" + normTgt)
	add(normSrc + normTgt)

	// 同时兼容简写目录名（如 zh-Hans -> zh 对应的 "zhen"/"enzh"）。
	shortSrc := shortLangCode(normSrc)
	shortTgt := shortLangCode(normTgt)
	if shortSrc != normSrc || shortTgt != normTgt {
		add(shortSrc + "-" + shortTgt)
		add(shortSrc + shortTgt)
	}
	return out
}

func shortLangCode(norm string) string {
	if idx := strings.IndexByte(norm, '-'); idx > 0 {
		return norm[:idx]
	}
	return norm
}

func inspectPairDir(dir, pairName string) (*PairFiles, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}

	var names []string
	for _, e := range entries {
		if !e.IsDir() {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)

	var modelPath, srcVocab, trgVocab, jointVocab, shortlist string
	for _, name := range names {
		lower := strings.ToLower(name)
		full := filepath.Join(dir, name)
		switch {
		case strings.HasPrefix(lower, "model") && strings.HasSuffix(lower, ".bin"):
			if modelPath == "" {
				modelPath = full
			}
		case strings.HasPrefix(lower, "srcvocab") && strings.HasSuffix(lower, ".spm"):
			if srcVocab == "" {
				srcVocab = full
			}
		case strings.HasPrefix(lower, "trgvocab") && strings.HasSuffix(lower, ".spm"):
			if trgVocab == "" {
				trgVocab = full
			}
		case strings.HasPrefix(lower, "vocab") && strings.HasSuffix(lower, ".spm"):
			if jointVocab == "" {
				jointVocab = full
			}
		case strings.HasPrefix(lower, "lex") && strings.HasSuffix(lower, ".bin"):
			if shortlist == "" {
				shortlist = full
			}
		}
	}

	if modelPath == "" {
		return nil, errors.New("missing model*.bin")
	}

	if srcVocab != "" && trgVocab != "" {
		// 分离词表模式（例如 zh-Hans-en / ja-en）。
	} else if jointVocab != "" {
		srcVocab = jointVocab
		trgVocab = jointVocab
	} else {
		return nil, errors.New("missing vocab*.spm (or srcvocab*.spm + trgvocab*.spm)")
	}

	return &PairFiles{
		Pair:          pairName,
		ModelPath:     modelPath,
		SrcVocabPath:  srcVocab,
		TrgVocabPath:  trgVocab,
		ShortlistPath: shortlist,
	}, nil
}

// ResolveRoute 解析从 src 到 tgt 的本地翻译路由：
//   - 若本地存在直连模型（src -> tgt），返回长度为 1 的切片；
//   - 否则若 src != "en" && tgt != "en" 且两跳英语 Pivot 模型（src -> en 与 en -> tgt）均存在，
//     返回长度为 2 的切片 [src->en, en->tgt]；
//   - 否则返回错误。
func ResolveRoute(modelsDir, src, tgt string) ([]*PairFiles, error) {
	normSrc := NormalizeLang(src)
	normTgt := NormalizeLang(tgt)
	if normSrc == "" || normTgt == "" {
		return nil, fmt.Errorf("hub: invalid language pair %q -> %q", src, tgt)
	}
	if normSrc == normTgt {
		return nil, fmt.Errorf("hub: source and target languages are identical (%q)", normSrc)
	}

	if direct, err := DiscoverPair(modelsDir, normSrc, normTgt); err == nil {
		return []*PairFiles{direct}, nil
	}

	if normSrc != "en" && normTgt != "en" {
		leg1, err1 := DiscoverPair(modelsDir, normSrc, "en")
		leg2, err2 := DiscoverPair(modelsDir, "en", normTgt)
		if err1 == nil && err2 == nil {
			return []*PairFiles{leg1, leg2}, nil
		}
		return nil, fmt.Errorf("hub: no direct model %s-%s and pivot route incomplete (leg1 %s-en: %v; leg2 en-%s: %v)",
			normSrc, normTgt, normSrc, err1, normTgt, err2)
	}

	return nil, fmt.Errorf("hub: model pair %s-%s not found in %q", normSrc, normTgt, modelsDir)
}

type hfTreeEntry struct {
	Type string `json:"type"`
	Path string `json:"path"`
}

// DownloadPair 通过纯 Go net/http 与 compress/gzip 从 HuggingFace 镜像仓库
// （默认 serzhserg98/marian-mt-int8）拉取并解压指定语种对到 modelsDir/<src>-<tgt>。
// 每个文件先写入 .tmp 临时文件再原子 Rename，避免下载中断留下损坏文件。
func DownloadPair(modelsDir, src, tgt string) (*PairFiles, error) {
	normSrc := NormalizeLang(src)
	normTgt := NormalizeLang(tgt)
	if normSrc == "" || normTgt == "" {
		return nil, fmt.Errorf("hub: invalid language pair %q -> %q", src, tgt)
	}

	pair := normSrc + "-" + normTgt
	treeURL := fmt.Sprintf("%s/%s/tree/main/%s", strings.TrimRight(hfAPIBaseURL, "/"), hfRepo, pair)

	req, err := http.NewRequest(http.MethodGet, treeURL, nil)
	if err != nil {
		return nil, fmt.Errorf("hub: build tree request: %w", err)
	}
	req.Header.Set("User-Agent", defaultUserAgent)

	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("hub: list HuggingFace files for %s: %w", pair, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("hub: HuggingFace tree API for %s returned HTTP %d", pair, resp.StatusCode)
	}

	var entries []hfTreeEntry
	if err := json.NewDecoder(resp.Body).Decode(&entries); err != nil {
		return nil, fmt.Errorf("hub: decode HuggingFace tree JSON for %s: %w", pair, err)
	}

	var toDownload []string
	for _, e := range entries {
		if e.Type != "file" {
			continue
		}
		base := filepath.Base(e.Path)
		if isRelevantModelFile(base) {
			toDownload = append(toDownload, e.Path)
		}
	}
	if len(toDownload) == 0 {
		return nil, fmt.Errorf("hub: no downloadable model files found on HuggingFace for %s", pair)
	}

	destDir := filepath.Join(modelsDir, pair)
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return nil, fmt.Errorf("hub: create destination directory %q: %w", destDir, err)
	}

	for _, relPath := range toDownload {
		fileURL := fmt.Sprintf("%s/%s/resolve/main/%s", strings.TrimRight(hfResolveURL, "/"), hfRepo, relPath)
		base := filepath.Base(relPath)
		isGzip := strings.HasSuffix(strings.ToLower(base), ".gz")
		outName := base
		if isGzip {
			outName = base[:len(base)-3]
		}
		outPath := filepath.Join(destDir, outName)
		if err := downloadAndExtractFile(fileURL, outPath, isGzip); err != nil {
			return nil, fmt.Errorf("hub: download %s: %w", relPath, err)
		}
	}

	return inspectPairDir(destDir, pair)
}

func isRelevantModelFile(base string) bool {
	lower := strings.ToLower(base)
	lower = strings.TrimSuffix(lower, ".gz")
	switch {
	case strings.HasPrefix(lower, "model") && strings.HasSuffix(lower, ".bin"):
		return true
	case strings.HasPrefix(lower, "srcvocab") && strings.HasSuffix(lower, ".spm"):
		return true
	case strings.HasPrefix(lower, "trgvocab") && strings.HasSuffix(lower, ".spm"):
		return true
	case strings.HasPrefix(lower, "vocab") && strings.HasSuffix(lower, ".spm"):
		return true
	case strings.HasPrefix(lower, "lex") && strings.HasSuffix(lower, ".bin"):
		return true
	default:
		return false
	}
}

func downloadAndExtractFile(url, outPath string, isGzip bool) error {
	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", defaultUserAgent)

	resp, err := httpClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %d for %s", resp.StatusCode, url)
	}

	var reader io.Reader = resp.Body
	if isGzip {
		gz, err := gzip.NewReader(resp.Body)
		if err != nil {
			return fmt.Errorf("gzip reader: %w", err)
		}
		defer gz.Close()
		reader = gz
	}

	// 先落盘到 .tmp 临时文件再 Rename，确保目标文件对并发读者始终原子可见。
	tmpPath := outPath + ".tmp"
	f, err := os.Create(tmpPath)
	if err != nil {
		return err
	}
	if _, err := io.Copy(f, reader); err != nil {
		f.Close()
		os.Remove(tmpPath)
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(tmpPath)
		return err
	}
	return os.Rename(tmpPath, outPath)
}

// ListLocalPairs 扫描 modelsDir 下所有包含完整模型与词表文件的子目录，
// 按语种对名称字典序返回可用 PairFiles 列表（用于 /health 接口展示）。
func ListLocalPairs(modelsDir string) ([]*PairFiles, error) {
	entries, err := os.ReadDir(modelsDir)
	if err != nil {
		return nil, fmt.Errorf("hub: read models dir %q: %w", modelsDir, err)
	}

	var pairs []*PairFiles
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		dir := filepath.Join(modelsDir, entry.Name())
		pairName := inferPairNameFromDir(entry.Name())
		pf, err := inspectPairDir(dir, pairName)
		if err != nil {
			continue
		}
		pairs = append(pairs, pf)
	}

	sort.Slice(pairs, func(i, j int) bool {
		return pairs[i].Pair < pairs[j].Pair
	})
	return pairs, nil
}

func inferPairNameFromDir(dirName string) string {
	if strings.ContainsRune(dirName, '-') {
		return dirName
	}
	if len(dirName) == 4 && isAllASCIILetters(dirName) {
		return strings.ToLower(dirName[:2]) + "-" + strings.ToLower(dirName[2:])
	}
	return dirName
}

func isAllASCIILetters(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
			return false
		}
	}
	return true
}
