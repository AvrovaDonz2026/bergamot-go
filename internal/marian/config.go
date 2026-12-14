package marian

import (
	"bytes"
	"strconv"
	"strings"
)

// Config 保存从模型内嵌张量 special:model.yml 中解析出的 Transformer + SSRU 架构超参数。
type Config struct {
	EncDepth          int    // 编码器层数 (enc-depth)
	DecDepth          int    // 解码器层数 (dec-depth)
	DimEmb            int    // 词向量与隐藏层维度 (dim-emb)
	DimFFN            int    // FFN 中间层维度 (transformer-dim-ffn)
	Heads             int    // 多头注意力头数 (transformer-heads)
	VocabSize         int    // 词表大小回退值（来自 dim-vocabs 首项，实际以嵌入矩阵行数为准）
	DecCell           string // 解码器循环/自注意力单元类型，如 "ssru"
	FFNActivation     string // FFN 激活函数，如 "relu" 或 "swish"
	Postprocess       string // 子层后处理策略，如 "dan" (dropout-add-norm)
	TiedEmbeddingsAll bool   // 是否全模型共享单一 Wemb (tied-embeddings-all)
	OutputOmitBias    bool   // 输出投影是否省略偏置项 (output-omit-bias)
}

// parseConfig 零依赖解析 Marian special:model.yml 中的关键标量与列表项（兼容缩进列表与流式数组 [a, b]）。
func parseConfig(raw []byte) (Config, error) {
	var cfg Config
	cleaned := bytes.TrimRight(raw, "\x00")
	lines := strings.Split(string(cleaned), "\n")

	var currentListKey string
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}

		// 处理 YAML 缩进列表项（例如 dim-vocabs 下的 "  - 32000"）。
		if strings.HasPrefix(trimmed, "- ") {
			val := unquoteYAML(strings.TrimSpace(strings.TrimPrefix(trimmed, "- ")))
			if currentListKey == "dim-vocabs" && cfg.VocabSize == 0 {
				if n, err := strconv.Atoi(val); err == nil {
					cfg.VocabSize = n
				}
			}
			continue
		}

		colonIdx := strings.IndexByte(trimmed, ':')
		if colonIdx < 0 {
			continue
		}

		key := strings.TrimSpace(trimmed[:colonIdx])
		val := strings.TrimSpace(trimmed[colonIdx+1:])

		if val == "" {
			currentListKey = key
			continue
		}
		currentListKey = ""

		// 去除未加引号值的行尾注释。
		if !strings.HasPrefix(val, "\"") && !strings.HasPrefix(val, "'") {
			if hashIdx := strings.IndexByte(val, '#'); hashIdx >= 0 {
				val = strings.TrimSpace(val[:hashIdx])
			}
		}
		val = unquoteYAML(val)

		switch key {
		case "enc-depth":
			if n, err := strconv.Atoi(val); err == nil {
				cfg.EncDepth = n
			}
		case "dec-depth":
			if n, err := strconv.Atoi(val); err == nil {
				cfg.DecDepth = n
			}
		case "dim-emb":
			if n, err := strconv.Atoi(val); err == nil {
				cfg.DimEmb = n
			}
		case "transformer-dim-ffn":
			if n, err := strconv.Atoi(val); err == nil {
				cfg.DimFFN = n
			}
		case "transformer-heads":
			if n, err := strconv.Atoi(val); err == nil {
				cfg.Heads = n
			}
		case "dim-vocabs":
			// 兼容行内流式数组写法，例如 "[32000, 32000]"。
			inner := strings.TrimSpace(strings.Trim(val, "[]"))
			if inner != "" {
				parts := strings.Split(inner, ",")
				if n, err := strconv.Atoi(strings.TrimSpace(parts[0])); err == nil {
					cfg.VocabSize = n
				}
			}
		case "dec-cell":
			cfg.DecCell = val
		case "transformer-ffn-activation":
			cfg.FFNActivation = val
		case "transformer-postprocess":
			cfg.Postprocess = val
		case "tied-embeddings-all":
			if b, err := strconv.ParseBool(val); err == nil {
				cfg.TiedEmbeddingsAll = b
			}
		case "output-omit-bias":
			if b, err := strconv.ParseBool(val); err == nil {
				cfg.OutputOmitBias = b
			}
		}
	}

	return cfg, nil
}

func unquoteYAML(s string) string {
	if len(s) >= 2 {
		if (s[0] == '"' && s[len(s)-1] == '"') || (s[0] == '\'' && s[len(s)-1] == '\'') {
			return s[1 : len(s)-1]
		}
	}
	return s
}
