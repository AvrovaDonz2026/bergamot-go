package model

import (
	"math"

	"bergamot-go/internal/kernels"
	"bergamot-go/internal/shortlist"
	"bergamot-go/internal/spm"
)

// TranslateOptions 配置自回归解码行为。
type TranslateOptions struct {
	BeamSize        int     // 集束宽度：1 为贪心解码（默认），>1 启用批处理 beam search
	MaxLengthFactor float64 // 目标句最大长度倍率：ceil(srcLen * MaxLengthFactor) + 5（默认 3.0）
	MaxLength       int     // 目标 token 硬上限（默认 512）
	LengthPenalty   float64 // 长度归一化指数 alpha：score / (len+1)^alpha（默认 1.0）
	UseShortlist    bool    // 是否启用 lexical shortlist 缩小输出词表投影规模
}

// DefaultTranslateOptions 返回适合低延迟贪心翻译的默认配置。
func DefaultTranslateOptions() TranslateOptions {
	return TranslateOptions{
		BeamSize:        1,
		MaxLengthFactor: 3.0,
		MaxLength:       512,
		LengthPenalty:   1.0,
		UseShortlist:    true,
	}
}

// TranslateResult 封装翻译译文、源/目标 token ID 序列及对数概率得分。
type TranslateResult struct {
	Text      string
	SrcTokens []int32
	DstTokens []int32
	Score     float64
}

// Translator 组合 Model、源/目标 SentencePiece 分词器与可选的 lexical Shortlist。
// 内部全部权重与词表只读，可安全地被多个 worker goroutine 并发调用。
type Translator struct {
	Model        *Model
	Tokenizer    *spm.Tokenizer // SrcTokenizer 别名，保持向后兼容
	SrcTokenizer *spm.Tokenizer
	TrgTokenizer *spm.Tokenizer
	Shortlist    *shortlist.Shortlist
}

// NewTranslatorSplit 使用独立的源语与目标语 SentencePiece 分词器创建 Translator。
func NewTranslatorSplit(m *Model, srcTok, trgTok *spm.Tokenizer, sl *shortlist.Shortlist) *Translator {
	return &Translator{
		Model:        m,
		Tokenizer:    srcTok,
		SrcTokenizer: srcTok,
		TrgTokenizer: trgTok,
		Shortlist:    sl,
	}
}

// NewTranslator 使用共享的联合 SentencePiece 分词器创建 Translator。
func NewTranslator(m *Model, tok *spm.Tokenizer, sl *shortlist.Shortlist) *Translator {
	return NewTranslatorSplit(m, tok, tok, sl)
}

// Translate 执行端到端翻译：分词 -> 编码 -> 预计算 K/V -> 贪心或批处理 Beam 解码 -> 反分词。
// 每次调用从 Model 的 sync.Pool 借用独立 Workspace，保证并发安全且无堆分配抖动。
func (tr *Translator) Translate(text string, opts TranslateOptions) TranslateResult {
	if opts.BeamSize <= 0 {
		opts.BeamSize = 1
	}
	if opts.MaxLengthFactor <= 0 {
		opts.MaxLengthFactor = 3.0
	}
	if opts.MaxLength <= 0 {
		opts.MaxLength = 512
	}
	if opts.LengthPenalty <= 0 {
		opts.LengthPenalty = 1.0
	}

	srcTok := tr.SrcTokenizer
	if srcTok == nil {
		srcTok = tr.Tokenizer
	}
	trgTok := tr.TrgTokenizer
	if trgTok == nil {
		trgTok = tr.Tokenizer
	}

	srcEOS := srcTok.EOSID()
	trgEOS := trgTok.EOSID()

	srcTokens := srcTok.Encode(text)
	if len(srcTokens) == 0 {
		return TranslateResult{}
	}
	// Marian 模型要求源序列末尾必须包含 EOS token。
	if srcTokens[len(srcTokens)-1] != srcEOS {
		srcTokens = append(srcTokens, srcEOS)
	}

	var activeIdx []int32
	if opts.UseShortlist && tr.Shortlist != nil {
		activeIdx = tr.Shortlist.Filter(srcTokens)
		if len(activeIdx) > 0 && !containsInt32(activeIdx, trgEOS) {
			activeIdx = append(activeIdx, trgEOS)
		}
	}

	maxSteps := int(math.Ceil(float64(len(srcTokens))*opts.MaxLengthFactor)) + 5
	if maxSteps < 32 {
		maxSteps = 32
	}
	if maxSteps > opts.MaxLength {
		maxSteps = opts.MaxLength
	}

	ws := tr.Model.AcquireWorkspace()
	defer tr.Model.ReleaseWorkspace(ws)

	encOut := tr.Model.encodeWithWorkspace(srcTokens, ws)
	cache := tr.Model.prepareEncoderCacheWithWorkspace(encOut, len(srcTokens), ws)

	var dstTokens []int32
	var score float64
	if opts.BeamSize == 1 {
		dstTokens, score = tr.Model.decodeGreedyWithWorkspace(cache, trgEOS, maxSteps, activeIdx, ws)
	} else {
		dstTokens, score = tr.Model.decodeBeamWithWorkspace(cache, trgEOS, maxSteps, opts.BeamSize, opts.LengthPenalty, activeIdx, ws)
	}

	return TranslateResult{
		Text:      trgTok.Decode(dstTokens),
		SrcTokens: srcTokens,
		DstTokens: dstTokens,
		Score:     score,
	}
}

// DecodeGreedy 执行贪心 (beam = 1) 自回归解码，返回目标 token 序列（不含 EOS）与累计对数概率。
func (m *Model) DecodeGreedy(cache *EncoderCache, eosID int32, maxSteps int, activeIdx []int32) ([]int32, float64) {
	ws := m.AcquireWorkspace()
	defer m.ReleaseWorkspace(ws)
	return m.decodeGreedyWithWorkspace(cache, eosID, maxSteps, activeIdx, ws)
}

func (m *Model) decodeGreedyWithWorkspace(cache *EncoderCache, eosID int32, maxSteps int, activeIdx []int32, ws *Workspace) ([]int32, float64) {
	ws.resetDecState()
	state := ws.decState
	sc := ws.decScratch

	vocabOut := m.TrgVocabSize
	if len(activeIdx) > 0 {
		vocabOut = len(activeIdx)
	}
	logits := ws.ensureLogits(vocabOut)

	out := make([]int32, 0, min(maxSteps, 64))
	var prevTok int32
	var totalScore float64

	for step := 0; step < maxSteps; step++ {
		m.DecoderStep(cache, state, sc, prevTok, step, activeIdx, logits)

		bestIdx := 0
		bestVal := logits[0]
		for i := 1; i < vocabOut; i++ {
			if logits[i] > bestVal {
				bestVal = logits[i]
				bestIdx = i
			}
		}

		// 累加当前步选定 token 的 log-probability 供结果汇报。
		var sumExp float64
		for i := 0; i < vocabOut; i++ {
			sumExp += float64(kernels.FastExpF32(logits[i] - bestVal))
		}
		totalScore += -math.Log(sumExp)

		tokID := int32(bestIdx)
		if len(activeIdx) > 0 {
			tokID = activeIdx[bestIdx]
		}
		if tokID == eosID {
			break
		}
		out = append(out, tokID)
		prevTok = tokID
	}

	return out, totalScore
}

// beamNode 是存放在 Workspace.beamNodes 平面数组中的回溯树节点，
// 使 beam search 全程无需为每个候选假设分配 []int32 切片，仅在搜索结束时回溯物化最优译文一次。
type beamNode struct {
	parent int32 // 父节点下标，-1 表示空前缀根
	tokID  int32
}

type beamHyp struct {
	nodeIdx   int32   // 指向 ws.beamNodes 中末尾 token 节点（-1 表示空序列）
	length    int     // 已生成 token 数
	lastTok   int32   // 最近生成的 token ID（供下一步 DecoderStepBatch 使用）
	score     float64 // 累计对数概率
	normScore float64 // 长度归一化得分（完结假设有效）
	stateIdx  int     // 对应 ws.beamStatePool 中的槽位下标
}

type beamCand struct {
	parentNode int32
	length     int
	tokID      int32
	score      float64
	stateIdx   int
	cloneFrom  int
}

type scoredTok struct {
	tokID int32
	lp    float64
}

// DecodeBeam 执行批处理集束搜索 (beam search) 解码，采用与 Marian --normalize 一致的长度归一化策略。
func (m *Model) DecodeBeam(cache *EncoderCache, eosID int32, maxSteps, beamSize int, lengthPenalty float64, activeIdx []int32) ([]int32, float64) {
	ws := m.AcquireWorkspace()
	defer m.ReleaseWorkspace(ws)
	return m.decodeBeamWithWorkspace(cache, eosID, maxSteps, beamSize, lengthPenalty, activeIdx, ws)
}

func (m *Model) decodeBeamWithWorkspace(cache *EncoderCache, eosID int32, maxSteps, beamSize int, lengthPenalty float64, activeIdx []int32, ws *Workspace) ([]int32, float64) {
	vocabOut := m.TrgVocabSize
	if len(activeIdx) > 0 {
		vocabOut = len(activeIdx)
	}

	ws.ensureBeamPool(beamSize, m.DecDepth, m.DimEmb)
	clear(ws.beamStateSlabs[0])

	active := ws.beamActive[:0]
	active = append(active, beamHyp{
		nodeIdx:  -1,
		length:   0,
		lastTok:  0,
		score:    0,
		stateIdx: 0,
	})
	nextActive := ws.beamNext[:0]
	finished := ws.beamFinished[:0]
	nodes := ws.beamNodes[:0]
	candidates := ws.beamCands[:0]

	kCap := beamSize * 2
	if cap(ws.topK) < kCap {
		ws.topK = make([]scoredTok, 0, kCap)
	}
	topK := ws.topK[:0]

	used := ws.beamStateUsed[:beamSize]

	for step := 0; step < maxSteps && len(active) > 0; step++ {
		B := len(active)
		beams := ws.beamStates[:B]
		prevTokens := ws.beamPrevTokens[:B]
		for bi := 0; bi < B; bi++ {
			beams[bi] = ws.beamStatePool[active[bi].stateIdx]
			prevTokens[bi] = active[bi].lastTok
		}

		// 将全部 B 个活跃假设合并为单次 M = B 批量前向计算，
		// 原地更新 beams[bi] 的 SSRU 状态并返回 [B * vocabOut] logits。
		allLogits := m.DecoderStepBatch(beams, prevTokens, step, cache, activeIdx, ws)

		candidates = candidates[:0]
		k := beamSize * 2
		if k > vocabOut {
			k = vocabOut
		}

		for bi := 0; bi < B; bi++ {
			hyp := &active[bi]
			logits := allLogits[bi*vocabOut : (bi+1)*vocabOut]
			logSoftmaxInPlace(logits)

			// 维护降序 top-k (k = min(2*beamSize, vocabOut)) 候选 token。
			topK = topK[:0]
			for i := 0; i < vocabOut; i++ {
				lp := float64(logits[i])
				if len(topK) < k {
					tokID := int32(i)
					if len(activeIdx) > 0 {
						tokID = activeIdx[i]
					}
					topK = append(topK, scoredTok{tokID: tokID, lp: lp})
					if len(topK) == k {
						sortScoredToks(topK)
					}
				} else if lp > topK[k-1].lp {
					tokID := int32(i)
					if len(activeIdx) > 0 {
						tokID = activeIdx[i]
					}
					topK[k-1] = scoredTok{tokID: tokID, lp: lp}
					// k 很小（通常 <= 8），插入冒泡即可保持有序。
					for j := k - 1; j > 0 && topK[j].lp > topK[j-1].lp; j-- {
						topK[j], topK[j-1] = topK[j-1], topK[j]
					}
				}
			}
			if len(topK) < k {
				sortScoredToks(topK)
			}

			for _, cand := range topK {
				newScore := hyp.score + cand.lp
				if cand.tokID == eosID {
					// 长度归一化计入 EOS（len+1），与 Marian --normalize 保持一致。
					norm := newScore / math.Pow(float64(hyp.length+1), lengthPenalty)
					finished = append(finished, beamHyp{
						nodeIdx:   hyp.nodeIdx,
						length:    hyp.length,
						score:     newScore,
						normScore: norm,
					})
					continue
				}
				candidates = append(candidates, beamCand{
					parentNode: hyp.nodeIdx,
					length:     hyp.length + 1,
					tokID:      cand.tokID,
					score:      newScore,
					stateIdx:   hyp.stateIdx,
				})
			}
		}

		if len(candidates) == 0 {
			break
		}

		sortBeamCands(candidates)
		if len(candidates) > beamSize {
			candidates = candidates[:beamSize]
		}

		// 池化写时复制 (pooled copy-on-branch)：
		// 1) 首遍标记每个唯一父状态槽位为已占用（首条子分支原地保留该槽位），其余分支记录 cloneFrom；
		// 2) 次遍将需要分叉的分支复制到空闲槽位，全程零堆分配且保证不覆盖尚未复制的父状态。
		clear(used)
		for i := range candidates {
			srcSlot := candidates[i].stateIdx
			if !used[srcSlot] {
				used[srcSlot] = true
				candidates[i].cloneFrom = -1
			} else {
				candidates[i].cloneFrom = srcSlot
				candidates[i].stateIdx = -1
			}
		}
		freeSlot := 0
		for i := range candidates {
			if candidates[i].stateIdx >= 0 {
				continue
			}
			for used[freeSlot] {
				freeSlot++
			}
			used[freeSlot] = true
			copy(ws.beamStateSlabs[freeSlot], ws.beamStateSlabs[candidates[i].cloneFrom])
			candidates[i].stateIdx = freeSlot
		}

		// 仅为保留的 <= beamSize 条活跃分支写入回溯树节点，并交换 active / nextActive 缓冲。
		nextActive = nextActive[:0]
		for i := range candidates {
			c := &candidates[i]
			nodeIdx := int32(len(nodes))
			nodes = append(nodes, beamNode{
				parent: c.parentNode,
				tokID:  c.tokID,
			})
			nextActive = append(nextActive, beamHyp{
				nodeIdx:  nodeIdx,
				length:   c.length,
				lastTok:  c.tokID,
				score:    c.score,
				stateIdx: c.stateIdx,
			})
		}
		active, nextActive = nextActive, active

		// 早停剪枝：当已收集至少 beamSize 条完结假设，且当前最优活跃假设即使后续零代价
		// 也无法超越第 beamSize 名完结假设的归一化得分时提前终止搜索。
		if len(finished) >= beamSize {
			sortBeamHypsByNorm(finished)
			worstFinished := finished[beamSize-1].normScore
			bestPossible := active[0].score / math.Pow(float64(active[0].length+1), lengthPenalty)
			if bestPossible <= worstFinished {
				break
			}
		}
	}

	// 将扩容后的底层切片写回 Workspace，供后续调用复用容量。
	ws.beamActive = active[:0]
	ws.beamNext = nextActive[:0]
	ws.beamCands = candidates[:0]
	ws.beamFinished = finished[:0]
	ws.beamNodes = nodes[:0]

	if len(finished) > 0 {
		sortBeamHypsByNorm(finished)
		return materializeBeamTokens(nodes, finished[0].nodeIdx, finished[0].length), finished[0].normScore
	}

	if len(active) > 0 {
		bestIdx := 0
		bestNorm := active[0].score / math.Pow(float64(active[0].length+1), lengthPenalty)
		for i := 1; i < len(active); i++ {
			norm := active[i].score / math.Pow(float64(active[i].length+1), lengthPenalty)
			if norm > bestNorm {
				bestNorm = norm
				bestIdx = i
			}
		}
		return materializeBeamTokens(nodes, active[bestIdx].nodeIdx, active[bestIdx].length), bestNorm
	}

	return nil, 0
}

// materializeBeamTokens 从回溯树反向还原最终胜出假设的独立 []int32 切片（不与 Workspace 共享内存）。
func materializeBeamTokens(nodes []beamNode, nodeIdx int32, length int) []int32 {
	if length <= 0 || nodeIdx < 0 {
		return nil
	}
	out := make([]int32, length)
	cur := nodeIdx
	for i := length - 1; i >= 0 && cur >= 0; i-- {
		out[i] = nodes[cur].tokID
		cur = nodes[cur].parent
	}
	return out
}

func logSoftmaxInPlace(x []float32) {
	if len(x) == 0 {
		return
	}
	maxVal := x[0]
	for _, v := range x[1:] {
		if v > maxVal {
			maxVal = v
		}
	}
	var sumExp float64
	for _, v := range x {
		sumExp += float64(kernels.FastExpF32(v - maxVal))
	}
	logZ := float32(float64(maxVal) + math.Log(sumExp))
	for i, v := range x {
		x[i] = v - logZ
	}
}

// sortScoredToks 使用零分配插入排序按 lp 降序排列小规模 top-k 切片。
func sortScoredToks(s []scoredTok) {
	for i := 1; i < len(s); i++ {
		key := s[i]
		j := i - 1
		for j >= 0 && s[j].lp < key.lp {
			s[j+1] = s[j]
			j--
		}
		s[j+1] = key
	}
}

// sortBeamCands 使用零分配插入排序按 score 降序排列候选分支。
func sortBeamCands(s []beamCand) {
	for i := 1; i < len(s); i++ {
		key := s[i]
		j := i - 1
		for j >= 0 && s[j].score < key.score {
			s[j+1] = s[j]
			j--
		}
		s[j+1] = key
	}
}

// sortBeamHypsByNorm 使用零分配插入排序按 normScore 降序排列完结假设。
func sortBeamHypsByNorm(s []beamHyp) {
	for i := 1; i < len(s); i++ {
		key := s[i]
		j := i - 1
		for j >= 0 && s[j].normScore < key.normScore {
			s[j+1] = s[j]
			j--
		}
		s[j+1] = key
	}
}

func containsInt32(slice []int32, target int32) bool {
	for _, v := range slice {
		if v == target {
			return true
		}
	}
	return false
}
