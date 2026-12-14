package model

import (
	"math"
	"slices"
	"sync"

	"github.com/AvrovaDonz2026/bergamot-go/internal/kernels"
)

// batchItem 记录批量贪心解码中单个非空句子的运行时状态。
type batchItem struct {
	origIdx   int     // 在原始 texts 切片中的下标
	srcTokens []int32 // 含源端 EOS 的输入 token 序列
	dstTokens []int32 // 已生成的目标 token 序列（不含 EOS）
	prevTok   int32   // 上一步生成的 token ID（step == 0 时不使用）
	maxSteps  int     // 该句独立的最大解码步数上限
	score     float64 // 累计对数概率得分
}

// batchWorkspace 封装 TranslateBatchGreedy 专用的可复用多句缓存与状态池，
// 通过 sync.Pool 在并发请求间复用，消除多句编码 K/V 缓存与解码 SSRU 状态的重复堆分配。
type batchWorkspace struct {
	// 所有非空句子共享连续的 K/V 与 SSRU 底层 slab，提升缓存局部性并避免逐句逐层分配。
	kSlab     []float32
	vSlab     []float32
	stateSlab []float32

	caches []EncoderCache
	states []DecoderState

	items            []batchItem
	active           []int
	activeStates     []*DecoderState
	activeCaches     []*EncoderCache
	activePrevTokens []int32
	allSrcTokens     []int32
}

var batchWorkspacePool = sync.Pool{
	New: func() any {
		return &batchWorkspace{}
	},
}

func acquireBatchWorkspace() *batchWorkspace {
	return batchWorkspacePool.Get().(*batchWorkspace)
}

func releaseBatchWorkspace(bws *batchWorkspace) {
	if bws == nil {
		return
	}
	// 清空切片中可能持有的外部引用，防止长时间保留源/目标 token 切片。
	clear(bws.items)
	bws.items = bws.items[:0]
	bws.active = bws.active[:0]
	clear(bws.activeStates)
	bws.activeStates = bws.activeStates[:0]
	clear(bws.activeCaches)
	bws.activeCaches = bws.activeCaches[:0]
	bws.activePrevTokens = bws.activePrevTokens[:0]
	bws.allSrcTokens = bws.allSrcTokens[:0]
	batchWorkspacePool.Put(bws)
}

// prepareSlabs 根据本次批处理的非空句数、解码层数、隐藏维度与总源 token 数，
// 一次性划拨连续的 K/V 缓存与全零 SSRU 状态槽位。
func (bws *batchWorkspace) prepareSlabs(items []batchItem, decDepth, dim, totalSrcTokens int) {
	n := len(items)

	// 1. 分配并清零所有句子的 SSRU 隐藏状态 slab（[n * decDepth * dim]）。
	perState := decDepth * dim
	bws.stateSlab = ensureF32(bws.stateSlab, n*perState)
	clear(bws.stateSlab[:n*perState])

	if cap(bws.states) < n {
		bws.states = make([]DecoderState, n)
	} else {
		bws.states = bws.states[:n]
	}
	for i := 0; i < n; i++ {
		if cap(bws.states[i].SSRU) < decDepth {
			bws.states[i].SSRU = make([][]float32, decDepth)
		} else {
			bws.states[i].SSRU = bws.states[i].SSRU[:decDepth]
		}
		base := i * perState
		for li := 0; li < decDepth; li++ {
			off := base + li*dim
			bws.states[i].SSRU[li] = bws.stateSlab[off : off+dim]
		}
	}

	// 2. 分配所有句子的跨注意力 K/V 缓存连续 slab（[totalSrcTokens * decDepth * dim]）。
	// 每个句子拥有独立的 SrcLen 与各层 K/V 切片视图，互不干扰。
	totalKV := totalSrcTokens * decDepth * dim
	bws.kSlab = ensureF32(bws.kSlab, totalKV)
	bws.vSlab = ensureF32(bws.vSlab, totalKV)

	if cap(bws.caches) < n {
		bws.caches = make([]EncoderCache, n)
	} else {
		bws.caches = bws.caches[:n]
	}
	kvCursor := 0
	for i := 0; i < n; i++ {
		s := len(items[i].srcTokens)
		perLayer := s * dim
		c := &bws.caches[i]
		c.SrcLen = s
		if cap(c.K) < decDepth {
			c.K = make([][]float32, decDepth)
			c.V = make([][]float32, decDepth)
		} else {
			c.K = c.K[:decDepth]
			c.V = c.V[:decDepth]
		}
		for li := 0; li < decDepth; li++ {
			c.K[li] = bws.kSlab[kvCursor : kvCursor+perLayer]
			c.V[li] = bws.vSlab[kvCursor : kvCursor+perLayer]
			kvCursor += perLayer
		}
	}

	// 3. 确保活跃索引与打包指针数组容量充足。
	if cap(bws.active) < n {
		bws.active = make([]int, n)
	} else {
		bws.active = bws.active[:n]
	}
	if cap(bws.activeStates) < n {
		bws.activeStates = make([]*DecoderState, n)
	}
	if cap(bws.activeCaches) < n {
		bws.activeCaches = make([]*EncoderCache, n)
	}
	if cap(bws.activePrevTokens) < n {
		bws.activePrevTokens = make([]int32, n)
	}
}

// TranslateBatchGreedy translates multiple sentences together using continuous
// micro-batching so the decoder runs M = activeCount (e.g. 4) per step, hitting
// the 4x6 AVX-512 / 4x4 ARM64 I8MM / 2x4 AVX2 GEMM micro-kernels with 4x weight reuse.
// Finished sentences (hitting EOS) are retired immediately from the active batch.
//
// 核心机制：
//  1. 联合词法短名单 (Union Shortlist)：将所有非空句子的源 token 合并后一次调用
//     Shortlist.Filter，得到去重升序的并集短名单，使整批共享同一稀疏输出投影矩阵。
//  2. 多缓存跨注意力 (Multi-Cache Cross-Attention)：各句分别编码并保有独立的变长
//     EncoderCache（不同 SrcLen 与 K/V 矩阵），解码时线性投影 (Wq/Wo/SSRU/FFN/OutProj)
//     以 M = activeCount 打包命中批量 GEMM 微内核，仅跨注意力打分按句读取各自缓存。
//  3. 连续批处理与即时退役 (Continuous Batching)：每步命中 EOS 或到达各自 maxSteps 的
//     句子立即从 active 切片原地紧缩移除，后续时间步不再为已完结句子消耗算力。
func (t *Translator) TranslateBatchGreedy(texts []string, opts TranslateOptions) []TranslateResult {
	if len(texts) == 0 {
		return nil
	}
	// 单句退化路径：直接委托单句贪心翻译，避免批处理包装开销。
	if len(texts) == 1 {
		opts.BeamSize = 1
		return []TranslateResult{t.Translate(texts[0], opts)}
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

	srcTok := t.SrcTokenizer
	if srcTok == nil {
		srcTok = t.Tokenizer
	}
	trgTok := t.TrgTokenizer
	if trgTok == nil {
		trgTok = t.Tokenizer
	}

	srcEOS := srcTok.EOSID()
	trgEOS := trgTok.EOSID()

	results := make([]TranslateResult, len(texts))

	bws := acquireBatchWorkspace()
	defer releaseBatchWorkspace(bws)

	// 1. 对全部输入句子分词、追加源端 EOS，并过滤空输入。
	totalSrcTokens := 0
	globalMaxSteps := 0
	for i, text := range texts {
		srcTokens := srcTok.Encode(text)
		if len(srcTokens) == 0 {
			// 空输入直接保留零值 TranslateResult{}，不参与批处理编码与解码。
			continue
		}
		if srcTokens[len(srcTokens)-1] != srcEOS {
			srcTokens = append(srcTokens, srcEOS)
		}

		maxSteps := int(math.Ceil(float64(len(srcTokens))*opts.MaxLengthFactor)) + 5
		if maxSteps < 32 {
			maxSteps = 32
		}
		if maxSteps > opts.MaxLength {
			maxSteps = opts.MaxLength
		}
		if maxSteps > globalMaxSteps {
			globalMaxSteps = maxSteps
		}

		totalSrcTokens += len(srcTokens)
		bws.allSrcTokens = append(bws.allSrcTokens, srcTokens...)
		bws.items = append(bws.items, batchItem{
			origIdx:   i,
			srcTokens: srcTokens,
			dstTokens: make([]int32, 0, min(maxSteps, 64)),
			maxSteps:  maxSteps,
		})
	}

	numActive := len(bws.items)
	if numActive == 0 {
		return results
	}
	// 若过滤空句后仅剩 1 条有效句子，直接走单句路径以获得精准单句 shortlist。
	if numActive == 1 {
		idx := bws.items[0].origIdx
		opts.BeamSize = 1
		results[idx] = t.Translate(texts[idx], opts)
		return results
	}

	// 2. 构建联合去重升序短名单 (Union Shortlist)：
	//    将批内所有非空句子的源 token 合并后单次调用 Filter，保证所有句子的候选目标词均被覆盖，
	//    从而允许输出投影 OutProj 以 M = activeCount 批量计算。
	var unionShortlist []int32
	if opts.UseShortlist && t.Shortlist != nil {
		unionShortlist = t.Shortlist.Filter(bws.allSrcTokens)
		if len(unionShortlist) > 0 && !containsInt32(unionShortlist, trgEOS) {
			unionShortlist = append(unionShortlist, trgEOS)
			slices.Sort(unionShortlist)
		}
	}

	m := t.Model
	ws := m.AcquireWorkspace()
	defer m.ReleaseWorkspace(ws)

	// 3. 为所有非空句子分配连续 K/V 与 SSRU slab，并逐句运行编码器与 K/V 预投影。
	bws.prepareSlabs(bws.items, m.DecDepth, m.DimEmb, totalSrcTokens)
	d := m.DimEmb
	for i := 0; i < numActive; i++ {
		srcTokens := bws.items[i].srcTokens
		srcLen := len(srcTokens)
		encOut := m.encodeWithWorkspace(srcTokens, ws)

		// 复用 ws.enc.qsc 将当前句的编码输出投影至其独立的 bws.caches[i]。
		ws.enc.qsc.ensure(srcLen, d)
		cache := &bws.caches[i]
		for li := range m.DecLayers {
			layer := &m.DecLayers[li]
			layer.CtxWk.forward(m.Backend, cache.K[li], encOut, srcLen, &ws.enc.qsc)
			layer.CtxWv.forward(m.Backend, cache.V[li], encOut, srcLen, &ws.enc.qsc)
		}
		bws.active[i] = i
	}

	vocabOut := m.TrgVocabSize
	if len(unionShortlist) > 0 {
		vocabOut = len(unionShortlist)
	}

	// 4. 连续锁步批量贪心解码循环：
	//    每步仅打包仍在生成中的 A = len(active) 条句子执行一次批量前向计算；
	//    一旦某句生成 EOS 或达到其自身 maxSteps，立即从 active 原地紧缩退役。
	active := bws.active[:numActive]
	for step := 0; step < globalMaxSteps && len(active) > 0; step++ {
		A := len(active)
		activeStates := bws.activeStates[:A]
		activeCaches := bws.activeCaches[:A]
		activePrevTokens := bws.activePrevTokens[:A]
		for b := 0; b < A; b++ {
			idx := active[b]
			activeStates[b] = &bws.states[idx]
			activeCaches[b] = &bws.caches[idx]
			activePrevTokens[b] = bws.items[idx].prevTok
		}

		allLogits := decoderStepBatchMultiCache(
			m,
			activeStates,
			activePrevTokens,
			step,
			activeCaches,
			unionShortlist,
			ws.decScratch,
			ws,
		)

		writeIdx := 0
		for b := 0; b < A; b++ {
			idx := active[b]
			item := &bws.items[idx]
			logits := allLogits[b*vocabOut : (b+1)*vocabOut]
			kernels.LogSoftmaxInPlace(logits)

			bestIdx := 0
			bestVal := logits[0]
			for j := 1; j < vocabOut; j++ {
				if logits[j] > bestVal {
					bestVal = logits[j]
					bestIdx = j
				}
			}

			item.score += float64(bestVal)

			tokID := int32(bestIdx)
			if len(unionShortlist) > 0 {
				tokID = unionShortlist[bestIdx]
			}
			// 命中 EOS：不将 EOS 写入译文序列，并立即将该句从活跃批次中退役。
			if tokID == trgEOS {
				continue
			}

			item.dstTokens = append(item.dstTokens, tokID)
			item.prevTok = tokID

			// 若尚未到达该句独立上限，则保留在紧缩后的 active 列表中进入下一步。
			if step+1 < item.maxSteps {
				active[writeIdx] = idx
				writeIdx++
			}
		}
		active = active[:writeIdx]
	}

	// 5. 反分词并按原始输入下标写回 TranslateResult。
	for i := 0; i < numActive; i++ {
		item := &bws.items[i]
		results[item.origIdx] = TranslateResult{
			Text:      trgTok.Decode(item.dstTokens),
			SrcTokens: item.srcTokens,
			DstTokens: item.dstTokens,
			Score:     item.score,
		}
	}

	return results
}

// decoderStepBatchMultiCache 执行多句异构缓存的批量单步解码前向计算 (M = A = len(activeStates))：
//   - SSRU 子层：批量投影 RnnWf / RnnW (M = A)，逐句原地更新各自的 SSRU 隐藏状态 c_t，随后批量残差 + LayerNorm；
//   - 多缓存跨注意力子层：批量投影 CtxWq (M = A)，逐句针对各自独立变长缓存 activeCaches[b]（各自 SrcLen 与 K/V）
//     计算多头注意力，再批量投影 CtxWo (M = A) + 残差 + 批量 LayerNorm；
//   - FFN 子层：批量计算 W1 -> ReLU/Swish -> W2 (M = A) + 残差 + 批量 LayerNorm；
//   - 输出投影：使用联合短名单 unionShortlist（或全词表）以 M = A 批量投影，命中 4×6 / 4×4 / 2×4 GEMM 微内核。
//
// 返回切片指向 ws.logits[:A*vocabOut]（按行主序，第 b 条活跃句位于 [b*vocabOut : (b+1)*vocabOut]）。
func decoderStepBatchMultiCache(
	m *Model,
	activeStates []*DecoderState,
	activePrevTokens []int32,
	step int,
	activeCaches []*EncoderCache,
	unionShortlist []int32,
	sc *DecoderScratch,
	ws *Workspace,
) []float32 {
	A := len(activeStates)
	if A == 0 {
		return nil
	}

	d := m.DimEmb
	h := m.Heads
	dh := m.HeadDim
	ffn := m.DimFFN
	invSqrtDh := float32(1.0 / math.Sqrt(float64(dh)))

	// 找出当前活跃批次中最大的源序列长度，确保注意力打分缓冲 sc.scores 足以覆盖所有句子。
	maxSrcLen := 1
	for b := 0; b < A; b++ {
		if activeCaches[b].SrcLen > maxSrcLen {
			maxSrcLen = activeCaches[b].SrcLen
		}
	}

	sc.ensure(A, maxSrcLen, d, ffn)

	ad := A * d
	x := sc.x[:ad]
	y := sc.y[:ad]
	fGate := sc.fGate[:ad]
	xProj := sc.xProj[:ad]
	q := sc.q[:ad]
	attnOut := sc.attnOut[:ad]
	proj := sc.proj[:ad]
	ffnHid := sc.ffnHid[:A*ffn]

	// 1. 构造 [A, DimEmb] 目标词嵌入 + 正弦位置编码（step == 0 时全零词向量 + pos_enc(0)）。
	for b := 0; b < A; b++ {
		xb := x[b*d : (b+1)*d]
		if step == 0 {
			m.embedZero(xb, 0)
		} else {
			m.embedTrgToken(xb, activePrevTokens[b], step)
		}
	}

	for li := range m.DecLayers {
		layer := &m.DecLayers[li]

		// 1. 批量 SSRU 子层 (M = A)：权重只加载一次，逐句更新各自 c_t。
		layer.RnnWf.forward(m.Backend, fGate, x, A, &sc.qsc)
		layer.RnnW.forward(m.Backend, xProj, x, A, &sc.qsc)

		for b := 0; b < A; b++ {
			off := b * d
			c := activeStates[b].SSRU[li]
			fg := fGate[off : off+d]
			xp := xProj[off : off+d]
			yb := y[off : off+d]
			kernels.SSRUUpdate(yb, c, fg, xp)
		}
		for i := 0; i < ad; i++ {
			y[i] += x[i]
		}
		kernels.LayerNorm(x, y, layer.RnnLnScale, layer.RnnLnBias, d, layerNormEps)

		// 2. 批量多缓存跨注意力子层：
		//    Wq/Wo 合并为 M = A 批量矩阵乘；注意力打分按句读取各自变长缓存 activeCaches[b]。
		layer.CtxWq.forward(m.Backend, q, x, A, &sc.qsc)

		for b := 0; b < A; b++ {
			cache := activeCaches[b]
			s := cache.SrcLen
			scores := sc.scores[:s]
			kMat := cache.K[li]
			vMat := cache.V[li]
			bOff := b * d
			qb := q[bOff : bOff+d]
			ab := attnOut[bOff : bOff+d]
			for head := 0; head < h; head++ {
				hOff := head * dh
				kernels.AttentionHeadF32(
					ab[hOff:hOff+dh],
					qb[hOff:hOff+dh],
					kMat[hOff:],
					vMat[hOff:],
					scores,
					s, dh, d, d, invSqrtDh,
				)
			}
		}

		layer.CtxWo.forward(m.Backend, proj, attnOut, A, &sc.qsc)
		for i := 0; i < ad; i++ {
			proj[i] += x[i]
		}
		kernels.LayerNorm(x, proj, layer.CtxLnScale, layer.CtxLnBias, d, layerNormEps)

		// 3. 批量 FFN 子层 (M = A)：W1 -> ReLU/Swish -> W2 + 残差 + 批量 Post-LayerNorm。
		layer.W1.forward(m.Backend, ffnHid, x, A, &sc.qsc)
		m.applyActivation(ffnHid)
		layer.W2.forward(m.Backend, proj, ffnHid, A, &sc.qsc)
		for i := 0; i < ad; i++ {
			proj[i] += x[i]
		}
		kernels.LayerNorm(x, proj, layer.FFNLnScale, layer.FFNLnBias, d, layerNormEps)
	}

	// 4. 批量输出词表投影 (M = A)：共享联合短名单或全词表，命中多行 GEMM 微内核实现权重复用。
	vocabOut := m.TrgVocabSize
	if len(unionShortlist) > 0 {
		vocabOut = len(unionShortlist)
	}
	logits := ws.ensureLogits(A * vocabOut)
	if len(unionShortlist) > 0 {
		m.OutProj.forwardShortlist(m.Backend, logits, x, unionShortlist, A, &sc.qsc)
	} else {
		m.OutProj.forward(m.Backend, logits, x, A, &sc.qsc)
	}
	return logits
}
