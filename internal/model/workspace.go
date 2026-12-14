package model

// EncoderScratch 保存单次编码前向计算可复用的中间激活缓冲区（按最大序列长度 s 按需扩容）。
type EncoderScratch struct {
	x       []float32
	q       []float32
	k       []float32
	v       []float32
	attnOut []float32
	proj    []float32
	ffnHid  []float32
	scores  []float32
	qsc     quantScratch
}

func (es *EncoderScratch) ensure(s, d, ffn int) {
	sd := s * d
	sffn := s * ffn
	es.x = ensureF32(es.x, sd)
	es.q = ensureF32(es.q, sd)
	es.k = ensureF32(es.k, sd)
	es.v = ensureF32(es.v, sd)
	es.attnOut = ensureF32(es.attnOut, sd)
	es.proj = ensureF32(es.proj, sd)
	es.ffnHid = ensureF32(es.ffnHid, sffn)
	es.scores = ensureF32(es.scores, s)

	maxIn := d
	if ffn > maxIn {
		maxIn = ffn
	}
	es.qsc.ensure(s, maxIn)
}

// Workspace 打包一次翻译调用所需的全部可变工作区缓冲，配合 Model.wsPool (sync.Pool) 实现
// 零堆分配抖动复用与 goroutine 间完全隔离。
//
// 生命周期约定：
//  1. 入口通过 m.AcquireWorkspace() 从 sync.Pool 借出（池空时由 newWorkspace 分配）；
//  2. 在单次 Translate / Encode / DecodeGreedy / DecodeBeam 内独占使用，内部缓冲只增不缩；
//  3. 返回前通过 defer m.ReleaseWorkspace(ws) 归还池中，供后续请求复用。
//     注意：任何指向 Workspace 内部缓冲的切片（如 encodeWithWorkspace 的返回值或 ws.logits）
//     不得泄漏到 ReleaseWorkspace 之后。
type Workspace struct {
	enc EncoderScratch

	// 连续 slab 存放所有解码层的跨注意力 K/V 缓存，避免每句逐层分配切片。
	cache EncoderCache
	kSlab []float32
	vSlab []float32

	// 解码器复用的步级缓冲、贪心解码 SSRU 状态与 beam search 批处理池化结构。
	decScratch     *DecoderScratch
	decState       *DecoderState
	decStateSlab   []float32
	logits         []float32
	topK           []scoredTok
	beamStates     []*DecoderState
	beamPrevTokens []int32

	// Beam search 池化缓冲：消除每步 DecoderState.Clone、token 切片拷贝、candidates 切片与 seen map 的堆分配。
	beamStatePool  []*DecoderState
	beamStateSlabs [][]float32
	beamStateUsed  []bool
	beamActive     []beamHyp
	beamNext       []beamHyp
	beamCands      []beamCand
	beamFinished   []beamHyp
	beamNodes      []beamNode
}

func (m *Model) newWorkspace() *Workspace {
	d := m.DimEmb
	decDepth := m.DecDepth

	stateSlab := make([]float32, decDepth*d)
	ssru := make([][]float32, decDepth)
	for i := 0; i < decDepth; i++ {
		ssru[i] = stateSlab[i*d : (i+1)*d]
	}

	return &Workspace{
		cache: EncoderCache{
			K: make([][]float32, decDepth),
			V: make([][]float32, decDepth),
		},
		decScratch:   m.NewDecoderScratch(64),
		decState:     &DecoderState{SSRU: ssru},
		decStateSlab: stateSlab,
	}
}

func (ws *Workspace) ensureCache(decDepth, srcLen, dim int) {
	perLayer := srcLen * dim
	total := decDepth * perLayer
	ws.kSlab = ensureF32(ws.kSlab, total)
	ws.vSlab = ensureF32(ws.vSlab, total)
	if len(ws.cache.K) < decDepth {
		ws.cache.K = make([][]float32, decDepth)
		ws.cache.V = make([][]float32, decDepth)
	}
	ws.cache.SrcLen = srcLen
	for li := 0; li < decDepth; li++ {
		off := li * perLayer
		ws.cache.K[li] = ws.kSlab[off : off+perLayer]
		ws.cache.V[li] = ws.vSlab[off : off+perLayer]
	}
}

// ensureBeamPool 确保 Workspace 内至少有 beamSize 个可复用的独立 DecoderState 槽位。
// 每个槽位拥有独立的连续 float32 slab，供 beam search 写时复制复用而无需堆分配。
func (ws *Workspace) ensureBeamPool(beamSize, decDepth, dim int) {
	if len(ws.beamStatePool) < beamSize {
		need := beamSize - len(ws.beamStatePool)
		perState := decDepth * dim
		bigSlab := make([]float32, need*perState)
		for i := 0; i < need; i++ {
			slab := bigSlab[i*perState : (i+1)*perState]
			ssru := make([][]float32, decDepth)
			for li := 0; li < decDepth; li++ {
				ssru[li] = slab[li*dim : (li+1)*dim]
			}
			ws.beamStatePool = append(ws.beamStatePool, &DecoderState{SSRU: ssru})
			ws.beamStateSlabs = append(ws.beamStateSlabs, slab)
		}
	}
	if len(ws.beamStateUsed) < beamSize {
		ws.beamStateUsed = make([]bool, beamSize)
	}
	if cap(ws.beamStates) < beamSize {
		ws.beamStates = make([]*DecoderState, beamSize)
	}
	if cap(ws.beamPrevTokens) < beamSize {
		ws.beamPrevTokens = make([]int32, beamSize)
	}
	if cap(ws.beamActive) < beamSize {
		ws.beamActive = make([]beamHyp, 0, beamSize)
	}
	if cap(ws.beamNext) < beamSize {
		ws.beamNext = make([]beamHyp, 0, beamSize)
	}
	candCap := beamSize * beamSize * 2
	if cap(ws.beamCands) < candCap {
		ws.beamCands = make([]beamCand, 0, candCap)
	}
	if cap(ws.beamFinished) < beamSize*2 {
		ws.beamFinished = make([]beamHyp, 0, beamSize*2)
	}
}

func (ws *Workspace) resetDecState() {
	clear(ws.decStateSlab)
}

func (ws *Workspace) ensureLogits(n int) []float32 {
	ws.logits = ensureF32(ws.logits, n)
	return ws.logits[:n]
}

// AcquireWorkspace 从 Model 的 sync.Pool 借出一个可复用的 Workspace。
// 调用方必须成对调用 ReleaseWorkspace 归还。
func (m *Model) AcquireWorkspace() *Workspace {
	if v := m.wsPool.Get(); v != nil {
		return v.(*Workspace)
	}
	return m.newWorkspace()
}

// ReleaseWorkspace 将 Workspace 归还至 Model 的 sync.Pool 供后续并发请求复用。
func (m *Model) ReleaseWorkspace(ws *Workspace) {
	if ws != nil {
		m.wsPool.Put(ws)
	}
}

func ensureF32(buf []float32, n int) []float32 {
	if cap(buf) < n {
		return make([]float32, n)
	}
	return buf[:n]
}
