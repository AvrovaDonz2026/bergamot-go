package engine

import (
	"strings"
	"sync"
	"time"

	"github.com/AvrovaDonz2026/bergamot-go/internal/hub"
)

const (
	defaultMaxBatch  = 8
	defaultBatchWait = 2 * time.Millisecond
)

type pairKey struct {
	src string
	tgt string
}

type batchReply struct {
	res *Result
	err error
}

type batchItem struct {
	text string
	ch   chan batchReply
}

type pendingQueue struct {
	items []*batchItem
	timer *time.Timer
}

// DynamicBatcher 封装 *Engine，将同一 (src, tgt) 语种对上的并发 Translate 请求动态聚合为批次，
// 在达到 MaxBatch 或超过 BatchWait 窗口后通过 Engine.TranslateBatch 统一执行，以提升高并发 HTTP 吞吐量。
type DynamicBatcher struct {
	engine    *Engine
	maxBatch  int
	batchWait time.Duration

	mu     sync.Mutex
	queues map[pairKey]*pendingQueue
	closed bool
}

// NewDynamicBatcher 创建动态请求批处理器。
// maxBatch <= 0 时默认 8；batchWait <= 0 时默认 2ms。
func NewDynamicBatcher(eng *Engine, maxBatch int, batchWait time.Duration) *DynamicBatcher {
	if maxBatch <= 0 {
		maxBatch = defaultMaxBatch
	}
	if batchWait <= 0 {
		batchWait = defaultBatchWait
	}
	return &DynamicBatcher{
		engine:    eng,
		maxBatch:  maxBatch,
		batchWait: batchWait,
		queues:    make(map[pairKey]*pendingQueue),
	}
}

// MaxBatch 返回单批最大聚合请求数。
func (b *DynamicBatcher) MaxBatch() int {
	return b.maxBatch
}

// BatchWait 返回最大聚合等待时间窗口。
func (b *DynamicBatcher) BatchWait() time.Duration {
	return b.batchWait
}

// Translate 提交单条翻译请求。同语种对并发请求会被动态聚合，达到 MaxBatch 或超时 BatchWait 后自动刷新。
func (b *DynamicBatcher) Translate(srcLang, tgtLang, text string) (*Result, error) {
	src := hub.NormalizeLang(srcLang)
	tgt := hub.NormalizeLang(tgtLang)
	if src == "" || tgt == "" || src == tgt || strings.TrimSpace(text) == "" || b.maxBatch <= 1 {
		return b.engine.Translate(srcLang, tgtLang, text)
	}

	item := &batchItem{
		text: text,
		ch:   make(chan batchReply, 1),
	}
	key := pairKey{src: src, tgt: tgt}

	var flushBatch []*batchItem

	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return b.engine.Translate(srcLang, tgtLang, text)
	}

	q := b.queues[key]
	if q == nil {
		q = &pendingQueue{
			items: make([]*batchItem, 0, b.maxBatch),
		}
		b.queues[key] = q
		target := q
		q.timer = time.AfterFunc(b.batchWait, func() {
			b.flushByTimer(key, target)
		})
	}

	q.items = append(q.items, item)
	if len(q.items) >= b.maxBatch {
		if q.timer != nil {
			q.timer.Stop()
		}
		delete(b.queues, key)
		flushBatch = q.items
	}
	b.mu.Unlock()

	if flushBatch != nil {
		b.executeBatch(key, flushBatch)
	}

	reply := <-item.ch
	return reply.res, reply.err
}

func (b *DynamicBatcher) flushByTimer(key pairKey, target *pendingQueue) {
	b.mu.Lock()
	if b.queues[key] != target {
		b.mu.Unlock()
		return
	}
	delete(b.queues, key)
	batch := target.items
	b.mu.Unlock()

	b.executeBatch(key, batch)
}

func (b *DynamicBatcher) executeBatch(key pairKey, batch []*batchItem) {
	if len(batch) == 0 {
		return
	}
	if len(batch) == 1 {
		res, err := b.engine.Translate(key.src, key.tgt, batch[0].text)
		batch[0].ch <- batchReply{res: res, err: err}
		return
	}

	texts := make([]string, len(batch))
	for i, it := range batch {
		texts[i] = it.text
	}

	results, err := b.engine.TranslateBatch(key.src, key.tgt, texts)
	if err != nil {
		for _, it := range batch {
			it.ch <- batchReply{err: err}
		}
		return
	}

	for i, it := range batch {
		var res *Result
		if i < len(results) {
			res = results[i]
		}
		it.ch <- batchReply{res: res}
	}
}

// Close 刷新所有尚未触发的待聚合批次并标记批处理器为已关闭。
func (b *DynamicBatcher) Close() {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return
	}
	b.closed = true
	type pending struct {
		key   pairKey
		items []*batchItem
	}
	var toFlush []pending
	for k, q := range b.queues {
		if q.timer != nil {
			q.timer.Stop()
		}
		toFlush = append(toFlush, pending{key: k, items: q.items})
		delete(b.queues, k)
	}
	b.mu.Unlock()

	for _, p := range toFlush {
		b.executeBatch(p.key, p.items)
	}
}
