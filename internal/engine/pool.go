package engine

import (
	"runtime"
	"sync"
)

// WorkerPool 是预启动固定数量 goroutine 的常驻无锁任务池。
// 提交路径仅依赖带缓冲 channel 与只读关闭信号 done，避免每次翻译请求的 goroutine 创建与互斥锁开销。
type WorkerPool struct {
	workers   int
	tasks     chan func()
	done      chan struct{}
	closeOnce sync.Once
	wg        sync.WaitGroup
}

// NewWorkerPool 创建并预启动 workers 个常驻 worker goroutine。
// 当 workers <= 0 时默认使用 runtime.NumCPU()。
func NewWorkerPool(workers int) *WorkerPool {
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if workers < 1 {
		workers = 1
	}

	bufSize := workers * 16
	if bufSize < 256 {
		bufSize = 256
	}

	p := &WorkerPool{
		workers: workers,
		tasks:   make(chan func(), bufSize),
		done:    make(chan struct{}),
	}

	p.wg.Add(workers)
	for i := 0; i < workers; i++ {
		go p.worker()
	}
	return p
}

func (p *WorkerPool) worker() {
	defer p.wg.Done()
	for {
		select {
		case <-p.done:
			return
		case fn := <-p.tasks:
			if fn != nil {
				fn()
			}
		}
	}
}

// Workers 返回常驻 worker goroutine 数量。
func (p *WorkerPool) Workers() int {
	return p.workers
}

// Submit 将任务投递到常驻队列中；若池已关闭则返回 false，不会发生向已关闭 channel 发送的 panic。
func (p *WorkerPool) Submit(fn func()) bool {
	if fn == nil {
		return false
	}
	// 快速检查关闭状态，优先响应 Close()。
	select {
	case <-p.done:
		return false
	default:
	}
	select {
	case <-p.done:
		return false
	case p.tasks <- fn:
		return true
	}
}

// Close 优雅关闭常驻工作池并等待所有正在执行的 worker 退出。可安全重复调用。
func (p *WorkerPool) Close() {
	p.closeOnce.Do(func() {
		close(p.done)
		p.wg.Wait()
	})
}
