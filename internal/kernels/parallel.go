package kernels

import "sync"

const (
	// parallelMatMulMinMACs 是启用算子级多线程并行的最小乘加计算量（M * N * K）阈值。
	//
	// 阈值选取依据：
	//   - 在 Go 运行时中，唤醒一组 worker goroutine 并完成 sync.WaitGroup 同步的固定开销约为 2~5 µs；
	//   - 对于中小矩阵（如单步解码 M=1, N=512, K=512，仅 262K MACs），AVX-512/AVX2 单核耗时不足 2 µs，
	//     并行拆分反而会因调度同步与 L1/L2 缓存迁移导致明显负优化；
	//   - 当总 MACs >= 2,000,000（如长句 Encoder GEMM M=64, N=2048, K=512 或全词表输出投影
	//     M=1, N=32000, K=512）时，单核计算耗时达到数十至数百微秒，并行收益远超同步开销。
	parallelMatMulMinMACs = 2_000_000

	// mShardAlign 为沿 M 维（行维）切分时的对齐粒度：4 行对齐。
	// 与 AVX-512（4×6）、ARM64 I8MM/NEON（4×4）和 AVX2（2×4）GEMM 微内核的行分块宽度完全匹配，
	// 确保每个 worker 内部都能满载命中最大寄存器分块微内核，且各自写入 dst 中完全连续、互不重叠的整行区间。
	mShardAlign = 4

	// nShardAlign 为沿 N 维（输出通道维）切分时的对齐粒度：48 个输出元素。
	//
	// 零伪共享与 SIMD 分块对齐的双重保证：
	//   1. 缓存行对齐（零伪共享）：48 × sizeof(float32) = 192 字节 = 3 × 64B Cache Line。
	//      相邻 worker 写入 dst 的起始/结束边界严格落在独立缓存行上，彻底消除多核 MESI 缓存行乒乓（False Sharing）。
	//   2. SIMD 微内核整除对齐：48 = LCM(16, 6, 8, 4)，同时是 16（64B cache line）、6（AVX-512 4×6 GEMM）、
	//      8（AVX-512 1×8 GEMV）与 4（AVX2 2×4/1×4、ARM64 4×4）的公倍数，
	//      使所有非尾部分片内部零余数分支，且 PackedMatrix.Data 子切片首地址天然保持 64B 对齐。
	nShardAlign = 48
)

// parallelTmpPool 为 N 维切分且 M > 1 场景复用 worker 局部输出缓冲，避免稳态堆分配。
var parallelTmpPool = sync.Pool{
	New: func() any {
		buf := make([]float32, 0)
		return &buf
	},
}

// ParallelMatMulI8 执行算子级缓存行对齐的多线程 INT8 量化矩阵乘法：
//
//	dst[M, N] = (A_q * W^T) / (aScales[m] * w.QuantMultB) + bias[n]
//
// 并行切分策略（双轴自适应，确保与 b.MatMulI8 100% 位精确一致）：
//  1. 串行快路径：当 threads <= 1 或总计算量 M*N*K < 2,000,000 时，直接调用 b.MatMulI8，
//     避免小矩阵场景下的 goroutine 同步开销。
//  2. M 维切分（M >= threads*4）：适用于大 M 的 Encoder GEMM 或大批次前向。
//     按 mShardAlign（4 行）对齐切分激活行，每个 worker 写入 dst[mStart*N : mEnd*N] 的连续独占行区间，
//     零步长拷贝开销且无伪共享。
//  3. N 维切分（M < threads*4）：适用于大 N、小 M 的 Decoder GEMV / 全词表投影 / 微批前向。
//     按 nShardAlign（48 行 = 192B = 3×64B Cache Line）对齐切分权重行，构造零拷贝 PackedMatrix 子视图；
//     当 M == 1 时直接原地写入 dst[nStart:nEnd]（零拷贝、零分配、零伪共享）；
//     当 M > 1 时通过池化临时缓冲调用 b.MatMulI8 保持满载 GEMM 微内核，再按行写回对齐的 dst 片段。
func ParallelMatMulI8(b Backend, dst []float32, a []int8, aScales []float32, w *PackedMatrix, bias []float32, M, threads int) {
	if b == nil {
		b = Default
	}
	if M <= 0 || w == nil || w.N <= 0 {
		return
	}

	N := w.N
	K := w.K
	if threads <= 1 || int64(M)*int64(N)*int64(K) < parallelMatMulMinMACs {
		b.MatMulI8(dst, a, aScales, w, bias, M)
		return
	}

	if M >= threads*mShardAlign {
		parallelMatMulShardM(b, dst, a, aScales, w, bias, M, threads)
		return
	}
	parallelMatMulShardN(b, dst, a, aScales, w, bias, M, threads)
}

// parallelMatMulShardM 沿 M 维按 4 行对齐切分，将第 0 片留在当前 goroutine 执行，
// 其余分片交由 threads-1 个 goroutine 并行计算。
func parallelMatMulShardM(b Backend, dst []float32, a []int8, aScales []float32, w *PackedMatrix, bias []float32, M, threads int) {
	N := w.N
	kPadded := w.KPadded
	totalTiles := M / mShardAlign

	runChunk := func(t int) {
		mStart := ((totalTiles * t) / threads) * mShardAlign
		var mEnd int
		if t == threads-1 {
			mEnd = M
		} else {
			mEnd = ((totalTiles * (t + 1)) / threads) * mShardAlign
		}
		rows := mEnd - mStart
		b.MatMulI8(
			dst[mStart*N:mEnd*N],
			a[mStart*kPadded:mEnd*kPadded],
			aScales[mStart:mEnd],
			w,
			bias,
			rows,
		)
	}

	var wg sync.WaitGroup
	wg.Add(threads - 1)
	for t := 1; t < threads; t++ {
		workerID := t
		go func() {
			defer wg.Done()
			runChunk(workerID)
		}()
	}
	// 主调 goroutine 直接执行第 0 个分片，减少 1 次 goroutine 创建与调度延迟。
	runChunk(0)
	wg.Wait()
}

// parallelMatMulShardN 沿 N 维按 48 行（192B = 3×64B 缓存行）对齐切分，
// 构造零拷贝 PackedMatrix 与 bias 子视图并行计算，避免多核缓存行伪共享。
func parallelMatMulShardN(b Backend, dst []float32, a []int8, aScales []float32, w *PackedMatrix, bias []float32, M, threads int) {
	N := w.N
	kPadded := w.KPadded
	totalChunks := (N + nShardAlign - 1) / nShardAlign
	if totalChunks <= 1 {
		b.MatMulI8(dst, a, aScales, w, bias, M)
		return
	}

	numWorkers := threads
	if numWorkers > totalChunks {
		numWorkers = totalChunks
	}

	runChunk := func(t int) {
		cStart := (totalChunks * t) / numWorkers
		cEnd := (totalChunks * (t + 1)) / numWorkers
		nStart := cStart * nShardAlign
		nEnd := cEnd * nShardAlign
		if t == numWorkers-1 || nEnd > N {
			nEnd = N
		}
		chunkN := nEnd - nStart

		var subColSum []int32
		if len(w.ColSum) >= nEnd {
			subColSum = w.ColSum[nStart:nEnd]
		}
		// 零拷贝构造权重子视图：由于 nStart 为 48 的倍数且 kPadded 为 64 的倍数，
		// Data[nStart*kPadded] 天然保持 64 字节对齐。
		subW := PackedMatrix{
			Data:       w.Data[nStart*kPadded : nEnd*kPadded],
			ColSum:     subColSum,
			N:          chunkN,
			K:          w.K,
			KPadded:    kPadded,
			QuantMultB: w.QuantMultB,
		}
		var subBias []float32
		if bias != nil {
			subBias = bias[nStart:nEnd]
		}

		if M == 1 {
			// M == 1 时 dst[nStart:nEnd] 完全连续且 192B 对齐，直接零拷贝写入。
			b.MatMulI8(dst[nStart:nEnd], a, aScales, &subW, subBias, 1)
			return
		}

		// 1 < M < threads*4 时，借用池化临时缓冲以整块 M 调用 b.MatMulI8（命中 4×6/4×4/2×4 GEMM 微内核），
		// 再将每行结果拷贝回 dst 中缓存行对齐的独占区间 [m*N+nStart : m*N+nEnd]。
		need := M * chunkN
		bufPtr := parallelTmpPool.Get().(*[]float32)
		buf := *bufPtr
		if cap(buf) < need {
			buf = make([]float32, need)
		} else {
			buf = buf[:need]
		}
		b.MatMulI8(buf, a, aScales, &subW, subBias, M)
		for m := 0; m < M; m++ {
			copy(dst[m*N+nStart:m*N+nEnd], buf[m*chunkN:(m+1)*chunkN])
		}
		*bufPtr = buf
		parallelTmpPool.Put(bufPtr)
	}

	var wg sync.WaitGroup
	wg.Add(numWorkers - 1)
	for t := 1; t < numWorkers; t++ {
		workerID := t
		go func() {
			defer wg.Done()
			runChunk(workerID)
		}()
	}
	runChunk(0)
	wg.Wait()
}
