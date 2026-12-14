# bergamot-go (v7)

纯 Go（`CGO_ENABLED=0`）实现的 **Firefox Translations（Bergamot / Marian NMT）** 多语言专用 CPU 推理引擎，内置 **5 级 CPU SIMD 汇编后端矩阵**（x86-64 `avx512` / `avx2` + ARM64 完整 3 级 `i8mm` / `neon` / `neon-base`）、**v7 三级多线程并发架构**（请求级动态批处理 + 句级 LPT/连续微批常驻工作池 + 算子级零伪共享并行）、118 语种自动发现与英语 Pivot 路由、轻量 HTTP JSON 服务以及 QEMU 跨架构自动化验证。

> 📖 **完整架构与底层原理详解请阅读：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**（涵盖模块分层与端到端数据流、Marian/SentencePiece/Shortlist 二进制格式、Transformer+SSRU 计算图、5 级 SIMD 后端的数学证明与寄存器分块、v7 三级多线程架构、QEMU ARM64 验证流程及二次开发指南）。

## v7 核心特性

### 三级多线程并发架构

1. **请求级动态批处理（`DynamicBatcher`）**：HTTP 服务在 `-batch-wait` 微秒/毫秒时间窗内自动合并同语种对并发请求（上限 `-max-batch`），显著提升高并发场景下的解码微批填充率与系统吞吐。
2. **句级常驻工作池 + LPT 长度排序 + 连续微批解码（`Engine` + `TranslateBatchGreedy`）**：
   - 常驻 Worker Pool（`-workers`）配合 **LPT（长句优先）长度排序**，彻底避免长短句混合时的长尾拖慢；
   - 每个 Worker 内部将长度相近的句子打包为 `M=4` 微批（可由 `-batch-size` 调节），满载命中 `4×6`（AVX-512）/ `4×4`（ARM64 I8MM/NEON）/ `2×4`（AVX2）GEMM 微内核；任意句子生成 `EOS` 后立即退出活跃集（Continuous Batching），零 padding 算力浪费。
3. **算子级零伪共享并行（`kernels.ParallelMatMulI8`）**：
   - 针对超大单矩阵（$M \cdot N \cdot K \ge 2{,}000{,}000$ MACs，中小矩阵自动走串行快路径避免同步开销），采用双轴自适应切分：大 $M$ 场景（$M \ge \text{threads} \times 4$）沿 `M` 维按 4 行对齐切分，写入完全连续独占行；大 $N$ 小 $M$ 场景沿 `N` 维按 48 行（192B = 3×64B Cache Line，`LCM(16, 6, 8, 4)`）零拷贝切分，彻底消除多核缓存行伪共享并与单线程保持 100% 位精确一致。

### 5 级 CPU SIMD 汇编后端与多语言能力

- **完整 3 级 ARM64 汇编后端（`i8mm` → `neon` → `neon-base` → `generic`）**：
  - **`i8mm`**（ARMv8.6-A `FEAT_I8MM`）：基于 `SMMLA`（`0x4e80a400`，`2×8 × 8×2 → 2×2` = **32 MAC/指令**，2× 于 `SDOT`）的 `4×4` 寄存器分块微内核，零水平归约开销，充分发挥 Apple M2+/M3/M4、AWS Graviton 3/4 与 Neoverse N2/V1/V2 算力。
  - **`neon`**（ARMv8.2-A `FEAT_DotProd`）：`4×4` `SDOT` 微内核（16 MAC/指令，16 个 V 累加器零溢出，权重复用率 4×），适配 Apple M1、Graviton 2、Neoverse N1 等处理器。
  - **`neon-base`**（ARMv8.0-A 基线 NEON 兜底）：采用 `SMULL`/`SMLAL` + `SADALP` 实现零溢出矢量乘累加，覆盖无 `DotProd` 的老款 ARMv8.0 设备（如 Cortex-A53 / Raspberry Pi 3），避免回退至标量 Go。
- **x86-64 融合汇编与全算子 SIMD 加速（`avx512` → `avx2` → `generic`）**：
  - **`avx512`**：`4×6` 融合 GEMM / `1×8` 融合 GEMV `VPDPBUSD` 微内核（`^0x80` 激活量化 + `ColSum` 零点补偿，权重复用率 4×）。
  - **`avx2`**：`2×4` 融合 GEMM / `1×4` 融合 GEMV `VPABSB`+`VPSIGNB`+`VPMADDUBSW` 零饱和微内核（权重/激活钳位 `[-127, 127]`，权重复用率 2×）。
  - **全热路径 x86 SIMD 算子**：全面加速 **`QuantizeF32`**、**`LayerNorm`**、**`ReLU`**、**`DotF32`** 与 **`AxpyF32`**，配合高精度 `FastExpF32`（最大相对误差 `2.6e-7`）与 `FastSigmoidF32`。
- **x86-64 宿主机 QEMU ARM64 三级 ISA 自动验证**：
  - `scripts/test_arm64_qemu.sh` 自动交叉编译 `CGO_ENABLED=0 GOOS=linux GOARCH=arm64` 测试与推理二进制，并通过 `qemu-aarch64-static` 依次在 `-cpu max`（`i8mm`）、`-cpu neoverse-n1`（`neon`）与 `-cpu cortex-a53`（`neon-base`）下运行内核单测与端到端 `en → de` 冒烟测试。
- **Batched Beam Search、零 GC Workspace 池与 118 语种多语言能力**：
  - 支持连续微批 Greedy、单句 Greedy 与带 Marian 长度归一化、早停及写时按需状态克隆的 Beam Search；`sync.Pool` 复用 Encoder/Decoder `Workspace` 与 Cross-Attention KV Cache 缓冲。
  - `internal/hub` 支持全部 118 个 Firefox 语种对自动发现、联合/分离词表、绑定/非绑定嵌入权重、**自动两跳英语 Pivot 路由**（如 `zh → de`）及纯 Go 一键下载解压；`internal/splitter` 在 CJK → 拉丁语跨句拼接时自动补入单个空格。

## 目录结构

```text
bergamot-go/
├── docs/
│   └── ARCHITECTURE.md       # 系统架构、二进制格式、5 级 SIMD 数学证明与 v7 三级并发设计
├── cmd/translate/            # CLI、HTTP JSON 翻译服务与 DynamicBatcher 请求合批
├── internal/
│   ├── kernels/              # 5 级 CPU SIMD 汇编内核 + parallel.go 零伪共享并行 + 基准测试
│   ├── marian/               # Marian v1 二进制权重与 YAML 配置解析
│   ├── spm/                  # 纯 Go SentencePiece Unigram 分词器
│   ├── shortlist/            # 二进制 Lexical Shortlist 解析
│   ├── splitter/             # 多语言分句与段落重组（含 CJK->Latin 智能空格）
│   ├── hub/                  # 118 语种模型发现、下载与英语 Pivot 路由
│   ├── model/                # Encoder / SSRU Decoder / TranslateBatchGreedy / Workspace / Beam Search
│   └── engine/               # 多语言懒加载缓存 + 常驻 Worker Pool + LPT 长度排序调度
└── scripts/
    ├── download_model.sh     # 模型下载脚本
    └── test_arm64_qemu.sh    # QEMU ARM64 三级 ISA 自动测试与端到端冒烟脚本
```

## 作为 Go 库使用

在 Go 1.24.1 或更高版本的项目中运行 `go get github.com/AvrovaDonz2026/bergamot-go@main`。包名为 `bergamot`，支持 `CGO_ENABLED=0`，无需安装 C 库。

```go
package main

import (
	"fmt"
	"log"

	"github.com/AvrovaDonz2026/bergamot-go"
)

func main() {
	eng, err := bergamot.New(bergamot.Config{ModelsDir: "./model_data", AutoDownload: true})
	if err != nil {
		log.Fatal(err)
	}
	defer eng.Close()

	result, err := eng.Translate("en", "de", "Hello, world!")
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Println(result.Text)
}
```

模型按需加载并缓存。离线使用时将模型放在 `./model_data` 下，省略 `AutoDownload` 即可。多个 goroutine 可以复用同一个引擎。`eng.TranslateBatch("en", "de", []string{"Hello!", "Good morning."})` 按输入顺序返回 `[]*bergamot.Result` 和错误。所有翻译结束后再调用 `Close()`。

## 构建与打包

Build 工作流分别提供 Linux AMD64 和 ARM64 的命令行程序与 C 库。库包含 `libbergamot.so`、`libbergamot.a`、`libbergamot.h` 和 C 示例。构建、链接和模型目录设置见 [BUILD.md](BUILD.md)。

## 快速开始

### 1. 纯 Go 静态编译 / 交叉编译

```bash
# 本机编译
CGO_ENABLED=0 go build -o translate ./cmd/translate

# 交叉编译到 ARM64 (Apple Silicon / Linux ARM64)
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -o translate-darwin-arm64 ./cmd/translate
CGO_ENABLED=0 GOOS=linux  GOARCH=arm64 go build -o translate-linux-arm64  ./cmd/translate
```

### 2. 多语言翻译 CLI（自动下载 + Pivot 路由 + 连续微批）

```bash
# 直接翻译（缺失模型时加 -download 自动从镜像拉取并解压）
./translate -models-dir ./model_data -from zh -to en -download -workers 4 -batch-size 4 -bench \
  -text "你好，世界！这是一个纯Go编写的高性能离线翻译推理引擎。"

# 任意非英语语种对自动走两跳英语 Pivot（zh-Hans -> en -> de），支持 stdin 批量文本流式翻译
./translate -models-dir ./model_data -from zh -to de -download -workers 8 -batch-size 4 -bench < input.txt
```

### 3. 启动多核 HTTP 翻译服务（含请求级 DynamicBatcher）

```bash
./translate -models-dir ./model_data -backend auto -download \
  -workers 8 -batch-size 4 -max-batch 32 -batch-wait 5ms -serve :8080

curl -X POST http://127.0.0.1:8080/translate \
  -H 'Content-Type: application/json' \
  -d '{"from":"zh","to":"de","text":"纯Go推理引擎在CPU上运行得非常快。"}'
```

常用并发调优参数说明：
- `-workers`：常驻句级 Worker goroutine 数量（默认 `runtime.NumCPU()`）。
- `-batch-size`：单个 Worker 内部连续微批解码大小（推荐 `4`，直接命中 `4×6`/`4×4` GEMM 微内核）。
- `-max-batch`：HTTP `DynamicBatcher` 单次合并的最大并发请求数。
- `-batch-wait`：HTTP `DynamicBatcher` 聚合并发请求的最大等待窗口（如 `2ms`–`5ms`）。

### 4. 运行测试、QEMU ARM64 跨架构验证与微内核基准

```bash
# 离线单元测试（不需要模型）
CGO_ENABLED=0 go test -short ./...

# 完整测试还需要英德和中英模型。已有模型可将 BERGAMOT_TEST_MODELS 设为 model_data 的绝对路径。
bash scripts/download_model.sh
bash scripts/download_model.sh model_data/zh-Hans-en zh-Hans-en
CGO_ENABLED=0 go test ./...

# 算子级零伪共享并行测试与多核加速基准
CGO_ENABLED=0 go test -v -bench=BenchmarkParallelMatMulI8 ./internal/kernels/...

# 全量内核微基准
CGO_ENABLED=0 go test -bench=. ./internal/kernels/...

# 在 x86-64 宿主机上通过 QEMU 验证全部 3 级 ARM64 ISA (max / neoverse-n1 / cortex-a53)
bash scripts/test_arm64_qemu.sh

# 若模型位于自定义目录，可传入路径以同时执行 ARM64 端到端 en -> de 冒烟测试
bash scripts/test_arm64_qemu.sh ./model_data
```
