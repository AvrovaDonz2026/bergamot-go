# bergamot-go

`bergamot-go` 是 Firefox Translations（Bergamot / Marian NMT）模型的纯 Go CPU 推理实现，可在 `CGO_ENABLED=0` 下构建。仓库包含 CLI、HTTP JSON 服务和 Go 库接口。它支持 x86-64 与 ARM64 的 SIMD 后端、按需加载本地模型、多语种模型发现，以及缺少直连模型时经英语 Pivot 翻译。

架构、模型格式、后端选择和并发实现见[架构说明](docs/ARCHITECTURE.md)。参数与测量数据依赖硬件、模型、文本长度和并发模式，下面的性能提示只代表文中明确描述的本机测试。

## 并发与性能

引擎使用常驻 worker pool 调度分句，并按源句长度降序分配工作。`BatchSize` 控制每个 worker 一次进行贪心微批解码的句子数。默认值为 4，且受句子总数和 Worker 数量限制。它会影响吞吐和输出，建议针对实际模型与文本测量后设置。

一次本机实测使用 AMD Ryzen 5 3500C、AVX2、英语到德语模型和 16 句文档。2 workers 下，微批大小 1/2/4/8 的吞吐中位数分别约为 367/481/591/477 token/s。每个配置运行三轮，每轮处理 3 个文档。该输入上大小 4 快于 2 和 8，因此保留默认值 4。结果只代表这台机器与该模型、输入。此前 8-worker 测量中的 2/4/8 受调度上限影响，实际批大小均为 2，不能用于比较这几种配置。其他 CPU、模型、语言对或服务负载应重新测量。

CLI 的 `-workers` 和 `-batch-size`、Go 库的 `Config.Workers` 和 `Config.BatchSize` 可按实际负载调节。HTTP `-max-batch` 与 `-batch-wait` 控制并发请求聚合，会额外增加等待时间。

## 功能

### 并发调度与矩阵内核

1. **HTTP 请求聚合（`DynamicBatcher`）**：服务可在 `-batch-wait` 时间窗内合并同语种对的并发请求。等待时间与批次上限由 `-batch-wait` 和 `-max-batch` 控制，延迟与吞吐取决于并发流量。
2. **句级工作调度（`Engine`）**：常驻 Worker Pool 处理分句任务，按源句长度降序排列以减少负载不均。Greedy 模式可使用 `-batch-size` 进行微批解码。微批设置会影响吞吐和生成结果，应在目标环境测量。
3. **并行矩阵工具（`kernels.ParallelMatMulI8`）**：仓库提供可供内部调用和测试的并行矩阵乘函数。它目前未接入 `Engine` 的推理路径，不能据此推断常规翻译会使用算子级并行。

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
- **Batched Beam Search、Workspace 复用与多语种路由**：
  - 支持连续微批 Greedy、单句 Greedy 与带 Marian 长度归一化、早停及写时按需状态克隆的 Beam Search；`sync.Pool` 复用 Encoder/Decoder `Workspace` 与 Cross-Attention KV Cache 缓冲。
  - `internal/hub` 支持全部 118 个 Firefox 语种对自动发现、联合/分离词表、绑定/非绑定嵌入权重、**自动两跳英语 Pivot 路由**（如 `zh → de`）及纯 Go 一键下载解压；`internal/splitter` 在 CJK → 拉丁语跨句拼接时自动补入单个空格。

## 目录结构

```text
bergamot-go/
├── docs/
│   └── ARCHITECTURE.md       # 系统架构、二进制格式、5 级 SIMD 数学证明与 v7 三级并发设计
├── cmd/translate/            # CLI、HTTP JSON 翻译服务与 DynamicBatcher 请求合批
├── internal/
│   ├── kernels/              # CPU SIMD 汇编内核、独立并行矩阵工具与基准测试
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
  -workers 8 -batch-size 4 -max-batch 8 -batch-wait 2ms -serve :8080

curl -X POST http://127.0.0.1:8080/translate \
  -H 'Content-Type: application/json' \
  -d '{"from":"zh","to":"de","text":"纯Go推理引擎在CPU上运行得非常快。"}'
```

常用并发调优参数说明：
- `-workers`：常驻句级 Worker goroutine 数量（默认 `runtime.NumCPU()`）。
- `-batch-size`：单个 Worker 内部贪心微批大小（默认 `4`）。大小 `1` 关闭微批。较大批次可能提升部分负载的吞吐，也可能改变译文，应基于目标负载测量。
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

# 独立并行矩阵工具的正确性测试与基准
CGO_ENABLED=0 go test -v -bench=BenchmarkParallelMatMulI8 ./internal/kernels/...

# 全量内核微基准
CGO_ENABLED=0 go test -bench=. ./internal/kernels/...

# 在 x86-64 宿主机上通过 QEMU 验证全部 3 级 ARM64 ISA (max / neoverse-n1 / cortex-a53)
bash scripts/test_arm64_qemu.sh

# 若模型位于自定义目录，可传入路径以同时执行 ARM64 端到端 en -> de 冒烟测试
bash scripts/test_arm64_qemu.sh ./model_data
```
