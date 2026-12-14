# bergamot-go (v4)

纯 Go（`CGO_ENABLED=0`）实现的 **Firefox Translations（Bergamot / Marian NMT）** 多语言专用 CPU 推理引擎，内置 **5 级 CPU SIMD 汇编后端矩阵**（x86-64 `avx512` / `avx2` + ARM64 完整 3 级 `i8mm` / `neon` / `neon-base`）、118 语种自动发现与英语 Pivot 路由、多核并发分句工作池、轻量 HTTP JSON 服务以及 QEMU 跨架构自动化验证。

> 📖 **完整架构与底层原理详解请阅读：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**（涵盖模块分层与端到端数据流、Marian/SentencePiece/Shortlist 二进制格式、Transformer+SSRU 计算图、5 级 SIMD 后端的数学证明与寄存器分块、QEMU ARM64 验证流程、并发内存池及二次开发指南）。

## v4 核心升级

- **完整 3 级 ARM64 汇编后端（`i8mm` → `neon` → `neon-base` → `generic`）**：
  - **`i8mm`**（ARMv8.6-A `FEAT_I8MM`）：基于 `SMMLA`（`0x4e80a400`，`2×8 × 8×2 → 2×2` = **32 MAC/指令**，2× 于 `SDOT`）的 `4×4` 寄存器分块微内核，零水平归约开销，充分发挥 Apple M2+/M3/M4、AWS Graviton 3/4 与 Neoverse N2/V1/V2 算力。
  - **`neon`**（ARMv8.2-A `FEAT_DotProd`）：`4×4` `SDOT` 微内核（16 MAC/指令，16 个 V 累加器零溢出，权重复用率 4×），适配 Apple M1、Graviton 2、Neoverse N1 等处理器。
  - **`neon-base`**（ARMv8.0-A 基线 NEON 兜底）：采用 `SMULL`/`SMLAL` + `SADALP` 实现零溢出矢量乘累加，覆盖无 `DotProd` 的老款 ARMv8.0 设备（如 Cortex-A53 / Raspberry Pi 3），避免回退至标量 Go。
- **x86-64 全算子 SIMD 加速（`avx512` → `avx2` → `generic`）**：
  - **`avx512`**：`4×4` `VPDPBUSD` 微内核（16 个 ZMM 累加器，每轮 **1,024 MAC**，权重复用率 4×，`^0x80` 激活量化 + `ColSum` 零点补偿）。
  - **`avx2`**：`2×4` `VPABSB`+`VPSIGNB`+`VPMADDUBSW` 零饱和微内核（权重/激活钳位 `[-127, 127]`，权重复用率 2×）。
  - **全热路径 x86 SIMD 算子**：全面加速 **`QuantizeF32`**、**`LayerNorm`**、**`ReLU`**、**`DotF32`** 与 **`AxpyF32`**，配合高精度 `FastExpF32`（最大相对误差 `2.6e-7`）与 `FastSigmoidF32`，消除归一化、激活与量化瓶颈。
- **x86-64 宿主机 QEMU ARM64 三级 ISA 自动验证**：
  - 新增 `scripts/test_arm64_qemu.sh`，自动交叉编译 `CGO_ENABLED=0 GOOS=linux GOARCH=arm64` 测试与推理二进制，并通过 `qemu-aarch64-static` 依次在 `-cpu max`（`i8mm`）、`-cpu neoverse-n1`（`neon`）与 `-cpu cortex-a53`（`neon-base`）下运行内核单测，且在存在 `model_data` 时自动执行 `en → de` 端到端冒烟测试。
- **Batched Beam Search、零 GC Workspace 池与 118 语种多语言能力**：
  - 支持 Greedy 与带 Marian 长度归一化、早停及写时按需状态克隆的 Beam Search；`sync.Pool` 复用 Encoder/Decoder `Workspace` 与 Cross-Attention KV Cache 缓冲。
  - SentencePiece 纯 Go 分词器支持空白规范化与 NMT-NFKC 预处理对齐；`internal/splitter` 在 CJK → 拉丁语跨句拼接时自动补入单个空格，保持 CJK → CJK 无空格拼接。
  - `internal/hub` 支持全部 118 个 Firefox 语种对自动发现、联合/分离词表、绑定/非绑定嵌入权重、**自动两跳英语 Pivot 路由**（如 `zh → de`）及纯 Go 一键下载解压；`cmd/translate` 提供单模型 CLI、多语言 CLI 与 `-serve :8080` HTTP JSON 服务。

## 目录结构

```text
bergamot-go/
├── docs/
│   └── ARCHITECTURE.md       # 系统架构、二进制格式、5 级 SIMD 数学证明与扩展指南
├── cmd/translate/            # CLI 与 HTTP JSON 翻译服务
├── internal/
│   ├── kernels/              # 5 级 CPU SIMD 汇编内核 (avx512/avx2/i8mm/neon/neon-base) + 分发 + 基准测试
│   ├── marian/               # Marian v1 二进制权重与 YAML 配置解析
│   ├── spm/                  # 纯 Go SentencePiece Unigram 分词器
│   ├── shortlist/            # 二进制 Lexical Shortlist 解析
│   ├── splitter/             # 多语言分句与段落重组（含 CJK->Latin 智能空格）
│   ├── hub/                  # 118 语种模型发现、下载与英语 Pivot 路由
│   ├── model/                # Encoder / SSRU Decoder / sync.Pool Workspace / Beam Search
│   └── engine/               # 多语言懒加载缓存 + 多核并发 Worker Pool
└── scripts/
    ├── download_model.sh     # 模型下载脚本
    └── test_arm64_qemu.sh    # QEMU ARM64 三级 ISA 自动测试与端到端冒烟脚本
```

## 快速开始

### 1. 纯 Go 静态编译 / 交叉编译

```bash
# 本机编译
CGO_ENABLED=0 go build -o translate ./cmd/translate

# 交叉编译到 ARM64 (Apple Silicon / Linux ARM64)
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -o translate-darwin-arm64 ./cmd/translate
CGO_ENABLED=0 GOOS=linux  GOARCH=arm64 go build -o translate-linux-arm64  ./cmd/translate
```

### 2. 多语言翻译（自动下载 + 自动 Pivot 路由）

```bash
# 直接翻译（缺失模型时加 -download 自动从镜像拉取并解压）
./translate -models-dir ./model_data -from zh -to en -download -bench \
  -text "你好，世界！这是一个纯Go编写的高性能离线翻译推理引擎。"

# 任意非英语语种对自动走两跳英语 Pivot（zh-Hans -> en -> de）
./translate -models-dir ./model_data -from zh -to de -download -bench \
  -text "你好，世界！这是一个纯Go编写的高性能离线翻译推理引擎。"
```

### 3. 启动多核 HTTP 翻译服务

```bash
./translate -models-dir ./model_data -backend auto -workers 8 -download -serve :8080

curl -X POST http://127.0.0.1:8080/translate \
  -H 'Content-Type: application/json' \
  -d '{"from":"zh","to":"de","text":"纯Go推理引擎在CPU上运行得非常快。"}'
```

### 4. 运行测试、QEMU ARM64 跨架构验证与微内核基准

```bash
# 离线单元测试（不需要模型）
CGO_ENABLED=0 go test -short ./...

# 完整测试还需要英德和中英模型。已有模型可将 BERGAMOT_TEST_MODELS 设为 model_data 的绝对路径。
bash scripts/download_model.sh
bash scripts/download_model.sh model_data/zh-Hans-en zh-Hans-en
CGO_ENABLED=0 go test ./...
CGO_ENABLED=0 go test -bench=. ./internal/kernels/...

# 在 x86-64 宿主机上通过 QEMU 验证全部 3 级 ARM64 ISA (max / neoverse-n1 / cortex-a53)
bash scripts/test_arm64_qemu.sh

# 若模型位于自定义目录，可传入路径以同时执行 ARM64 端到端 en -> de 冒烟测试
bash scripts/test_arm64_qemu.sh ./model_data
```
