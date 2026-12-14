# bergamot-go (v3)

纯 Go（`CGO_ENABLED=0`）实现的 **Firefox Translations（Bergamot / Marian NMT）** 多语言专用 CPU 推理引擎，内置 **x86-64 AVX-512 VNNI**、**x86-64 AVX2** 与 **ARM64 NEON DotProd (`SDOT`)** 三套汇编 SIMD 后端、118 语种自动发现与英语 Pivot 路由、多核并发分句工作池以及轻量 HTTP JSON 服务。

> 📖 **完整架构与底层原理详解请阅读：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**（涵盖模块分层与端到端数据流、Marian/SentencePiece/Shortlist 二进制格式、Transformer+SSRU 计算图、三大 SIMD 后端的数学证明与寄存器分块、并发内存池及二次开发指南）。

## v3 核心升级

- **SIMD 量化与寄存器分块 GEMM 微内核（大幅削减权重访存带宽）**：
  - `avx512`（`amd64`）：`4×4` `VPDPBUSD` 微内核（16 个 ZMM 累加器，每轮 **1,024 MAC**，权重复用率 4×），配合 `^0x80` 激活量化与预计算 `ColSum` 零点补偿。
  - `avx2`（`amd64`）：`2×4` `VPABSB`+`VPSIGNB`+`VPMADDUBSW` 微内核（权重/激活钳位 `[-127, 127]` 保证零 `int16` 饱和溢出，权重复用率 2×）。
  - `neon`（`arm64`）：`4×4` ARMv8.2-A `SDOT` 微内核（16 个 V 累加器，原生有符号乘累加，零寄存器溢出，权重复用率 4×）。
- **SIMD F32 注意力与快速超越函数**：
  - `DotF32` / `AxpyF32`（AVX-512 / AVX2 / NEON FMA 汇编），加速 Encoder Self-Attention 与 Decoder Cross-Attention（最高 **13.4×** 提速）。
  - `FastExpF32`（最大相对误差 `2.6e-7`）与 `FastSigmoidF32`，加速 Softmax 与 SSRU 遗忘门。
- **Batched Beam Search 与零 GC Workspace 池**：
  - 支持 Greedy 与带 Marian 长度归一化、早停及写时按需状态克隆的 Beam Search（支持束级批处理复用权重）。
  - `sync.Pool` 复用 Encoder/Decoder `Workspace` 与 Cross-Attention KV Cache 缓冲，推理期低 GC 压力且天然并发安全。
- **文本规范化与 CJK → 拉丁语跨句智能空格**：
  - SentencePiece 纯 Go 分词器支持空白规范化与 NMT-NFKC 预处理对齐。
  - `internal/splitter` 修复 CJK 原文（如 `。！？` 后无空格）译为英文/德文等拉丁语系时的粘连问题，`Join` 自动在拉丁相邻句间补入单个空格，同时保持 CJK → CJK 无空格拼接。
- **全量多语言支持（适配全部 118 个 Firefox 语种对）**：
  - 支持联合词表（`vocab.*.spm`）与分离词表（`srcvocab.*.spm` + `trgvocab.*.spm`），同时兼容绑定与非绑定嵌入权重（`Wemb` / `encoder_Wemb` / `decoder_Wemb` / `decoder_ff_logit_out_W`）。
  - `internal/hub`：语言别名归一化（`zh`→`zh-Hans` 等）、本地自动发现、**自动两跳英语 Pivot 路由**（如 `zh → de` 自动串联 `zh-Hans-en` + `en-de`）、纯 Go 一键下载解压模型。
  - `cmd/translate`：支持单模型 CLI、多语言自动路由 CLI 及 `-serve :8080` 纯 Go HTTP JSON API 服务。

## 目录结构

```text
bergamot-go/
├── docs/
│   └── ARCHITECTURE.md      # 系统架构、二进制格式、SIMD 数学证明与扩展指南
├── cmd/translate/           # CLI 与 HTTP JSON 翻译服务
├── internal/
│   ├── kernels/             # AVX-512 / AVX2 / ARM64 NEON 汇编内核 + 分发 + 基准测试
│   ├── marian/              # Marian v1 二进制权重与 YAML 配置解析
│   ├── spm/                 # 纯 Go SentencePiece Unigram 分词器
│   ├── shortlist/           # 二进制 Lexical Shortlist 解析
│   ├── splitter/            # 多语言分句与段落重组（含 CJK->Latin 智能空格）
│   ├── hub/                 # 118 语种模型发现、下载与英语 Pivot 路由
│   ├── model/               # Encoder / SSRU Decoder / sync.Pool Workspace / Beam Search
│   └── engine/              # 多语言懒加载缓存 + 多核并发 Worker Pool
└── scripts/
    └── download_model.sh    # 模型下载脚本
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

### 4. 运行测试与微内核基准

```bash
CGO_ENABLED=0 go test ./...
CGO_ENABLED=0 go test -bench=. ./internal/kernels/...
```
