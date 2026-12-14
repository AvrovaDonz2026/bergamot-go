# bergamot-go 架构设计文档

本文档全面阐述 **bergamot-go (v7)** —— 纯 Go（`CGO_ENABLED=0`）实现的 Firefox Translations（Bergamot / Marian NMT）CPU 离线神经机器翻译推理引擎的整体架构、二进制协议、计算图、**5 级 CPU SIMD 汇编后端矩阵**（x86-64 `avx512`/`avx2` + ARM64 `i8mm`/`neon`/`neon-base`）的数学证明、QEMU 跨架构验证体系、**v7 三级多线程并发架构**（请求级动态批处理 + 句级 LPT/连续微批常驻工作池 + 算子级零伪共享 `ParallelMatMulI8`）及二次开发指南。

---

## 1. 系统总览与设计原则

### 1.1 为什么纯 Go（`CGO_ENABLED=0`）适合 Firefox / Bergamot 模型

Firefox Translations（基于 Bergamot Project 与 Marian NMT）的蒸馏学生模型具有高度紧凑的架构特征：典型参数量仅 **15M–40M**（如 6 层 Transformer Encoder + 2 层 SSRU Decoder，`DimEmb=512`，`DimFFN=2048` 或 `1024`，`Heads=8`），且所有线性层权重均已在导出阶段完成 `int8`（`intgemm8`）对称量化，并配套词表裁剪（BinaryShortlist）。

对于此类轻量级 CPU 推理负载，传统 C++/CGo 绑定方案往往面临跨平台交叉编译工具链复杂（`glibc`/`musl`/macOS SDK 依赖）、CGo 每次边界调用约 40–100ns 的栈切换开销以及内存生命周期割裂等问题。采用 **纯 Go + Go Plan 9 汇编内核（`CGO_ENABLED=0`）** 带来以下工程优势：

1. **零 CGo 单二进制静态交付**：无需 C++ 编译器、ONNX Runtime 或 SentencePiece C++ 库，单条 `CGO_ENABLED=0 GOOS=... GOARCH=... go build` 即可产出静态可执行文件，一键交叉编译至 Linux/macOS/Windows 的 `amd64` 与 `arm64` 平台。
2. **原生汇编直达硬件峰值**：通过 Go 汇编（`.s`）+ `//go:noescape` 直接调用 x86-64 **AVX-512 VNNI**（`4×6` 融合 GEMM / `1×8` 融合 GEMV）、**AVX2**（`2×4` 融合 GEMM / `1×4` GEMV）与 ARM64 **I8MM (`SMMLA`)**、**NEON DotProd (`SDOT`)**、**ARMv8.0 NEON Baseline (`SMULL`/`SMLAL` + `SADALP`)** 指令，调用开销等同于普通函数调用（无 CGo 调度器切换），寄存器分块微内核可逼近 CPU 内存带宽与 MAC 吞吐极限。
3. **三级多线程并发架构兼顾高吞吐与低延迟**：v7 构建了从 HTTP 入口到最底层矩阵算子的三级并行体系——入口层 `DynamicBatcher` 动态合并并发请求；引擎层常驻 Worker Pool 通过 **LPT 长度排序 + `M=4` 连续微批解码（Continuous Batching）** 满载命中 `4×6`/`4×4`/`2×4` GEMM 微内核并消除长尾；算子层 `ParallelMatMulI8` 针对超大单矩阵提供 `M`/`N` 双轴缓存行对齐并行（零伪共享）。
4. **极简依赖面**：全仓库除 `golang.org/x/sys/cpu`（用于运行时 CPU 指令集探测）外零外部依赖；Marian `.bin`、SentencePiece Protobuf、BinaryShortlist、gzip 模型下载与 HTTP 服务全部由 Go 标准库与自研解析器完成。

---

## 2. 模块分层与端到端数据流

### 2.1 分层架构图

```mermaid
flowchart TD
    subgraph Entry["入口层 (cmd/translate)"]
        CLI["单模型 / 多语言 CLI (-workers, -batch-size)"]
        HTTP["HTTP JSON 服务 (/translate, /health)"]
        BATCH["L1: DynamicBatcher 请求级动态批处理 (-max-batch, -batch-wait)"]
    end

    subgraph Orchestration["调度与路由层"]
        ENG["L2: internal/engine (常驻 Worker Pool + LPT 长度排序 + 懒加载缓存)"]
        HUB["internal/hub (118 语种发现 + 两跳英语 Pivot + 纯 Go 下载)"]
        SPL["internal/splitter (CJK/拉丁无损分句 + CJK->Latin 自动补空格)"]
    end

    subgraph Inference["推理核心层 (internal/model)"]
        TR["Translator (SrcTokenizer / TrgTokenizer + Shortlist)"]
        ENC["Encoder (6 层 Post-Norm Transformer)"]
        DEC["Decoder (N 层 SSRU + Cross-Attention + FFN)"]
        SEARCH["TranslateBatchGreedy (M=4 连续微批) / Greedy / Batched Beam Search"]
        POOL["sync.Pool Workspace (EncoderScratch + EncoderCache + DecoderScratch)"]
    end

    subgraph Parsers["格式解析层"]
        MAR["internal/marian (Marian v1 .bin + YAML 配置)"]
        SPM["internal/spm (Protobuf Wire + Trie + Viterbi 分词)"]
        SL["internal/shortlist (BinaryShortlist CSR 裁剪)"]
    end

    subgraph Kernels["底层计算内核 (internal/kernels: 5 级 SIMD + L3 算子并行)"]
        PMM["L3: ParallelMatMulI8 (M 4行对齐 / N 48行=192B 零伪共享并行)"]
        DISP["CPU 特性探测与动态分发 (dispatch_*.go)"]
        AVX512["x86-64 avx512 (VNNI 4x6 GEMM / 1x8 GEMV + SIMD F32)"]
        AVX2["x86-64 avx2 (2x4 零饱和 GEMM / 1x4 GEMV + SIMD F32)"]
        I8MM["ARM64 i8mm (ARMv8.6 SMMLA 4x4, 32 MAC/指令)"]
        NEON["ARM64 neon (ARMv8.2 SDOT 4x4, 16 MAC/指令)"]
        NEONBASE["ARM64 neon-base (ARMv8.0 SMULL/SMLAL + SADALP)"]
        GEN["generic 纯 Go 参考回退后端"]
    end

    CLI --> ENG
    HTTP --> BATCH
    BATCH --> ENG
    CLI -. "单模型直连" .-> TR
    ENG --> HUB
    ENG --> SPL
    ENG --> TR
    HUB --> MAR
    HUB --> SPM
    HUB --> SL
    TR --> MAR
    TR --> SPM
    TR --> SL
    TR --> ENC
    ENC --> DEC
    DEC --> SEARCH
    ENC -. "借用/归还" .-> POOL
    DEC -. "借用/归还" .-> POOL
    ENC --> PMM
    DEC --> PMM
    PMM --> DISP
    DISP --> AVX512
    DISP --> AVX2
    DISP --> I8MM
    DISP --> NEON
    DISP --> NEONBASE
    DISP --> GEN
```

### 2.2 端到端数据流（以 `zh -> de` 为例）

1. **接入与请求聚合**：
   - CLI 模式直接调用 `engine.Engine.Translate`；
   - HTTP 服务模式中，`POST /translate` 经 **`DynamicBatcher`** 按语种对在 `-batch-wait` 微秒/毫秒时间窗内将并发请求聚合成批（上限 `-max-batch`），再统一提交至 `Engine`。
2. **路由解析与懒加载**：`hub.NormalizeLang` 将 `"zh"` 归一化为 `"zh-Hans"`；`hub.ResolveRoute` 优先探测本地直连目录 `zh-Hans-de`，缺失时自动降级为两跳英语 Pivot 路由 `[zh-Hans-en, en-de]`（启用 `-download` 时经 `loadMu` 互斥拉取并原子解压）。`Engine.getOrLoadTranslator` 通过 Double-Checked Locking 懒加载并缓存每跳的 `*model.Translator`。
3. **分句、LPT 排序与常驻工作池调度**：`splitter.Split` 按段落换行与 CJK/拉丁句末标点切分为 `[]Segment`（跳过缩写、小数与 URL）。`Engine` 按句长降序（LPT，Longest Processing Time First）排序，将相近长度的句子分组送入常驻 Worker Pool，防止长句滞后形成长尾瓶颈。
4. **连续微批推理流水线**（每个 Worker 内同步串联 Pivot 各跳）：
   - `spm.Tokenizer.Encode` 执行文本规范化与 Trie + Viterbi 动态规划分词，并在末尾追加源端 `EOS`。
   - 若启用 Shortlist，`shortlist.Shortlist.Filter` 聚合微批内候选目标词表索引 `activeIdx`（并确保包含目标端 `EOS`）。
   - 从 `Model.wsPool` 借用 `*Workspace`，执行 `encodeWithWorkspace` 与 `prepareEncoderCacheWithWorkspace` 预计算 Cross-Attention `K`/`V`。
   - 在 Greedy 模式下，当微批包含多条相近长度句子时（默认 `-batch-size 4`），调用 **`TranslateBatchGreedy`** 将 `M=4` 句打包送入融合 GEMM 微内核（`4×6`/`4×4`/`2×4`），每步一旦某句生成 `trgEOS` 即刻退出活跃集（Continuous Batching）；Beam 模式走 `decodeBeamWithWorkspace`。
   - 归还 `Workspace` 至 `sync.Pool`，调用 `TrgTokenizer.Decode` 还原为 UTF-8 字符串。
5. **译文重组**：`splitter.Join` 按原始索引还原所有段落换行与空白；针对原文为 CJK（`TrailingSep == ""`）而译文为拉丁语系的相邻句，自动在句末 ASCII 标点/字母与下句首拉丁字符间插入单个空格 `" "`，保持 CJK → CJK 无空格拼接。

---

## 3. 模型与二进制格式详解

### 3.1 Marian v1 `.bin` 二进制布局与 256B 对齐

`internal/marian/binary.go` 实现了零依赖的 Marian v1 二进制解析器。文件采用小端序（Little-Endian），物理结构如下：

```text
+-------------------------------------------------------------------+
| Header Preamble (16 bytes)                                        |
|   uint64 version    = 1                                           |
|   uint64 numHeaders = H                                           |
+-------------------------------------------------------------------+
| Raw Headers Table (H * 32 bytes)                                  |
|   For i in 0..H-1:                                                |
|     uint64 nameLen   // 含末尾 '\0' 的名称字节长度                |
|     uint64 dtype     // 0x0101=int8, 0x0404=float32, 0x4101=intgemm8
|     uint64 shapeLen  // 维度数                                    |
|     uint64 dataLen   // 张量数据区字节数（含尾部对齐/QuantMult）  |
+-------------------------------------------------------------------+
| Names Block:  concat(name_0, ..., name_{H-1})                     |
| Shapes Block: concat(int32[shapeLen_0], ..., int32[shapeLen_{H-1}])
+-------------------------------------------------------------------+
| Alignment Padding (用于使数据区起始偏移对齐到 256 字节边界)        |
|   uint64 padLen                                                   |
|   byte[padLen] padding                                            |
+-------------------------------------------------------------------+
| Tensor Data Block: concat(data_0, ..., data_{H-1})                |
|   每个张量数据段在 Marian 导出时同样按 256B 对齐以支持 mmap/SIMD  |
+-------------------------------------------------------------------+
```

其中名为 `"special:model.yml"`（`DTypeInt8 = 0x0101`）的特殊张量存储了模型超参 YAML 文本，由 `internal/marian/config.go` 的轻量解析器提取 `enc-depth`、`dec-depth`、`dim-emb`、`transformer-dim-ffn`、`transformer-heads`、`dim-vocabs`、`dec-cell`、`transformer-ffn-activation`、`tied-embeddings-all` 与 `output-omit-bias`。

### 3.2 `0x4101 intgemm8` 尾部缩放系数与 `Wemb_QuantMultA` 特例

- **权重张量（`DTypeIntGemm8 = 0x4101`）**：数据区前 `nElem` 字节为有符号 `int8` 量化权重；紧随 `nElem` 字节之后的 4 字节（`raw[nElem : nElem+4]`）存储一个小端 `float32` 标量 `QuantMult`（即 $Q_B$），反量化关系为 $W \approx W_q / Q_B$。
- **静态激活缩放系数（`*_QuantMultA`）**：每个量化线性层权重 `name` 可配套一个标量 `DTypeFloat32` 张量 `name + "_QuantMultA"`（`nElem == 1`），存储训练后校准得到的静态激活量化乘子 $Q_A$。推理时若 `QuantMultA > 0` 则使用静态量化，否则在 `QuantizeF32` 中按行动态计算 $Q_A = 127.0 / \max_k |x_k|$。
- **嵌入层与输出投影特例（`Wemb` / `Wemb_QuantMultA`）**：
  - 在 `tied-embeddings-all: true` 模型中，源嵌入、目标嵌入与输出投影共享同一张 `Wemb` 张量（形状 `[VocabSize, DimEmb]`）；此时嵌入查表缩放系数为 `Scale = sqrt(DimEmb) / Wemb.QuantMult`，而输出投影 `OutProj` 则通过 `mf.GetQuantMultA("Wemb")` 查得 `Wemb_QuantMultA` 作为解码器隐状态的静态量化乘子。
  - 在分离词表/非绑定模型（如 `zh-Hans-en`、`ja-en`）中，`model.New` 自动识别 `encoder_Wemb`、`decoder_Wemb` 以及可选的独立输出权重 `decoder_ff_logit_out_W`（并检测其形状是 `[DimEmb, TrgVocab]` 还是 `[TrgVocab, DimEmb]` 以决定是否转置打包）。

### 3.3 SentencePiece Protobuf Wire 格式与 Viterbi 分词

`internal/spm/spm.go` 直接解析 `.spm`（`ModelProto`）二进制 Wire 格式，不引入任何 protobuf 代码生成依赖：

- **Wire 解析**：支持 Varint（wire type `0`）、64-bit（`1`）、Length-delimited（`2`）与 32-bit（`5`），提取顶层字段：
  - Field `1`：`repeated SentencePiece`（子字段 `1=piece`, `2=score (float32)`, `3=type (Normal/Unknown/Control/UserDefined/Unused/Byte)`）。
  - Field `2`：`TrainerSpec`（`35=byte_fallback`, `40=unk_id`, `41=bos_id`, `42=eos_id`, `43=pad_id`, `44=unk_surface`）。
  - Field `3`：`NormalizerSpec`（`3=add_dummy_prefix`, `4=remove_extra_whitespaces`, `5=escape_whitespaces`）。
- **文本归一化与 Trie + Viterbi 分词**：
  - 预处理阶段完成空白折叠、首部虚拟空格（`▁`, `U+2581`）与空格转义（及 NMT-NFKC 规范化扩展点）。
  - 加载时将所有 `Normal` 与 `UserDefined`（得分固定 `0.0`）词条构建为按字节索引的前缀树（`trieNode`），并将 `<0x00>`–`<0xFF>` 映射到 `byteTokens[256]`。
  - `Encode` 在 UTF-8 字节边界上执行 $O(L \cdot \bar{w})$ 的 Viterbi 动态规划：每个字符起点沿 Trie 枚举全部前缀转移，未匹配单字符时使用 `unkScore = minScore - 10.0` 回退，回溯阶段按 `hasByteFallback` 展开为字节 token 或合并连续 `UNK`。

### 3.4 BinaryShortlist CSR 词表裁剪结构

解码器末层的全词表投影（如 `DimEmb=512 -> Vocab=32000`）通常占解码总算力的 60% 以上。`internal/shortlist/shortlist.go` 解析 Marian `lex.*.s2t.bin` 文件，其采用压缩稀疏行（CSR）结构：

```text
+---------------------------------------------------------------+
| 48-byte Header (6 * uint64 LE)                                |
|   Magic0, Magic1, FirstNum, BestNum, w2oSize, o2wSize         |
+---------------------------------------------------------------+
| wordToOffset    : uint64[w2oSize]   // 源词 ID -> CSR 起始偏移 |
| offsetToWordIds : uint32[o2wSize]   // 候选目标词 ID 扁平数组  |
+---------------------------------------------------------------+
```

对输入句子 `srcTokens`，`Filter` 始终保留高频基础词 `[0 .. FirstNum-1]`，并合并每个源 token 在 `offsetToWordIds[wordToOffset[tok] : wordToOffset[tok+1]]` 中的候选目标词 ID，去重排序后生成紧凑的 `activeIdx`（典型长度仅 **300–1,500**，相比 32,000 全词表计算量削减 **20×–100×**）。

---

## 4. Transformer + SSRU 计算图与批处理解码

### 4.1 6 层 Post-Norm Encoder

对长度为 $S$ 的源 token 序列（含末尾 `EOS`）：
1. **词嵌入与分段正弦位置编码**：
   $$x_t^{(0)} = \text{SrcEmb}[\text{tok}_t] \cdot \sqrt{D} + \text{PE}(t)$$
   Marian 采用**分段式**正弦位置编码（`buildSinusoidalPosEnc`），而非交错式：前半段 `[0 .. D/2-1]` 全为 $\sin(p \cdot \omega_i)$，后半段 `[D/2 .. D-1]` 全为 $\cos(p \cdot \omega_i)$，其中 $\omega_i = \exp(-i \cdot \ln(10000) / (D/2 - 1))$。预计算前 `maxPrecompPos = 1024` 个位置，超长时按需计算。
2. **每层 Encoder（`EncDepth` 通常为 6，Post-Norm `"dan"`）**：
   - 一次批处理（$M = S$）投影 $Q, K, V = X W_q, X W_k, X W_v$（触发 `4×6` / `4×4` / `2×4` SIMD 寄存器分块微内核）。
   - 多头自注意力按头循环调用 SIMD `DotF32`（缩放 $1/\sqrt{d_h}$）、`SoftmaxInPlace` 与 `AxpyF32`。
   - 输出投影 + 残差 + `LayerNorm`（`eps = 1e-5`，内部以 `float64` 累加均值与方差以防精度退化，在 x86-64 上由 SIMD `LayerNorm` 加速）。
   - 前馈网络：`W1` → 激活（SIMD `ReLU` 或 `Swish` `x * FastSigmoidF32(x)`）→ `W2` + 残差 + `LayerNorm`。

### 4.2 N 层 SSRU Decoder 与 Cross-Attention KV Cache

Firefox/Bergamot 学生模型使用 **SSRU（Simpler Simple Recurrent Unit）** 替代传统解码器因果自注意力，将自回归解码的序列历史复杂度从 $O(T^2)$ 降至 **$O(T)$**（每步仅需 $O(1)$ 状态更新，无需增长型 Self-Attention KV Cache）：

- **第 0 步特殊输入**：Marian 解码器在 `step == 0` 时输入全零词嵌入加上第 0 位位置编码（`embedZero(sc.x, 0)`）；`step > 0` 时输入上一步预测词 `prevToken` 的目标嵌入加 `PE(step)`。
- **SSRU 递推公式**（每层维护固定大小 $D$ 的隐状态 $c_t \in \mathbb{R}^D$，初始 $c_{-1} = 0$）：
  $$f_t = \sigma(x_t W_f + b_f), \quad \tilde{x}_t = x_t W$$
  $$c_t = f_t \odot c_{t-1} + (1 - f_t) \odot \tilde{x}_t$$
  $$h_t = \text{ReLU}(c_t), \quad y_t = \text{LayerNorm}(h_t + x_t)$$
  其中遗忘门 $\sigma(\cdot)$ 由 `kernels.FastSigmoidF32` 计算。
- **Cross-Attention KV Cache 复用**：进入解码循环前，`prepareEncoderCacheWithWorkspace` 一次性以 $M = S$ 批量计算所有解码层的 $K_l = H_{\text{enc}} W_{k,l}^{\text{ctx}}$ 与 $V_l = H_{\text{enc}} W_{v,l}^{\text{ctx}}$，存入 `Workspace.cache`（底层由 `kSlab`/`vSlab` 连续内存块切分，零逐层堆分配）。解码每步只需投影当前步 $q_t$，再与缓存的 $K_l, V_l$ 执行 `DotF32` / `SoftmaxInPlace` / `AxpyF32`。
- **输出投影**：若启用 Shortlist，调用 `OutProj.forwardShortlist` 仅计算 `activeIdx` 对应行；否则执行全词表 `OutProj.forward`。

### 4.3 连续微批解码（`TranslateBatchGreedy`）与 Batched Beam Search

- **最大步数约束**：`maxSteps = clamp(ceil(len(srcTokens) * MaxLengthFactor) + 5, 32, MaxLength)`（默认 `MaxLengthFactor=3.0`, `MaxLength=512`）。
- **单句 Greedy（`BeamSize == 1`）**：全程复用 `ws.decState` 与 `ws.logits`，每步 $O(|V_{\text{active}}|)$ 取 `argmax`，遇到 `trgEOS` 立即终止。
- **连续微批解码（`TranslateBatchGreedy`，v7 新增）**：
  - 将同一 Worker 内长度相近的 $B$ 个句子（默认 `B = 4`）打包为连续微批：每解码步将当前所有活跃句子的解码器隐状态堆叠为 `[B_active, D]` 矩阵，一次性调用 `MatMulI8(M = B_active)`，直接命中 AVX-512 `4×6`、ARM64 I8MM/NEON `4×4` 或 AVX2 `2×4` 寄存器分块微内核，将线性层权重访存带宽降至原来的 $1/B_{\text{active}}$。
  - **完成即退（Continuous Batching）**：每步采样完成后检查各活跃句是否产出 `trgEOS` 或达到各自 `maxSteps`；已完成句子立即从活跃槽位中压缩移除，后续解码步仅对剩余活跃句执行计算，消除传统静态 padding batch 的无效算力浪费。
- **Beam Search（`BeamSize > 1`）**：
  - 支持将同一解码步的 $B$ 个活跃假设（Active Hypotheses）统一推进并做 `logSoftmaxInPlace` 与 Top-$2B$ 筛选（采用小容量插入排序，避免全词表排序）。
  - **写时按需克隆状态**：单步内先就地更新父假设的 `DecoderState`，仅当多个幸存子假设共享同一父状态指针时才调用 `state.Clone()`（整块 `slab` 连续拷贝），最小化内存分配。
  - **Marian 长度归一化与早停**：完整假设按 $\text{score} / (\text{len} + 1)^{\alpha}$ 归一化（含 `EOS`，与 Marian `--normalize` 一致）；当已完成假设数 $\ge B$ 且当前最优活跃假设的理论最高归一化分 $\le$ 第 $B$ 名已完成假设分时提前结束搜索。

---

## 5. 五级 CPU SIMD 后端设计与数学证明

### 5.1 5 级 CPU SIMD 矩阵与统一内存布局

bergamot-go 构建了覆盖主流 x86-64 与 ARM64 处理器的 **5 级（5-tier）CPU SIMD 后端矩阵**（外加纯 Go `generic` 参考回退），包初始化时通过 `golang.org/x/sys/cpu` 按从强到弱的优先级自动分发，也可通过 `-backend` 显式指定：

- **x86-64 (`amd64`) 分发链**：
  `avx512`（AVX-512 VNNI `4×6` 融合 GEMM / `1×8` 融合 GEMV + SIMD `QuantizeF32` / `LayerNorm` / `ReLU` / `DotF32` / `AxpyF32`）→ `avx2`（AVX2 `2×4` 融合 GEMM / `1×4` 融合 GEMV + SIMD `QuantizeF32` / `LayerNorm` / `ReLU` / `DotF32` / `AxpyF32`）→ `generic`
- **ARM64 (`arm64`) 分发链**：
  `i8mm`（ARMv8.6-A `SMMLA` `2×8×8×2` = 32 MAC/指令，`4×4` 寄存器分块）→ `neon`（ARMv8.2-A `SDOT` `4×4`）→ `neon-base`（ARMv8.0-A `SMULL`/`SMLAL` + `SADALP` 兜底）→ `generic`

| 架构 | 后端名称 | 目标 ISA 扩展 | 核心 INT8 指令 | 配套 SIMD 算子 | 典型硬件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **x86-64** | `avx512` | AVX-512 F/BW/VL/VNNI | `VPDPBUSD` (`4×6` GEMM / `1×8` GEMV) | `QuantizeF32` / `LayerNorm` / `ReLU` / `DotF32` / `AxpyF32` | Intel Xeon Ice/Sapphire Rapids, AMD Zen 4/5 |
| **x86-64** | `avx2` | AVX2 + FMA | `VPABSB`+`VPSIGNB`+`VPMADDUBSW` (`2×4` GEMM / `1×4` GEMV) | `QuantizeF32` / `LayerNorm` / `ReLU` / `DotF32` / `AxpyF32` | Intel Haswell+, AMD Zen 1–3 |
| **ARM64** | `i8mm` | ARMv8.6-A `FEAT_I8MM` | `SMMLA` (`2×8×8×2`, `4×4`) | `QuantizeF32` / `DotF32` / `AxpyF32` (NEON) | Apple M2/M3/M4, AWS Graviton 3/4, Neoverse N2/V1/V2 |
| **ARM64** | `neon` | ARMv8.2-A `FEAT_DotProd` | `SDOT` (`4×4`) | `QuantizeF32` / `DotF32` / `AxpyF32` (NEON) | Apple M1, AWS Graviton 2, Neoverse N1, Cortex-A76 |
| **ARM64** | `neon-base` | ARMv8.0-A Baseline NEON | `SMULL`/`SMLAL` + `SADALP` | `QuantizeF32` / `DotF32` / `AxpyF32` (NEON) | Cortex-A53 / A57 / A72, Raspberry Pi 3/4 |
| **通用** | `generic` | 纯 Go（任意架构） | 标量 `int32` 累加 | 纯 Go 参考实现 | 兜底与数值对齐基准（Oracle） |

所有 5 个 SIMD 后端共享 `kernels.PackedMatrix` 内存布局：

```go
type PackedMatrix struct {
    Data       []int8  // 64B 对齐，行主序 [N, KPadded]，每行对应一个输出神经元
    ColSum     []int32 // 长度 N，预计算 128 * sum_k(Data[n, k])，供 AVX-512 VNNI 零点补偿
    N, K       int
    KPadded    int     // (K + 63) &^ 63，按 64 字节向上填充 0
    QuantMultB float32 // 权重量化乘子 Q_B
}
```

为何采用 `[N, KPadded]` 行主序（而非 BLAS 传统的 panel-packed 复杂交错布局）？
1. **对齐友好**：`Align64Int8` 保证首地址 64 字节对齐，且 `KPadded` 为 64 的倍数，因此**任意第 $n$ 行首地址 `&Data[n*KPadded]` 天然对齐到 64B Cache Line 边界**，同时满足 AVX-512（64B）、AVX2（32B）与 ARM64 NEON/I8MM（16B/8B）对齐要求，且循环尾部无需标量余数分支。
2. **O(1) Shortlist 零拷贝抽行 & 零拷贝 `N` 维并行分片**：无论是 `MatMulI8Shortlist` 按 `activeIdx` 抽行，还是 `ParallelMatMulI8` 沿 `N` 维切分子矩阵 `Data[nStart*KPadded : nEnd*KPadded]`，均**无需重新打包权重**，实现 $O(1)$ 零拷贝索引且天然保持 64B 行对齐。
3. **全局钳位 `-128 -> -127`**：`packWeightsCommon` 在打包期将权重中的 `-128` 钳位为 `-127`，使所有权重严格落在 $[-127, 127]$，从源头杜绝 AVX2 `VPMADDUBSW` 饱和溢出风险，并保证所有后端在相同输入下产生位精确一致（bit-exact）的整型点积。

### 5.2 AVX-512 VNNI：`VPDPBUSD` + `^0x80` + `ColSum` 数学证明

x86-64 AVX-512 VNNI 的核心整数乘累加指令 `VPDPBUSD zmm_acc, zmm_u8, zmm_s8` 要求第一操作数为**无符号字节 `uint8`**，第二操作数为**有符号字节 `int8`**，单条指令完成 64 组 8-bit 乘加并直接累加到 16 个 `int32` 通道中。

而我们的量化激活 $a_k \in [-127, 127]$ 为有符号 `int8`。在 `avx512Backend.QuantizeF32` 中，通过 SIMD 量化内核对每个量化后的有效字节执行按位异或 `0x80`：
$$\tilde{a}_k = \text{uint8}(a_k) \oplus \text{0x80} = a_k + 128 \in [1, 255]$$
（对于 $k \ge K$ 的填充区，`a` 与 `b` 均清零为 `0`，因此 $0 \times 0 = 0$ 不影响结果。）

代入 `VPDPBUSD` 的点积展开：
$$\sum_{k=0}^{K-1} \tilde{a}_k \cdot b_{n,k} = \sum_{k=0}^{K-1} (a_k + 128) \cdot b_{n,k} = \sum_{k=0}^{K-1} a_k b_{n,k} + 128 \sum_{k=0}^{K-1} b_{n,k}$$

移项即得精确的有符号点积：
$$\sum_{k=0}^{K-1} a_k b_{n,k} = \text{VPDPBUSD}(\tilde{a}, b_n) - \underbrace{128 \sum_{k=0}^{K-1} b_{n,k}}_{\text{ColSum}[n]}$$

由于 `ColSum[n] = sum << 7` 已在模型加载阶段预计算完毕，推理热循环内部**零额外补偿指令**，仅在融合汇编尾声写回 `float32` 前执行一次标量/矢量减法 `acc - colSum[n]`。同时，AVX-512 后端采用 `4×6` 融合 GEMM（`gemm4xNAVX512`，24 个 ZMM 累加器）与 `1×8` 融合 GEMV（`gemvU8S8AVX512`），将整个 $N$ 循环及反量化、偏置加法全部下沉至汇编，彻底消除内层 Go→Asm 调用开销；并配套 16-lane 512-bit SIMD `QuantizeF32`、`LayerNorm`、`ReLU`、`DotF32` 与 `AxpyF32`。

### 5.3 AVX2：`VPABSB + VPSIGNB + VPMADDUBSW` 零饱和证明

AVX2 缺乏原生 `int8 × int8 -> int32` 指令，其 `VPMADDUBSW` 计算的是 `uint8 × int8 -> int16`（相邻两项相加并带**有符号 16-bit 饱和**）。为实现有符号 `int8 × int8` 且确保绝对不发生 `int16` 饱和溢出，我们采用如下恒等变换：

对任意 $a_k, b_k \in [-127, 127]$，利用 `VPABSB` 取 $|a_k|$，利用 `VPSIGNB` 将 $a_k$ 的符号转移到 $b_k$ 上得到 $\hat{b}_k = \text{sign}(a_k) \cdot b_k$：
$$|a_k| \cdot \hat{b}_k = |a_k| \cdot (\text{sign}(a_k) \cdot b_k) = a_k \cdot b_k$$

**零饱和数学证明**：
- `QuantizeF32` 将激活钳位到 $a_k \in [-127, 127]$，故 $|a_k| \in [0, 127]$（不会出现 `|-128| = 128`）。
- `packWeightsCommon` 将权重钳位到 $b_k \in [-127, 127]$，故 $\hat{b}_k \in [-127, 127]$（特别地，当 $a_k < 0$ 时 `-(-127) = +127` 仍在 `int8` 范围内，而 `-(-128)` 溢出已被消除）。
- 因此相邻两对乘积之和的极值严格有界：
  $$\left| |a_{2j}| \hat{b}_{2j} + |a_{2j+1}| \hat{b}_{2j+1} \right| \le 2 \times 127 \times 127 = 32{,}258 < 32{,}767 = 2^{15} - 1$$
- 该上界严格小于 `int16` 最大值 `32,767`（下界 $-32{,}258 > -32{,}768$），**数学上保证 `VPMADDUBSW` 永不发生饱和截断**。
- 随后立即用 `VPMADDWD` 乘以常量向量 `Y15 = [1, 1, ..., 1]` 将 16 个 `int16` 精确扩宽并两两相加为 8 个 `int32`，再通过 `VPADDD` 累加至 `Y0..Y7`。配合融合汇编 `gemm2xNAVX2` / `gemvI8AVX2` 及 8-lane 256-bit SIMD `QuantizeF32`、`LayerNorm`、`ReLU`、`DotF32` 与 `AxpyF32`，在无 AVX-512 的 x86-64 处理器上同样保持极高推理吞吐。

### 5.4 ARM64 三级后端：`i8mm` (`SMMLA`) → `neon` (`SDOT`) → `neon-base` (`SMULL`/`SMLAL` + `SADALP`)

ARM64 生态横跨 ARMv8.0 到 ARMv8.6+ 多代微架构。bergamot-go 为 ARM64 构建了完整的三级汇编后端，确保从树莓派 3（Cortex-A53）到 Apple Silicon M2–M4 / AWS Graviton 3–4 均可自动命中硬件最优指令。

#### (1) `i8mm`：ARMv8.6-A `FEAT_I8MM` `SMMLA`（32 MAC/指令，`4×4` 分块）

ARMv8.6-A 引入的 `FEAT_I8MM`（Int8 Matrix Multiplication）提供原生矩阵乘累加指令 `SMMLA Vd.4S, Vn.16B, Vm.16B`，单条指令直接完成一个 **$2 \times 8$ 有符号 `int8` 矩阵与一个 $8 \times 2$ 有符号 `int8` 矩阵的乘累加**，产生一个 **$2 \times 2$ 的 `int32` 输出分块**，吞吐达 **$2 \times 2 \times 8 = 32\text{ MAC/指令}$**（是 `SDOT` 16 MAC/指令的 **2×**）。

由于 Go 汇编器尚未内置 `SMMLA` 助记符，我们通过精确的 32-bit A64 机器码宏直接发射：
```text
SMMLA Vd.4S, Vn.16B, Vm.16B = 0x4e80a400 | (Rm << 16) | (Rn << 5) | Rd
```

**输入/输出 `2×2` Tile 内存与寄存器布局**：
- **左操作数 `Vn.16B`**（激活 $2\times 8$ 分块）：低 64 位 `D[0]` 存放激活行 $a_0[k..k+7]$，高 64 位 `D[1]` 存放激活行 $a_1[k..k+7]$。
- **右操作数 `Vm.16B`**（权重 $2\times 8$，等价于 $8\times 2$ 转置分块）：低 64 位 `D[0]` 存放权重行 $b_0[k..k+7]$，高 64 位 `D[1]` 存放权重行 $b_1[k..k+7]$。
- **累加器 `Vd.4S`**（输出 $2\times 2$ `int32` 分块）：4 个 32-bit lane 按行主序直接对应 4 个独立点积：

```text
Vd.4S (128-bit) = [ S[0],              S[1],              S[2],              S[3]              ]
                = [ dot(a0, b0),       dot(a0, b1),       dot(a1, b0),       dot(a1, b1)       ]
                    └── 行 0, 列 0 ──┘ └── 行 0, 列 1 ──┘ └── 行 1, 列 0 ──┘ └── 行 1, 列 1 ──┘
```

**`4×4` 寄存器分块优势**：
- 将 4 行激活分组为 2 对 $(a_0, a_1)$、$(a_2, a_3)$，将 4 行权重分组为 2 对 $(b_0, b_1)$、$(b_2, b_3)$。
- 每轮沿 $K$ 方向推进 8 字节（或 2 路展开推进 16 字节），仅需 **4 条 `SMMLA` 指令** 与 **4 个 `int32` 累加器寄存器**（每个持有 `2×2` 共 4 个点积）即可完成全部 16 个输出元素的乘累加。
- 相比 `SDOT` 需要 16 个累加器寄存器 + 12 条 `VADDP` 水平归约，`SMMLA` 在循环结束时每个 `S[0..3]` 已是完整标量点积，只需通过 `VTRN`/`VZIP`/`VST1` 将 4 个 `2×2` 分块拼回行主序 `[4][4]` 即可直接写回，**彻底消除水平归约开销**且保持 4× 权重复用率。

#### (2) `neon`：ARMv8.2-A `FEAT_DotProd` `SDOT`（16 MAC/指令，`4×4` 分块）

在不支持 `FEAT_I8MM` 但支持 `FEAT_DotProd` 的 ARMv8.2+ 处理器（如 Neoverse N1、Apple M1、Cortex-A76）上，分发至 `neon` 后端。`SDOT Vd.4S, Vn.16B, Vm.16B` 单条指令完成 16 组 `int8 × int8` 乘累加至 4 个 `int32` lane：
```text
SDOT Vd.4S, Vn.16B, Vm.16B = 0x4e809400 | (Rm << 16) | (Rn << 5) | Rd
```
微内核 `dotI8_4x4NEON` 使用 `V0..V15` 作为 16 个累加器（`4×4` 寄存器分块，零寄存器溢出），循环结束后经两级 `VADDP` 成对水平归约并一次性 `VST1.P` 写回。

#### (3) `neon-base`：ARMv8.0-A 基线 NEON 兜底（`SMULL`/`SMLAL` + `SADALP`）

对于缺少 `FEAT_DotProd` 的 ARMv8.0-A 处理器（如 Cortex-A53、Cortex-A57、Cortex-A72），若直接退回纯 Go `generic` 会损失数倍性能。`neon-base` 仅使用所有 ARMv8-A 处理器强制具备的基础 Advanced SIMD 指令：
- 利用 `SMULL`（低 8 字节有符号 `int8 × int8 → 8 × int16`）与 `SMLAL2`（高 8 字节有符号 `int8 × int8` 累加至 `8 × int16`）在 16-bit 宽累加器中完成 16 组乘加（因输入钳位在 $[-127, 127]$，2 组乘积和 $\le 32{,}258 < 32{,}767$，单次 `SMULL` + `SMLAL2` 严格不溢出）。
- 立即调用 **`SADALP`**（Signed Add and Accumulate Long Pairwise）将 `8 × int16` 两两相加并符号扩展累加到 `4 × int32` 累加器中，既保证零溢出又在老款 ARM64 芯片上获得完整矢量加速。

### 5.5 寄存器分块对比与带宽收益

在 Encoder（$M = S$）、连续微批解码（$M = 4$）及 Batched Beam（$M = B$）场景中，寄存器分块微内核在单次内层循环中同时载入多行激活与多行权重，将权重访存带宽削减为原来的 $1/M_r$：

| 后端 | 目标 ISA | 分块尺寸 ($M_r \times N_r$) | 累加器寄存器 | 核心指令 MAC/指令 | 权重复用率 | 溢出情况 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **`avx512`** | x86-64 AVX-512 VNNI | `4 × 6` GEMM / `1 × 8` GEMV | `Z0..Z23` (24×512b) | **64 MAC/指令** (`VPDPBUSD`) | **4×** | 零溢出 |
| **`avx2`** | x86-64 AVX2 + FMA | `2 × 4` GEMM / `1 × 4` GEMV | `Y0..Y7` (8×256b) | **32 MAC/组** (`VPMADDUBSW`+`VPMADDWD`) | **2×** | 零溢出（16 个 YMM 精确配额） |
| **`i8mm`** | ARMv8.6-A `FEAT_I8MM` | `4 × 4` | 4×128b (`2×2` tiles) | **32 MAC/指令** (`SMMLA`) | **4×** | 零溢出，零水平归约 |
| **`neon`** | ARMv8.2-A `FEAT_DotProd` | `4 × 4` | `V0..V15` (16×128b) | **16 MAC/指令** (`SDOT`) | **4×** | 零溢出（32 个 V 寄存器充裕） |
| **`neon-base`** | ARMv8.0-A Baseline NEON | `1 × 4` / 分块 | `V0..V3` (128b `int32`) | **16 MAC/对** (`SMULL`+`SMLAL2`+`SADALP`) | 标量→矢量兜底 | 零溢出 |

当剩余行数 $M_{\text{rem}} < M_r$（例如单句 Greedy 解码 $M=1$）时，所有后端无缝回落到融合 GEMV 微内核（`1×8` / `1×4`）与 `1×1` 尾部内核。

### 5.6 SIMD F32 算子与快速超越函数

- **x86-64 全算子 SIMD（`avx512` / `avx2`）**：除 INT8 GEMM 外，x86-64 后端对推理热路径中的浮点与非线性算子均提供 AVX-512（16-lane）/ AVX2（8-lane）汇编实现：
  - **`QuantizeF32`**：矢量缩放、就近舍入、饱和打包至 `[-127, 127]`（AVX-512 同步完成 `^0x80` 偏移）。
  - **`LayerNorm`**：矢量均值/方差归约与仿射变换 `gamma * (x - mean) * invStd + beta`，保持 `float64` 级数值稳定性。
  - **`ReLU`**：单指令矢量 `VMAXPS` 零截断，直接加速 Encoder/Decoder FFN 与 SSRU 激活。
  - **`DotF32` / `AxpyF32`**：16-lane / 8-lane `VFMADD231PS`（ARM64 对应 4-lane NEON `VFMLA`），直接加速 Self-Attention 与 Cross-Attention。
- **`FastExpF32` 与 `FastSigmoidF32`**（`internal/kernels/ops.go`）：
  - 将输入钳位到 $[-88, 88]$，执行 Cody-Waite 范围归约：$n = \text{round}(x \cdot \log_2 e)$，$r = (x - n \cdot \ln 2_{\text{hi}}) - n \cdot \ln 2_{\text{lo}} \in [-\frac{\ln 2}{2}, \frac{\ln 2}{2}]$。
  - 在归约区间上使用 **5 阶 Chebyshev 极小极大（Minimax）多项式** 逼近 $e^r$，最后通过 IEEE-754 指数位构造 `math.Float32frombits(uint32(n+127) << 23)` 完成 $2^n$ 缩放（含 $n=-127$ 次正规数特判）。
  - 全区间最大相对误差仅 **$2.6 \times 10^{-7}$**，兼顾 Softmax 与 SSRU 遗忘门的数值稳定性与无分支高速计算。

### 5.7 跨架构 QEMU ARM64 三级 ISA 自动验证（`scripts/test_arm64_qemu.sh`）

为了在没有物理 ARM64 机器的 x86-64 开发机与 CI 环境中持续验证全部 3 级 ARM64 汇编后端（含手写 `WORD` 机器码编码与运行时 `AT_HWCAP` 自动分发），仓库内置了自动化脚本 `scripts/test_arm64_qemu.sh`：

1. **自动定位模拟环境**：依次检查 `$QEMU_AARCH64`、`PATH` 与 `$HOME/.local/qemu/usr/bin/qemu-aarch64-static`，定位静态链接的 QEMU 用户态模拟器。
2. **零 CGo 交叉编译**：使用 `CGO_ENABLED=0 GOOS=linux GOARCH=arm64` 静态交叉编译 `./internal/kernels` 测试二进制（`kernels.test`）与 `./cmd/translate` 推理可执行文件（`translate-arm64`）。
3. **三级 CPU 型号逐一验证**：通过 QEMU 的 `-cpu` 参数精确控制暴露给 Linux `auxv`（`HWCAP` / `HWCAP2`）的硬件特性位，依次运行全套内核单元测试：
   - **`-cpu max`**：同时开启 `FEAT_I8MM` 与 `FEAT_DotProd`，验证 ARMv8.6 `i8mm`（`SMMLA` 机器码 `0x4e80a400`）、`neon`（`SDOT`）、`neon-base` 与 `generic` 四者的位精确一致性及自动分发。
   - **`-cpu neoverse-n1`**：仅开启 ARMv8.2 `FEAT_DotProd`（无 `I8MM`），验证运行时自动降级分发至 `neon` 后端。
   - **`-cpu cortex-a53`**：仅暴露 ARMv8.0 基础 NEON（无 `I8MM`、无 `DotProd`），验证运行时自动降级分发至 `neon-base` 后端并安全执行 `SMULL`/`SMLAL` + `SADALP`。
4. **端到端真模型冒烟测试**：当本地存在 `./model_data`（或传入参数 `$1` 指定模型目录）时，在 QEMU `-cpu max` 下运行 `translate-arm64 -from en -to de`，端到端验证分词、编码、SSRU 解码、Shortlist 投影与译文输出全链路无误。

---

## 6. v7 三级多线程架构、内存池与多语言 Pivot 路由

### 6.1 v7 三级多线程并发架构总览

面对真实业务中从"高并发短请求 HTTP 服务"到"长文档批量翻译"再到"超大单矩阵算子加速"的多样化负载，v7 构建了彼此解耦、协同配合的**三级多线程架构**：

| 层级 | 核心组件 | 控制参数 | 优化目标与核心机制 |
| :--- | :--- | :--- | :--- |
| **L1：请求级动态批处理** | `DynamicBatcher`（HTTP 服务层） | `-max-batch`, `-batch-wait` | 在极短等待窗口内合并同语种对并发 HTTP 请求，提升解码微批填充率与总体 QPS |
| **L2：句级常驻工作池 + LPT + 连续微批** | `Engine` + `TranslateBatchGreedy` | `-workers`, `-batch-size` | 常驻 Worker 消除启停开销；LPT 长句优先防长尾；Worker 内按相近长度打包 `M=4` 微批命中 `4×6`/`4×4`/`2×4` GEMM 微内核，完成一句立即退出（Continuous Batching） |
| **L3：算子级零伪共享并行** | `kernels.ParallelMatMulI8` | `threads`（阈值 $\ge 2\text{M}$ MACs） | 超大单矩阵按 `M`（4 行对齐）或 `N`（48 行 = 192B = 3×64B Cache Line 对齐）自适应切分，杜绝多核缓存行伪共享并保持 100% 位精确一致 |

#### Level 1：请求级动态批处理（`DynamicBatcher`）

在 `-serve` HTTP 服务模式下，并发到达的 `/translate` 请求往往单条文本较短（1–3 句），直接逐条推理难以填满微批宽度。`DynamicBatcher` 按 `(from, to)` 语种对维护轻量请求队列：
- 当队列长度达到 **`-max-batch`** 或自首条请求入队起经过 **`-batch-wait`**（如 `2ms`–`5ms`）时，立即触发一次批提交至 `Engine`；
- 低并发时仅增加极小等待上限，高并发时自动合并为大批次进入 L2 调度，显著提高 CPU 缓存命中率与系统吞吐。

#### Level 2：句级常驻工作池 + LPT 长度排序 + 连续微批解码（`Engine` + `TranslateBatchGreedy`）

- **常驻 Worker Pool（`-workers`）**：`Engine` 维护固定大小的常驻工作池，避免每次请求重复创建/销毁 goroutine 与频繁触发栈扩容。
- **LPT（Longest Processing Time First）长度排序**：分句（或动态合批）后先按源句字符/token 长度降序排列，长句优先派发给空闲 Worker，短句自动填充尾部空隙，从算法上消除长短句混合时的长尾拖慢。
- **连续微批解码（Continuous Batching，`-batch-size`）**：每个 Worker 从排序队列中连续取出长度相近的若干句子（默认 `M=4`）调用 `TranslateBatchGreedy`。由于组内句长接近，各句的解码步数高度一致，每步直接命中 `4×6`（AVX-512）/ `4×4`（ARM64 I8MM/NEON）/ `2×4`（AVX2）GEMM 微内核；任意句子一旦生成 `EOS` 立即退出活跃集，不空跑多余步数。
- **锁层级不变量（`internal/engine/engine.go`）**：
  - `Engine` 维护两把锁：`mu sync.RWMutex`（保护 `translators` 映射表）与 `loadMu sync.Mutex`（串行化磁盘模型加载与网络下载）。
  - 锁顺序严格固定为 **`loadMu -> mu`**，绝不反向加锁。高频热路径命中缓存仅需 `mu.RLock()`，完全不被冷启动语种的磁盘/网络 I/O 阻塞。

#### Level 3：算子级零伪共享并行（`kernels.ParallelMatMulI8`）

在低并发大单句（如长文本 Encoder GEMM）或大词表输出投影（无 Shortlist 的 `512 × 32000` Decoder GEMV）场景下，句级并行无法打满多核。`internal/kernels/parallel.go` 提供算子级并行原语 `ParallelMatMulI8`：

1. **串行快路径阈值（$2{,}000{,}000$ MACs）**：当 `threads <= 1` 或 $M \cdot N \cdot K < 2{,}000{,}000$ 时，直接调用 `b.MatMulI8`。这是因为 Go 唤醒 goroutine 与 `sync.WaitGroup` 同步耗时约 2–5 µs，中小矩阵（如 $1 \times 512 \times 512 \approx 262\text{K}$ MACs）单核 SIMD 仅需 < 2 µs，串行快路径可避免同步开销带来的负优化。
2. **M 维 4 行对齐切分（当 $M \ge \text{threads} \times 4$）**：
   - 适用于大 $M$ 的 Encoder GEMM（如 $M=64, N=2048, K=512$）。
   - 按 `mShardAlign = 4` 行对齐切分激活矩阵 `a` 与 `aScales`，确保每个 Worker 内部满载命中 `4×6` / `4×4` / `2×4` GEMM 微内核，并直接写入 `dst[mStart*N : mEnd*N]` 的完全连续独占行区间，零步长拷贝且无伪共享。
3. **N 维 48 行（192B = 3 × 64B Cache Line）对齐切分（当 $M < \text{threads} \times 4$）**：
   - 适用于大 $N$、小 $M$ 的 Decoder GEMV（$M=1$）与微批全词表投影（$M=4$）。
   - 选取 `nShardAlign = 48` 作为最小分片粒度：
     - **零伪共享（Zero False Sharing）**：$48 \times 4\text{ bytes} = 192\text{ bytes} = 3 \times 64\text{B Cache Line}$，相邻核心写入 `dst` 的边界严格落在不同缓存行上，彻底消除多核 MESI 缓存行乒乓；
     - **全后端 SIMD 分块对齐**：$48 = \text{LCM}(16, 6, 8, 4)$，同时整除 64B 缓存行（16 个 `float32`）、AVX-512 `4×6` GEMM（6）、AVX-512 `1×8` GEMV（8）以及 AVX2/ARM64 `4`-wide 分块（4），非尾分片零余数分支；
     - **零拷贝子视图**：仅通过切片构造轻量 `PackedMatrix` 子视图（`Data[nStart*KPadded : nEnd*KPadded]` 天然保持 64B 对齐）与 `bias[nStart:nEnd]`。$M=1$ 时直接原地写入 `dst[nStart:nEnd]`；$1 < M < \text{threads} \times 4$ 时通过 `sync.Pool` 复用局部输出缓冲以保持满载 GEMM 微内核，再写回缓存行对齐的 `dst` 区间。
4. **主调协程复用**：两种切分路径均将第 0 分片留在主调 goroutine 直接执行，仅额外启动 `numWorkers - 1` 个 goroutine，减少一次调度延迟，且所有线程数（`1, 2, 4, 8`）均与单线程 `b.MatMulI8` 保持 **100% 位精确一致（bit-exact）**。

### 6.2 `sync.Pool` Workspace 生命周期

`Model` 在初始化后其所有权重（`PackedMatrix`、`EmbeddingTable`、`PosEnc`）完全**只读不可变**。所有推理期的可变中间张量均收拢至 `Workspace` 结构体：
- `enc EncoderScratch`：Encoder 各层激活、注意力分数及 64B 对齐量化缓冲 `qsc`。
- `cache EncoderCache` + `kSlab`/`vSlab`：连续平铺的 Cross-Attention K/V 缓存。
- `decScratch` / `decState` / `decStateSlab` / `logits` / `topK`：Decoder 单步草稿、SSRU 状态与输出 logits。

每次翻译调用在入口通过 `ws := m.AcquireWorkspace()` 借出缓冲，结束时 `defer m.ReleaseWorkspace(ws)` 归还。各切片采用按需扩容（`ensureF32` / `quantScratch.ensure`），稳态运行下几乎零 GC 分配且跨 Goroutine 完全无锁隔离。

### 6.3 118 语种目录发现与两跳英语 Pivot 路由

- **语言归一化与多命名兼容**：`hub.NormalizeLang` 统一处理大小写、下划线与中文地区别名（`zh`/`zh-cn`/`zh_cn`/`zh-sg` → `zh-Hans`，`zh-tw`/`zh-hk`/`zh-mo` → `zh-Hant`）。`hub.DiscoverPair` 同时匹配 `en-de`、`ende`、`zh-Hans-en`、`zhen` 等常见目录命名，并在目录内自动识别联合词表（`vocab*.spm`）或分离词表（`srcvocab*.spm` + `trgvocab*.spm`）及可选 `lex*.bin`。
- **自动两跳英语 Pivot**：Firefox Translations 的 118 个模型以英语为中心呈星型拓扑。当请求 `src -> tgt`（如 `zh -> de`、`ja -> fr`）不存在本地直连模型且两端均非英语时，`hub.ResolveRoute` 自动构造两跳路径 `[src->en, en->tgt]`。
- **纯 Go 原子下载**：`hub.DownloadPair` 通过 HuggingFace Tree API 列举目标语种对文件，流式 `net/http` + `compress/gzip` 解压至 `.tmp` 临时文件后再执行原子 `os.Rename`，保证异常中断不会污染本地模型目录。

---

## 7. 扩展与二次开发指南

### 7.1 如何新增语种或接入自定义 Marian 模型

1. **放置模型文件**：在 `-models-dir` 下新建 `<src>-<tgt>` 子目录（例如 `ko-en`），放入 `model.*.intgemm.alphas.bin`、词表（`vocab.*.spm` 或 `srcvocab.*.spm` + `trgvocab.*.spm`）及可选的 `lex.*.s2t.bin`。
2. **语言别名扩展**：若新语种存在多套 BCP-47 别名（如 `pt-BR`、`nb`/`no`），在 `internal/hub/hub.go` 的 `NormalizeLang` 中补充映射即可，无需改动 `engine` 或 `model`。
3. **验证端到端推理**：运行 `./translate -models-dir ./model_data -from ko -to en -bench -text "..."` 检查自动发现、词表加载与吞吐表现。

### 7.2 如何调试新模型架构变体

当接入非标准 Firefox 学生模型（例如不同激活函数、Pre-Norm 结构、非 SSRU 解码器或新的张量命名）时：
1. **检查 `special:model.yml` 与张量清单**：在 `internal/marian/binary.go` 加载后打印 `mf.Config` 与 `mf.Tensors` 的键名、形状与 `DType`，确认是否包含新的超参字段（扩展 `marian.Config` 与 `parseConfig`）。
2. **核对权重布局与量化系数**：检查新层权重是 `[Out, In]` 还是 `[In, Out]`（对应 `packLinear` 的 `transposed` 参数），以及是否存在 `*_QuantMultA` 静态激活乘子。
3. **逐层数值对齐**：在 `internal/model/` 中用 `-backend generic`（纯 Go 参考实现）作为数值基准，比对 Encoder 首层输出、Cross-Attention Cache 及第 0 步 logits 与参考实现（如 `marian-decoder`）的误差，再切换回 SIMD 后端验证。

### 7.3 如何编写新指令集后端（如 ARM64 `SVE` / `SVE2` 或 `AVX10`）

得益于 `kernels.Backend` 接口与 `PackedMatrix` 的解耦设计，新增硬件指令集后端只需 4 步：
1. **CPU 特性探测**：在 `internal/kernels/dispatch_arm64.go`（或对应架构分发文件）中检测新特性位（如 `cpu.ARM64.HasSVE` / `HasSVE2`），并在 `init()` 与 `SelectBackend()` 中注册优先级（如 `sve2 > i8mm > neon > neon-base > generic`）。
2. **实现汇编微内核**：新增对应 `.s` 汇编文件，利用可变长向量或矩阵扩展指令编写寄存器分块微内核；若 Go 汇编器尚无对应助记符，可沿用 `dot_neon_arm64.s` 中 `SDOT`（`0x4e809400`）与 `SMMLA`（`0x4e80a400`）的 `WORD $0x...` 机器码宏方式。
3. **封装 `Backend` 实现**：新增对应 `backend_*.go`，实现 `Name()`、`PackWeights()`、`QuantizeF32()`、`MatMulI8()`、`MatMulI8Shortlist()`，并保持对 `MatMulI8Shortlist` 的按行索引能力（`ParallelMatMulI8` 将自动适配新后端，无需额外改动）。
4. **跨架构正确性与性能验证**：在 `internal/kernels/backend_test.go` 与 `internal/kernels/parallel_test.go` 中验证新后端与 `generic` 及多线程 `ParallelMatMulI8` 的位精确一致性，并通过 `scripts/test_arm64_qemu.sh` 在 QEMU 多 CPU 配置下完成回归验证。
