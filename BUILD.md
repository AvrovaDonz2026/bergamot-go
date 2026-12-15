# 构建、测试与性能调优

从仓库根目录执行以下命令。使用预编译版本或在应用中调用翻译引擎，见 [README](README.md)。

## 从源码构建 CLI

使用 Go 1.24.1 或更高版本。CLI 和 Go 库支持关闭 CGO。C 库需要启用 CGO 并安装 C 编译器。

```bash
# 当前平台
CGO_ENABLED=0 go build -o translate ./cmd/translate

# 交叉编译至 Apple Silicon 和 Linux ARM64
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -o translate-darwin-arm64 ./cmd/translate
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -o translate-linux-arm64 ./cmd/translate
```

## 打包 Linux 命令行程序

CI 会在原生 AMD64 和 ARM64 Runner 上分别构建静态 CLI，并上传包含以下内容的 `.tar.gz` 和 `.sha256`：

```text
translate
README.md
LICENSE
VERSION
BUILDINFO
```

在本机生成归档并校验 SHA256。

```bash
bash scripts/build_release.sh dist
(cd dist && sha256sum -c *.sha256)
```

本地构建默认使用 Git 提交短哈希。推送 `v*` 标签时，Build 工作流使用标签命名归档，例如 `bergamot-go-v0.0.1-DonzBuild-linux-arm64.tar.gz`。工作流将产物上传到 Actions，保留 14 天。

## 测试与跨架构验证

离线测试跳过依赖真实模型的用例。完整测试使用英德和简体中文到英语模型。已有测试模型时，可以设置 `BERGAMOT_TEST_MODELS` 指向包含 `ende/` 和 `zh-Hans-en/` 的绝对路径，跳过下载步骤。

```bash
CGO_ENABLED=0 go test -short ./...

bash scripts/download_model.sh
bash scripts/download_model.sh model_data/zh-Hans-en zh-Hans-en
CGO_ENABLED=0 go test ./...
```

在 x86-64 Linux 上安装 `qemu-aarch64-static` 后，运行以下脚本，分别验证 `max`、`neoverse-n1` 和 `cortex-a53` 三种 CPU 配置。脚本默认查找 `./model_data`，找到模型目录后会在 `max` 上额外运行英译德冒烟测试。也可将模型根目录作为第一个参数传入。

```bash
bash scripts/test_arm64_qemu.sh
```

## 翻译性能调优

| CLI 参数 | Go 配置 | 默认值 | 作用 |
| --- | --- | --- | --- |
| `-workers` | `Config.Workers` | `runtime.NumCPU()` | 并行处理分句的常驻 worker 数 |
| `-batch-size` | `Config.BatchSize` | `4` | 每个 worker 一次贪心解码的句数上限，设为 `1` 关闭微批 |
| `-max-batch` | 仅 HTTP | `8` | 一批最多聚合的请求数 |
| `-batch-wait` | 仅 HTTP | `2ms` | 从首个请求入队开始计算的聚合等待窗口 |

CLI 加上 `-bench` 会将翻译路径、耗时和吞吐量写到标准错误。HTTP 模式下，增大聚合窗口可能提高并发吞吐，也可能增加低流量时的等待时间。

贪心解码的实际微批上限为 `min(BatchSize, ceil(句数 / Workers))`。例如 16 句、8 个 worker 时，配置为 2、4、8 的实际批大小均不超过 2。比较这三种配置可改用 2 个 worker。微批大小也可能影响译文，调优时需同时核对输出。实测数据与调度原理见[架构说明第 6.1 节](https://github.com/AvrovaDonz2026/bergamot-go/blob/main/docs/ARCHITECTURE.md)。

使用真实英德模型对比不同 worker 数量和微批设置。

```bash
BERGAMOT_TEST_MODELS=/absolute/path/to/model_data \
  go test ./internal/engine -run '^$' \
  -bench '^BenchmarkDocument16Sentences$' -benchtime=3x -count=3
```

如需单独测量矩阵内核，可运行下列基准。`ParallelMatMulI8` 是独立的并行矩阵工具，当前翻译引擎没有调用它，其吞吐量不能代表翻译速度。

```bash
CGO_ENABLED=0 go test -run '^$' -bench=BenchmarkParallelMatMulI8 ./internal/kernels
CGO_ENABLED=0 go test -run '^$' -bench=. ./internal/kernels
```

## Linux C 接口

在原生 AMD64 或 ARM64 机器上安装 Go 和 C 编译器后，可运行 `bash scripts/build_release.sh dist/lib lib`。也可以从 Build 工作流下载对应架构的 `libbergamot-linux-*` 产物。解开外层 ZIP 后，进入包含 `.tar.gz` 和 `.sha256` 的目录执行以下命令。

```bash
sha256sum -c *.sha256
tar -xzf libbergamot-*.tar.gz
cd libbergamot-*/
cc translate.c -L. -lbergamot -Wl,-rpath,'$ORIGIN' -o shared-example
cc translate.c libbergamot.a -pthread -lm -ldl -o static-example
./shared-example /path/to/model_data en de 'Hello, world!'
```

`libbergamot.h` 声明了以下接口，`translate.c` 展示了调用和错误处理。静态库包含 Go 运行时，示例仍使用系统 C 运行库。

- `bergamot_open(models_dir, workers, &error)` 返回引擎句柄，失败返回 `0`。`workers` 为 `0` 时按 CPU 数量创建工作线程。请传入本地模型根目录，模型在首次翻译时加载并缓存。库不自动下载模型。
- `bergamot_translate(handle, from, to, text, &error)` 接收以 NUL 结尾的 UTF-8 字符串，成功返回译文，失败返回 `NULL`。同一句柄可并发复用。
- `bergamot_free(string)` 释放库返回的译文或错误字符串。每个非空返回字符串只释放一次。无需错误详情时可用 `NULL` 代替 `&error`。
- `bergamot_close(handle)` 停止接受新调用，等待正在翻译的调用结束并释放引擎。

