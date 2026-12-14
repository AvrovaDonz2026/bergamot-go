# 发布构建与打包

## 命令行程序

CI 会在原生 AMD64 和 ARM64 Runner 上分别构建静态 CLI，并上传包含以下内容的 `.tar.gz` 和 `.sha256`：

```text
translate
README.md
LICENSE
VERSION
BUILDINFO
```

手动构建：

```bash
bash scripts/build_release.sh dist
(cd dist && sha256sum -c *.sha256)
```

归档名称包含 Git 版本与架构，例如：

```text
bergamot-go-v7.0.0-linux-amd64.tar.gz
bergamot-go-v7.0.0-linux-arm64.tar.gz
```

推送带有 `v*` 标签时也会触发构建。

## 翻译性能调优

CLI 和 Go 库默认使用 4 句贪心微批。引擎实际使用的批大小还受输入句子数和 Worker 数量限制。`-batch-size 1` 或 `Config.BatchSize: 1` 关闭微批。较大的批次会改变解码计算路径，译文可能变化，吞吐也受 CPU、模型、句长和并发量影响。先用与生产相近的模型和文本测量，再固定部署参数。

仓库中的长文档基准可用于本机比较 worker 与微批设置：

```bash
BERGAMOT_TEST_MODELS=/absolute/path/to/model_data \
  go test ./internal/engine -run '^$' \
  -bench '^BenchmarkDocument16Sentences$' -benchtime=3x -count=3
```

此基准加载真实英德模型。结果只适用于运行基准的机器与该输入集。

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

