<h1 align="center">bergamot-go</h1>

<p align="center"><strong>在本地 CPU 上翻译文本，让原文留在你的设备上。</strong></p>

<p align="center">
  <a href="#二进制工具">命令行</a> ·
  <a href="#http-服务">HTTP 服务</a> ·
  <a href="#go-库">Go 库</a> ·
  <a href="#c-库">C 库</a>
</p>

**bergamot-go** 是用 Go 实现的离线翻译引擎，使用 Firefox Translations 的 Bergamot 模型。它可以翻译单句、段落和整篇文档。若两种语言之间没有直译模型，且两段模型都可用，引擎会自动经英语中转。

## 快速开始

想先翻译一句话，下载 **CLI** 即可。Go 项目可[直接安装 Go 包](#go-库)。C 项目可下载 **C SDK**，用 CLI 准备模型。

| Linux 平台 | 命令行与 HTTP 服务 | C 动态库、静态库与头文件 |
| --- | --- | --- |
| x86-64 | [下载 CLI · AMD64](https://github.com/AvrovaDonz2026/bergamot-go/releases/download/v0.0.1-DonzBuild/bergamot-go-v0.0.1-DonzBuild-linux-amd64.tar.gz) | [下载 C SDK · AMD64](https://github.com/AvrovaDonz2026/bergamot-go/releases/download/v0.0.1-DonzBuild/libbergamot-v0.0.1-DonzBuild-linux-amd64.tar.gz) |
| AArch64 | [下载 CLI · ARM64](https://github.com/AvrovaDonz2026/bergamot-go/releases/download/v0.0.1-DonzBuild/bergamot-go-v0.0.1-DonzBuild-linux-arm64.tar.gz) | [下载 C SDK · ARM64](https://github.com/AvrovaDonz2026/bergamot-go/releases/download/v0.0.1-DonzBuild/libbergamot-v0.0.1-DonzBuild-linux-arm64.tar.gz) |

以上下载对应 [v0.0.1-DonzBuild](https://github.com/AvrovaDonz2026/bergamot-go/releases/tag/v0.0.1-DonzBuild)，发布页提供 SHA256 校验文件。

**模型单独下载。** 以下示例共用当前目录下的 `./model_data`。首次使用英译德时，CLI 或 Go 示例会从 [Hugging Face](https://huggingface.co/serzhserg98/marian-mt-int8) 下载模型。之后可离线翻译，也可以把整个目录复制到另一台设备。

## 二进制工具

把对应架构的 CLI 压缩包放在空目录里，在该目录执行以下命令。

```bash
mkdir -p cli
tar -xzf bergamot-go-*.tar.gz -C cli --strip-components=1

./cli/translate -models-dir ./model_data -from en -to de -download \
  -text 'Good morning!'
```

省略 `-text` 时，程序从标准输入逐行读取文本。已有模型时，去掉 `-download` 即可离线翻译文件。

```bash
./cli/translate -models-dir ./model_data -from en -to de < input.txt > output.txt
```

### HTTP 服务

用同一个程序启动本地服务，复用刚才下载的模型。

```bash
./cli/translate -models-dir ./model_data -serve 127.0.0.1:8080
```

在另一个终端发送请求。响应中的 `text` 是译文，`route` 是实际使用的翻译路径。

```bash
curl -sS http://127.0.0.1:8080/translate \
  -H 'Content-Type: application/json' \
  -d '{"from":"en","to":"de","text":"Good morning!"}'
```

## Go 库

在 Go 1.24.1 或更高版本的模块中安装，无需安装 CLI 或 C 库。

```bash
go get github.com/AvrovaDonz2026/bergamot-go@v0.0.1-DonzBuild
```

将以下代码保存为 `main.go`，运行 `go run main.go`。只使用本地模型时，移除 `AutoDownload: true`。

```go
package main

import (
	"fmt"
	"log"

	"github.com/AvrovaDonz2026/bergamot-go"
)

func main() {
	engine, err := bergamot.New(bergamot.Config{
		ModelsDir:    "./model_data",
		AutoDownload: true,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer engine.Close()

	result, err := engine.Translate("en", "de", "Good morning!")
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Println(result.Text)
}
```

多个 goroutine 可以共用同一个引擎。一次翻译多条文本可调用 `engine.TranslateBatch("en", "de", []string{"Hello!", "Good morning!"})`，结果按输入顺序返回。所有请求完成后再关闭引擎。

## C 库

C SDK 只读取本地模型。先用[二进制工具](#二进制工具)准备英译德模型，然后将 C SDK 压缩包放到 `model_data` 所在的目录。使用系统 C 编译器编译 SDK 自带的 [translate.c](https://github.com/AvrovaDonz2026/bergamot-go/blob/v0.0.1-DonzBuild/examples/translate.c)。

```bash
mkdir -p sdk
tar -xzf libbergamot-*.tar.gz -C sdk --strip-components=1
cc sdk/translate.c -Lsdk -lbergamot -Wl,-rpath,'$ORIGIN' -o sdk/translate
./sdk/translate ./model_data en de 'Good morning!'
```

在自己的程序中引入 `libbergamot.h`，用 `bergamot_open` 打开模型目录，再调用 `bergamot_translate` 翻译 UTF-8 文本。每个返回的译文或错误字符串都要用 `bergamot_free` 释放。全部请求完成后调用 `bergamot_close` 关闭引擎。

---

[构建、静态链接与测试](https://github.com/AvrovaDonz2026/bergamot-go/blob/main/BUILD.md) · [架构与性能](https://github.com/AvrovaDonz2026/bergamot-go/blob/main/docs/ARCHITECTURE.md) · [BSD 3-Clause](LICENSE)
