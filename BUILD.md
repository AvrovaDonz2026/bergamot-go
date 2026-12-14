### 5. 发布构建与打包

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
sha256sum -c dist/*.sha256
```

归档名称包含 Git 版本与架构，例如：

```text
bergamot-go-v7.0.0-linux-amd64.tar.gz
bergamot-go-v7.0.0-linux-arm64.tar.gz
```

推送带有 `v*` 标签时也会触发构建。

