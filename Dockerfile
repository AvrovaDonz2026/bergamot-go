# 构建阶段
FROM golang:bookworm AS builder

WORKDIR /src
ENV GOTOOLCHAIN=auto

COPY . .

RUN git config --global --add safe.directory /src \
    && bash scripts/build_release.sh dist \
    && mkdir -p /out \
    && tar -xzf dist/*.tar.gz -C /out --strip-components=1

FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /out/translate /usr/local/bin/translate

VOLUME ["/app/model_data"]

EXPOSE 8080
ENTRYPOINT ["translate"]
CMD ["-serve", ":8080", "-models-dir", "/app/model_data", "-download"]
