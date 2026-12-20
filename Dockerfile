# syntax=docker/dockerfile:1
FROM rust:1.100-alpine AS builder
RUN apk add --no-cache musl-dev
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY tests ./tests
RUN cargo build --release --locked --jobs 8

# The binary is static; Alpine only provides the shell and wget used by the
# health check and by `docker exec`.
FROM alpine:3.25 AS runtime
# Security fixes published since the base image was built.
RUN apk upgrade --no-cache
RUN adduser -D -u 10001 app
COPY --from=builder /src/target/release/yolo-api /app/server
COPY models/yolo26n.onnx /models/yolo26n.onnx
COPY tests/testdata/bus.jpg /app/smoke.jpg
USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD wget -qO- http://127.0.0.1:8080/ready | grep -q '"ready":true'
ENTRYPOINT ["/app/server"]
