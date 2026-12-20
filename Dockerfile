# syntax=docker/dockerfile:1
FROM rust:1.100-alpine AS builder
RUN apk add --no-cache musl-dev
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY tests ./tests
RUN cargo build --release --locked --jobs 8

# The binary is static and needs nothing else, not even a shell.
FROM scratch
COPY --from=builder /src/target/release/yolo-api /app/server
COPY models/yolo26n.onnx /models/yolo26n.onnx
COPY tests/testdata/bus.jpg /app/smoke.jpg
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD ["/app/server", "healthcheck"]
ENTRYPOINT ["/app/server"]
