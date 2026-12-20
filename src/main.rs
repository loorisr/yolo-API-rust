//! Snapshot in, detections out: YOLO26 on CPU, without ONNX Runtime.
mod config;
mod detector;
mod http;
mod labels;
mod log;

use config::Config;
use detector::Detector;
use http::{App, decode_image};
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use log::{Level, log};
use serde_json::json;
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::process::exit;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let result = match std::env::args().nth(1).as_deref() {
        Some("healthcheck") => Config::load(|key| std::env::var(key).ok())
            .and_then(|cfg| healthcheck(&cfg.addr).map_err(|e| e.to_string())),
        _ => run().await,
    };
    if let Err(e) = result {
        eprintln!("fatal: {e}");
        exit(1);
    }
}

/// Docker health check (the image has no shell): asks the local server for /ready.
/// Docker enforces the timeout.
fn healthcheck(addr: &str) -> std::io::Result<()> {
    let mut stream = if addr.starts_with(':') {
        TcpStream::connect(format!("127.0.0.1{addr}"))?
    } else {
        TcpStream::connect(addr)?
    };
    stream.write_all(b"GET /ready HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
    let mut status = String::new();
    BufReader::new(stream).read_line(&mut status)?;
    if status.split(' ').nth(1) == Some("200") {
        Ok(())
    } else {
        Err(std::io::Error::other(format!("not ready: {status:?}")))
    }
}

async fn run() -> Result<(), String> {
    let cfg = Config::load(|key| std::env::var(key).ok())?;
    log::set_level(cfg.log_level);
    let mut term = signal(SignalKind::terminate()).map_err(|e| e.to_string())?;
    let mut int = signal(SignalKind::interrupt()).map_err(|e| e.to_string())?;
    let listener = bind(&cfg.addr)
        .await
        .map_err(|e| format!("listen {}: {e}", cfg.addr))?;
    log(
        Level::Info,
        "listening",
        json!({"addr": cfg.addr, "model": cfg.model_path}),
    );

    // Load in the background so /health answers at once; a failure exits
    // non-zero and lets Docker restart the container.
    let app = App::new(cfg.clone());
    let loading = app.clone();
    tokio::task::spawn_blocking(move || match load(&cfg) {
        Ok(det) => loading.set_detector(det),
        Err(e) => {
            eprintln!("fatal: model load: {e}");
            exit(1);
        }
    });

    let service = TowerToHyperService::new(app.router());
    let graceful = GracefulShutdown::new();
    loop {
        let stream = tokio::select! {
            conn = listener.accept() => match conn {
                Ok((stream, _)) => stream,
                Err(e) => {
                    // Typically out of file descriptors: let connections close.
                    log(Level::Error, "accept failed", json!({"error": e.to_string()}));
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
            },
            _ = term.recv() => break,
            _ = int.recv() => break,
        };
        // This timeout also covers idle keep-alive connections.
        let conn = hyper::server::conn::http1::Builder::new()
            .timer(TokioTimer::new())
            .header_read_timeout(Duration::from_secs(120))
            .serve_connection(TokioIo::new(stream), service.clone());
        let conn = graceful.watch(conn);
        tokio::spawn(async move {
            let _ = conn.await; // the client went away
        });
    }

    log(Level::Info, "shutting down", json!({}));
    app.drain();
    drop(listener);
    tokio::select! {
        _ = graceful.shutdown() => {}
        _ = tokio::time::sleep(Duration::from_secs(10)) => {
            log(Level::Warn, "graceful shutdown incomplete", json!({}));
        }
        _ = term.recv() => {}
        _ = int.recv() => {}
    }
    // Do not wait for a blocking task (model load, inference) still running.
    exit(0);
}

/// Binds Go-style addresses: ":8080" means every interface, IPv6 and IPv4.
async fn bind(addr: &str) -> std::io::Result<TcpListener> {
    if !addr.starts_with(':') {
        return TcpListener::bind(addr).await;
    }
    match TcpListener::bind(format!("[::]{addr}")).await {
        Ok(listener) => Ok(listener),
        Err(_) => TcpListener::bind(format!("0.0.0.0{addr}")).await,
    }
}

/// Loads the model and proves the whole pipeline on a sample image.
fn load(cfg: &Config) -> Result<Detector, String> {
    let threads = cfg.pool_size * cfg.intra_threads;
    let det = Detector::load(&cfg.model_path, cfg.img_size, threads)?;
    log(
        Level::Info,
        "detector ready",
        json!({
            "model": cfg.model_name(), "layout": det.layout.name(), "pool": cfg.pool_size,
            "threads": threads, "img_size": cfg.img_size,
        }),
    );
    let sample = ["/app/smoke.jpg", "tests/testdata/bus.jpg"]
        .iter()
        .find_map(|path| std::fs::read(path).ok());
    let Some(sample) = sample else {
        log(
            Level::Warn,
            "no sample image, smoke detection skipped",
            json!({}),
        );
        return Ok(det);
    };
    let img = decode_image(&sample).map_err(|e| format!("sample image: {}", e.0))?;
    let (found, ms) = det.detect(det.preprocess(img), cfg.min_conf as f32, &HashSet::new())?;
    log(
        Level::Info,
        "startup smoke detection",
        json!({"objects": found.len(), "inference_ms": ms}),
    );
    Ok(det)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn healthcheck_follows_ready_status() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            for status in ["200 OK", "503 Service Unavailable"] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut lines = BufReader::new(stream.try_clone().unwrap()).lines();
                assert_eq!(lines.next().unwrap().unwrap(), "GET /ready HTTP/1.1");
                while !lines.next().unwrap().unwrap().is_empty() {}
                write!(stream, "HTTP/1.1 {status}\r\n\r\n").unwrap();
            }
        });
        assert!(healthcheck(&format!(":{port}")).is_ok());
        assert!(healthcheck(&format!("127.0.0.1:{port}")).is_err());
        server.join().unwrap();
        assert!(healthcheck(&format!(":{port}")).is_err(), "server gone");
    }
}
