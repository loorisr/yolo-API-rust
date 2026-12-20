//! HTTP API, compatible with the Go version (see openapi.yaml).
use crate::config::{Config, parse_conf};
use crate::detector::{Detection, Detector};
use crate::labels::LABELS;
use crate::log::{Level, log};
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::Response;
use http_body_util::BodyExt;
use image::{DynamicImage, ImageReader};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write;
use std::io::Cursor;
use std::mem::take;
use std::path::{Path, absolute};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;
use tokio::task::spawn_blocking;
use tokio::time::timeout;

/// Largest accepted image side, checked before decoding the pixels.
const MAX_DIMENSION: u32 = 4096;
const BODY_TIMEOUT: Duration = Duration::from_secs(15);
const POOL_WAIT: Duration = Duration::from_secs(30);

#[derive(Default)]
struct Metrics {
    requests: BTreeMap<(&'static str, u16), u64>,
    detections: usize,
    infer_secs: f64,
    rejections: u64,
}

pub struct App {
    cfg: Config,
    model: String,
    detector: OnceLock<Arc<Detector>>,
    draining: AtomicBool,
    metrics: Mutex<Metrics>,
    /// In-flight /v1/detect requests: bounds memory, refuses when full.
    requests: Semaphore,
    /// Full-size images decoded at once.
    decodes: Arc<Semaphore>,
    /// Concurrent inferences (POOL_SIZE); closed to refuse queued work.
    inferences: Arc<Semaphore>,
}

struct ApiError {
    status: StatusCode,
    msg: String,
    /// Load shedding: counted in /metrics and answered with Retry-After.
    retry: bool,
}

fn bad_request(msg: impl Into<String>) -> ApiError {
    ApiError {
        status: StatusCode::BAD_REQUEST,
        msg: msg.into(),
        retry: false,
    }
}

fn unavailable(msg: &str) -> ApiError {
    ApiError {
        status: StatusCode::SERVICE_UNAVAILABLE,
        msg: msg.into(),
        retry: true,
    }
}

impl App {
    pub fn new(cfg: Config) -> Arc<App> {
        let pool = cfg.pool_size;
        Arc::new(App {
            model: cfg.model_name(),
            detector: OnceLock::new(),
            draining: AtomicBool::new(false),
            metrics: Mutex::default(),
            requests: Semaphore::new(4 * pool),
            decodes: Arc::new(Semaphore::new(2 * pool.min(8))),
            inferences: Arc::new(Semaphore::new(pool)),
            cfg,
        })
    }

    pub fn router(self: &Arc<App>) -> Router {
        Router::new()
            .fallback(handle)
            .layer(DefaultBodyLimit::max(self.cfg.max_body_mb << 20))
            .with_state(self.clone())
    }

    /// Makes /ready return 200.
    pub fn set_detector(&self, det: Detector) {
        let _ = self.detector.set(Arc::new(det));
    }

    /// Refuses new and queued detections; running ones finish.
    pub fn drain(&self) {
        self.draining.store(true, Ordering::Relaxed);
        self.inferences.close();
    }

    fn ready(&self) -> Option<&Arc<Detector>> {
        self.detector
            .get()
            .filter(|_| !self.draining.load(Ordering::Relaxed))
    }

    fn authorized(&self, headers: &HeaderMap) -> bool {
        if self.cfg.api_key.is_empty() {
            return true;
        }
        let get = |name| {
            headers
                .get(name)
                .and_then(|v: &HeaderValue| v.to_str().ok())
        };
        let bearer = || {
            let (scheme, key) = get("authorization")?.split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then(|| key.trim())
        };
        let key = get("x-api-key")
            .filter(|k| !k.is_empty())
            .or_else(bearer)
            .unwrap_or("");
        key.as_bytes().ct_eq(self.cfg.api_key.as_bytes()).into()
    }

    fn ready_body(&self) -> (StatusCode, Value) {
        match self.ready() {
            None => (StatusCode::SERVICE_UNAVAILABLE, json!({"ready": false})),
            Some(det) => (
                StatusCode::OK,
                json!({
                    "ready": true,
                    "model": self.model,
                    "layout": det.layout.name(),
                    "pool_size": self.cfg.pool_size,
                    // Field kept for compatibility: this version does not use ORT.
                    "ort_version": "rten",
                }),
            ),
        }
    }

    fn models(&self) -> Value {
        let abs = |p: &Path| absolute(p).unwrap_or_else(|_| p.to_path_buf());
        let active = abs(&self.cfg.model_path);
        let mut seen = HashSet::new();
        let mut models = Vec::new();
        let own_dir = self.cfg.model_path.parent().unwrap_or(Path::new("."));
        for dir in [
            own_dir,
            Path::new("/models_custom"),
            Path::new("models"),
            Path::new("models_custom"),
        ] {
            let files: BTreeSet<_> = std::fs::read_dir(abs(dir))
                .into_iter()
                .flatten()
                .flatten()
                .map(|entry| entry.path())
                .filter(|p| p.extension().is_some_and(|e| e == "onnx"))
                .collect();
            for path in files {
                let Some(meta) = std::fs::metadata(&path).ok().filter(|m| !m.is_dir()) else {
                    continue;
                };
                if seen.insert(path.clone()) {
                    models.push(json!({
                        "name": path.file_stem().unwrap_or_default().to_string_lossy(),
                        "size_mb": meta.len() as f64 / (1 << 20) as f64,
                        "active": path == active,
                    }));
                }
            }
        }
        json!({"active": self.model, "models": models})
    }

    fn metrics_text(&self) -> String {
        let m = self.metrics.lock().unwrap();
        let mut s = String::new();
        let head = |s: &mut String, name: &str, kind: &str, help: &str| {
            let _ = writeln!(
                s,
                "# HELP yolo_api_{name} {help}\n# TYPE yolo_api_{name} {kind}"
            );
        };
        head(
            &mut s,
            "requests_total",
            "counter",
            "HTTP requests by path and status.",
        );
        for ((path, status), n) in &m.requests {
            let _ = writeln!(
                s,
                "yolo_api_requests_total{{path=\"{path}\",status=\"{status}\"}} {n}"
            );
        }
        head(
            &mut s,
            "detections_total",
            "counter",
            "Total detections returned.",
        );
        let _ = writeln!(s, "yolo_api_detections_total {}", m.detections);
        head(
            &mut s,
            "inference_seconds_total",
            "counter",
            "Cumulative inference time.",
        );
        let _ = writeln!(s, "yolo_api_inference_seconds_total {:.6}", m.infer_secs);
        head(
            &mut s,
            "rejections_total",
            "counter",
            "Requests rejected for load shedding.",
        );
        let _ = writeln!(s, "yolo_api_rejections_total {}", m.rejections);
        head(
            &mut s,
            "ready",
            "gauge",
            "Whether the model is loaded and ready.",
        );
        let _ = writeln!(s, "yolo_api_ready {}", self.ready().is_some() as u8);
        s
    }

    async fn detect(&self, req: &mut Request, request_id: &str) -> Result<Value, ApiError> {
        let Some(det) = self.ready().cloned() else {
            return Err(ApiError {
                retry: false,
                ..unavailable("model not ready")
            });
        };
        let _request = self
            .requests
            .try_acquire()
            .map_err(|_| unavailable("server busy, try again"))?;
        let (min_conf, classes) = self.query(req.uri().query().unwrap_or(""))?;
        let raw = timeout(BODY_TIMEOUT, read_image(req))
            .await
            .map_err(|_| bad_request("cannot read image"))??;

        // Permits move into the blocking tasks: those keep running, and using
        // memory, when the client disconnects and this future is dropped.
        let permit = self
            .decodes
            .clone()
            .acquire_owned()
            .await
            .expect("never closed");
        let d = det.clone();
        let input = spawn_blocking(move || {
            let _permit = permit;
            decode_image(&raw).map(|img| d.preprocess(img))
        })
        .await
        .map_err(|e| internal(request_id, e))??;
        let (width, height) = (input.width, input.height);

        let permit = timeout(POOL_WAIT, self.inferences.clone().acquire_owned())
            .await
            .map_err(|_| unavailable("server busy, try again"))?
            .map_err(|_| unavailable("server shutting down"))?;
        let (dets, ms) = spawn_blocking(move || {
            let _permit = permit;
            det.detect(input, min_conf as f32, &classes)
        })
        .await
        .map_err(|e| internal(request_id, e))?
        .map_err(|e| internal(request_id, e))?;

        let mut m = self.metrics.lock().unwrap();
        m.detections += dets.len();
        m.infer_secs += ms / 1000.0;
        Ok(json!({
            "model": self.model, "width": width, "height": height, "inference_ms": ms,
            "request_id": request_id,
            "detections": dets.iter().map(detection_json).collect::<Vec<_>>(),
        }))
    }

    fn query(&self, query: &str) -> Result<(f64, HashSet<usize>), ApiError> {
        let get = |key: &str| {
            form_urlencoded::parse(query.as_bytes())
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.into_owned())
                .unwrap_or_default()
        };
        let conf = get("min_conf");
        let min_conf = match conf.as_str() {
            "" => self.cfg.min_conf,
            v => parse_conf(v)
                .ok_or_else(|| bad_request(format!("invalid min_conf {v:?} (must be 0..1)")))?,
        };
        let filter = get("classes");
        let mut classes = HashSet::new();
        for part in filter.split(',').filter(|p| !p.trim().is_empty()) {
            let name = part.trim().to_lowercase();
            let id = LABELS.iter().position(|l| *l == name);
            classes.insert(id.ok_or_else(|| bad_request(format!("unknown class {part:?}")))?);
        }
        if classes.is_empty() && !filter.trim().is_empty() {
            return Err(bad_request(format!(
                "classes filter {filter:?} resolves to no classes"
            )));
        }
        Ok((min_conf, classes))
    }
}

fn internal(request_id: &str, e: impl std::fmt::Display) -> ApiError {
    log(
        Level::Error,
        "detect failed",
        json!({"request_id": request_id, "error": e.to_string()}),
    );
    ApiError {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        msg: "inference failed".into(),
        retry: false,
    }
}

fn detection_json(d: &Detection) -> Value {
    let rect = |b: &[f64; 4]| json!({"x_min": b[0], "y_min": b[1], "x_max": b[2], "y_max": b[3]});
    json!({
        "class_id": d.class_id,
        "label": LABELS[d.class_id],
        "confidence": d.confidence,
        "box": rect(&d.bbox),
        "box_norm": rect(&d.norm),
    })
}

/// Reads the rest of a refused upload without keeping it. Closing the
/// connection while a proxy is still sending makes it answer 502 instead.
async fn discard(mut body: Body, mut limit: usize) {
    while let Some(Ok(frame)) = body.frame().await {
        let len = frame.data_ref().map_or(0, Bytes::len);
        if len > limit {
            return;
        }
        limit -= len;
    }
}

/// Reads the image from the multipart field `image` or from the raw body.
async fn read_image(req: &mut Request) -> Result<Bytes, ApiError> {
    let body_error = |status: StatusCode, msg: &str| match status {
        StatusCode::PAYLOAD_TOO_LARGE => ApiError {
            status,
            msg: "body too large".into(),
            retry: false,
        },
        _ => bad_request(msg),
    };
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok());
    let media = content_type
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase();
    let raw = match media.as_str() {
        "multipart/form-data" => {
            const INVALID: &str = "invalid multipart body";
            let mut parts = Multipart::from_request(take(req), &())
                .await
                .map_err(|_| bad_request(INVALID))?;
            loop {
                let part = parts
                    .next_field()
                    .await
                    .map_err(|e| body_error(e.status(), INVALID))?;
                let part =
                    part.ok_or_else(|| bad_request("multipart field \"image\" is required"))?;
                if part.name() == Some("image") {
                    break part
                        .bytes()
                        .await
                        .map_err(|e| body_error(e.status(), "cannot read image"))?;
                }
            }
        }
        "image/jpeg" | "image/jpg" | "image/png" => Bytes::from_request(take(req), &())
            .await
            .map_err(|e| body_error(e.status(), "cannot read image"))?,
        _ => {
            return Err(bad_request(
                "unsupported content type (use multipart field \"image\" or raw image/jpeg|image/png)",
            ));
        }
    };
    if raw.is_empty() {
        Err(bad_request("empty image"))
    } else {
        Ok(raw)
    }
}

/// Decodes a JPEG/PNG after checking its header against MAX_DIMENSION.
pub fn decode_image(raw: &[u8]) -> Result<DynamicImage, ApiErrorMessage> {
    let bad =
        |e: &dyn std::fmt::Display| ApiErrorMessage(format!("bad image (jpeg/png required): {e}"));
    let reader = || ImageReader::new(Cursor::new(raw)).with_guessed_format();
    let (w, h) = reader()
        .map_err(|e| bad(&e))?
        .into_dimensions()
        .map_err(|e| bad(&e))?;
    if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
        return Err(ApiErrorMessage(format!(
            "image dimensions {w}x{h} exceed limits (max {MAX_DIMENSION}x{MAX_DIMENSION})"
        )));
    }
    if raw.starts_with(&[0xff, 0xd8]) && !jpeg_complete(raw) {
        return Err(bad(&"unexpected end of file"));
    }
    reader().map_err(|e| bad(&e))?.decode().map_err(|e| bad(&e))
}

/// The JPEG decoder fills missing data with gray instead of failing, which
/// would report "nothing detected" for a truncated snapshot. A complete file
/// has an end marker after its last scan (an EXIF thumbnail has its own).
fn jpeg_complete(raw: &[u8]) -> bool {
    let last = |marker: u8| raw.windows(2).rposition(|w| w == [0xff, marker]);
    last(0xd9) > last(0xda)
}

/// A client-facing description of an unusable image.
#[derive(Debug)]
pub struct ApiErrorMessage(pub String);

impl From<ApiErrorMessage> for ApiError {
    fn from(e: ApiErrorMessage) -> ApiError {
        bad_request(e.0)
    }
}

/// Reuses the caller's X-Request-ID if it is short printable ASCII.
fn request_id(headers: &HeaderMap) -> String {
    let given = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .trim();
    if !given.is_empty() && given.len() <= 128 && given.bytes().all(|b| (0x20..=0x7e).contains(&b))
    {
        return given.to_string();
    }
    let mut id = [0u8; 16];
    getrandom::fill(&mut id).expect("system random source");
    id.iter().map(|b| format!("{b:02x}")).collect()
}

async fn handle(State(app): State<Arc<App>>, mut req: Request) -> Response {
    let start = Instant::now();
    let id = request_id(req.headers());
    let (method, path) = (req.method().clone(), req.uri().path().to_string());
    // Unknown paths share one metrics label so clients cannot grow the map.
    let (label, allow) = match path.as_str() {
        "/health" => ("/health", Method::GET),
        "/ready" => ("/ready", Method::GET),
        "/metrics" => ("/metrics", Method::GET),
        "/v1/models" => ("/v1/models", Method::GET),
        "/v1/detect" => ("/v1/detect", Method::POST),
        _ => ("other", method.clone()),
    };
    let error = |status, msg: &str| {
        Err(ApiError {
            status,
            msg: msg.into(),
            retry: false,
        })
    };
    let mut content_type = "application/json";

    let result = if label.starts_with("/v1/") && !app.authorized(req.headers()) {
        error(StatusCode::UNAUTHORIZED, "missing or invalid API key")
    } else if method != allow {
        error(StatusCode::METHOD_NOT_ALLOWED, "method not allowed")
    } else {
        match label {
            "/health" => Ok((StatusCode::OK, json!({"status": "ok"}).to_string())),
            "/ready" => {
                let (status, body) = app.ready_body();
                Ok((status, body.to_string()))
            }
            "/metrics" => {
                content_type = "text/plain; version=0.0.4; charset=utf-8";
                Ok((StatusCode::OK, app.metrics_text()))
            }
            "/v1/models" => Ok((StatusCode::OK, app.models().to_string())),
            "/v1/detect" => app
                .detect(&mut req, &id)
                .await
                .map(|v| (StatusCode::OK, v.to_string())),
            _ => error(StatusCode::NOT_FOUND, "not found"),
        }
    };

    if result.is_err() {
        let _ = timeout(
            BODY_TIMEOUT,
            discard(req.into_body(), app.cfg.max_body_mb << 20),
        )
        .await;
    }
    let retry = matches!(&result, Err(e) if e.retry);
    let (status, body) = result.unwrap_or_else(|e| {
        (
            e.status,
            json!({"error": e.msg, "request_id": id}).to_string(),
        )
    });
    {
        let mut m = app.metrics.lock().unwrap();
        *m.requests.entry((label, status.as_u16())).or_default() += 1;
        m.rejections += retry as u64;
    }
    // Probes would otherwise flood the logs.
    let level = if matches!(label, "/health" | "/ready") {
        Level::Debug
    } else {
        Level::Info
    };
    log(
        level,
        "request",
        json!({
            "request_id": id, "method": method.as_str(), "path": path, "status": status.as_u16(),
            "duration_ms": start.elapsed().as_micros() as f64 / 1000.0,
        }),
    );

    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() = status;
    let headers = resp.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(
        "x-request-id",
        HeaderValue::from_str(&id).expect("printable ASCII"),
    );
    if retry {
        headers.insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
    }
    if status == StatusCode::METHOD_NOT_ALLOWED {
        headers.insert(
            header::ALLOW,
            HeaderValue::from_str(allow.as_str()).expect("GET or POST"),
        );
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::Full;
    use tower::ServiceExt;

    const BUS: &[u8] = include_bytes!("../tests/testdata/bus.jpg");

    fn app(vars: &[(&str, &str)]) -> Arc<App> {
        let cfg = Config::load(|k| match k {
            "MODEL_PATH" => Some("models/yolo26n.onnx".into()),
            "POOL_SIZE" => Some("1".into()),
            _ => vars
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string()),
        });
        App::new(cfg.unwrap())
    }

    fn loaded(vars: &[(&str, &str)]) -> Arc<App> {
        let app = app(vars);
        app.set_detector(Detector::load(&app.cfg.model_path, 640, 2).unwrap());
        app
    }

    async fn send(app: &Arc<App>, req: Request) -> (u16, HeaderMap, String) {
        let resp = app.router().oneshot(req).await.unwrap();
        let (parts, body) = resp.into_parts();
        let body = body.collect().await.unwrap().to_bytes();
        (
            parts.status.as_u16(),
            parts.headers,
            String::from_utf8(body.to_vec()).unwrap(),
        )
    }

    fn get(path: &str) -> Request {
        Request::get(path).body(Body::empty()).unwrap()
    }

    fn post(path: &str, content_type: &str, body: impl Into<Body>) -> Request {
        Request::post(path)
            .header("content-type", content_type)
            .body(body.into())
            .unwrap()
    }

    fn multipart(field: &str, data: &[u8]) -> Request {
        let mut body =
            b"--B\r\nContent-Disposition: form-data; name=\"note\"\r\n\r\nhi\r\n".to_vec();
        body.extend(
            format!(
                "--B\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"a\"\r\n\r\n"
            )
            .bytes(),
        );
        body.extend(data);
        body.extend(b"\r\n--B--\r\n");
        post("/v1/detect", "multipart/form-data; boundary=B", body)
    }

    #[tokio::test]
    async fn refused_uploads_are_read_to_the_end() {
        let app = loaded(&[("API_KEY", "k")]);
        for (path, key, content_type, want) in [
            ("/v1/detect?classes=nope", "k", "image/jpeg", 400),
            ("/v1/detect", "k", "text/plain", 400),
            ("/v1/detect", "bad", "image/jpeg", 401),
        ] {
            let read = Arc::new(AtomicBool::new(false));
            let seen = read.clone();
            let body = Full::new(Bytes::from_static(BUS)).map_frame(move |f| {
                seen.store(true, Ordering::Relaxed);
                f
            });
            let mut req = post(path, content_type, Body::new(body));
            req.headers_mut()
                .insert("x-api-key", HeaderValue::from_static(key));
            assert_eq!(send(&app, req).await.0, want);
            assert!(read.load(Ordering::Relaxed), "{path} {content_type}");
        }
    }

    #[tokio::test]
    async fn probes_before_and_after_load() {
        let app = app(&[]);
        assert_eq!(send(&app, get("/health")).await.0, 200);
        let (status, _, body) = send(&app, get("/ready")).await;
        assert_eq!((status, body.as_str()), (503, r#"{"ready":false}"#));
        let (status, headers, _) = send(&app, post("/v1/detect", "image/jpeg", BUS)).await;
        assert_eq!((status, headers.contains_key("retry-after")), (503, false));

        app.set_detector(Detector::load(&app.cfg.model_path, 640, 2).unwrap());
        let (status, _, body) = send(&app, get("/ready")).await;
        assert_eq!(status, 200);
        assert!(body.contains(r#""layout":"raw+nms""#), "{body}");
        app.drain();
        assert_eq!(send(&app, get("/ready")).await.0, 503);
    }

    #[tokio::test]
    async fn detects_bus_and_people() {
        let app = loaded(&[]);
        for req in [
            multipart("image", BUS),
            post("/v1/detect", "image/jpeg", BUS),
        ] {
            let (status, headers, body) = send(&app, req).await;
            assert_eq!(status, 200, "{body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!((&v["width"], &v["height"]), (&json!(810), &json!(1080)));
            assert_eq!(v["request_id"], headers["x-request-id"].to_str().unwrap());
            let dets = v["detections"].as_array().unwrap();
            let count = |l: &str| dets.iter().filter(|d| d["label"] == l).count();
            assert!(count("bus") == 1 && count("person") >= 3, "{body}");
        }
        let (_, _, body) = send(
            &app,
            post("/v1/detect?classes=%20BUS,&min_conf=0.5", "image/jpeg", BUS),
        )
        .await;
        assert_eq!(body.matches("class_id").count(), 1, "{body}");
        let (_, _, metrics) = send(&app, get("/metrics")).await;
        assert!(metrics.contains(r#"yolo_api_requests_total{path="/v1/detect",status="200"} 3"#));
    }

    #[tokio::test]
    async fn bad_inputs() {
        let app = loaded(&[("MAX_BODY_MB", "1")]);
        let mut huge_png = Vec::new();
        image::GrayImage::new(4097, 1)
            .write_to(&mut Cursor::new(&mut huge_png), image::ImageFormat::Png)
            .unwrap();
        let big = vec![0u8; (1 << 20) + 1];
        for (req, want, msg) in [
            (
                post("/v1/detect?min_conf=2", "image/jpeg", BUS),
                400,
                "invalid min_conf",
            ),
            (
                post("/v1/detect?min_conf=NaN", "image/jpeg", BUS),
                400,
                "invalid min_conf",
            ),
            (
                post("/v1/detect?classes=nope", "image/jpeg", BUS),
                400,
                "unknown class",
            ),
            (
                post("/v1/detect?classes=,", "image/jpeg", BUS),
                400,
                "resolves to no classes",
            ),
            (
                post("/v1/detect", "image/jpeg", "not an image"),
                400,
                "bad image",
            ),
            (
                post("/v1/detect", "image/jpeg", &BUS[..5000]),
                400,
                "bad image",
            ),
            (
                post("/v1/detect", "image/png", huge_png),
                400,
                "exceed limits",
            ),
            (post("/v1/detect", "image/png", ""), 400, "empty image"),
            (
                post("/v1/detect", "application/json", "{}"),
                400,
                "unsupported content type",
            ),
            (
                post("/v1/detect", "multipart/form-data", "x"),
                400,
                "invalid multipart",
            ),
            (multipart("other", BUS), 400, "is required"),
            (multipart("image", &big), 413, "too large"),
            (
                post("/v1/detect", "image/jpeg", big.clone()),
                413,
                "too large",
            ),
            (get("/v1/detect"), 405, "method not allowed"),
            (get("/nope"), 404, "not found"),
        ] {
            let (status, headers, body) = send(&app, req).await;
            assert!(
                status == want && body.contains(msg),
                "want {want} {msg}, got {status} {body}"
            );
            assert_eq!(headers["content-type"], "application/json");
            assert!(body.contains("request_id"));
        }
    }

    #[tokio::test]
    async fn auth_and_request_id() {
        let app = app(&[("API_KEY", "secret")]);
        let with = |name: &str, value: &str| {
            Request::get("/v1/models")
                .header(name, value)
                .body(Body::empty())
                .unwrap()
        };
        assert_eq!(send(&app, get("/v1/models")).await.0, 401);
        assert_eq!(send(&app, with("x-api-key", "wrong")).await.0, 401);
        assert_eq!(send(&app, with("x-api-key", "secret")).await.0, 200);
        let (status, _, body) = send(&app, with("authorization", "bearer secret")).await;
        assert_eq!(
            (status, body.matches(r#""active":true"#).count()),
            (200, 1),
            "{body}"
        );
        assert_eq!(send(&app, get("/health")).await.0, 200);

        let id = async |v: &str| {
            send(&app, with("x-request-id", v)).await.1["x-request-id"]
                .to_str()
                .unwrap()
                .to_string()
        };
        assert_eq!(id("nvr-42").await, "nvr-42");
        assert_eq!(id(&"x".repeat(129)).await.len(), 32);
    }

    #[tokio::test]
    async fn sheds_load_when_full() {
        let app = loaded(&[]);
        let _all = app.requests.acquire_many(4).await.unwrap();
        let (status, headers, _) = send(&app, post("/v1/detect", "image/jpeg", BUS)).await;
        assert_eq!(
            (status, headers["retry-after"].to_str().unwrap()),
            (503, "5")
        );
        assert!(
            send(&app, get("/metrics"))
                .await
                .2
                .contains("yolo_api_rejections_total 1")
        );
    }
}
