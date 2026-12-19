//! JSON log lines on stdout, in the same shape as the Go version (log/slog).
use serde_json::{Map, Value, json};
use std::io::Write;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::SystemTime;

#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

static MIN_LEVEL: AtomicU8 = AtomicU8::new(Level::Info as u8);

pub fn set_level(level: Level) {
    MIN_LEVEL.store(level as u8, Ordering::Relaxed);
}

/// Writes one line; `fields` must be a JSON object.
pub fn log(level: Level, msg: &str, fields: Value) {
    if (level as u8) < MIN_LEVEL.load(Ordering::Relaxed) {
        return;
    }
    let mut line = Map::new();
    let time = humantime::format_rfc3339_nanos(SystemTime::now()).to_string();
    line.insert("time".into(), json!(time));
    line.insert("level".into(), json!(format!("{level:?}").to_uppercase()));
    line.insert("msg".into(), json!(msg));
    if let Value::Object(fields) = fields {
        line.extend(fields);
    }
    // A closed stdout must not take the server down.
    let _ = writeln!(std::io::stdout(), "{}", Value::Object(line));
}
