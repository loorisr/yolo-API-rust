//! Server configuration, read from the same environment variables as the Go version.
use crate::log::Level;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct Config {
    pub addr: String,
    pub model_path: PathBuf,
    pub img_size: usize,
    pub min_conf: f64,
    pub intra_threads: usize,
    pub pool_size: usize,
    pub api_key: String,
    pub max_body_mb: usize,
    pub log_level: Level,
}

impl Config {
    /// Parses the variables returned by `env`; empty values mean "default".
    pub fn load(env: impl Fn(&str) -> Option<String>) -> Result<Config, String> {
        let get = |key: &str| env(key).filter(|v| !v.is_empty());
        let int = |key: &str, default: usize, min: usize, max: usize| match get(key) {
            None => Ok(default),
            Some(v) => match v.trim().parse::<usize>() {
                Ok(n) if (min..=max).contains(&n) => Ok(n),
                _ => Err(format!("invalid {key}={v:?} (must be {min}..{max})")),
            },
        };

        // Refuse rather than silently skip a download or an integrity check.
        for key in ["MODEL_URL", "MODEL_SHA256"] {
            if get(key).is_some() {
                return Err(format!("{key} is not supported by the Rust version"));
            }
        }

        let min_conf = match get("MIN_CONF") {
            None => 0.25,
            Some(v) => parse_conf(&v).ok_or(format!("invalid MIN_CONF={v:?} (must be 0..1)"))?,
        };
        let log_level = match get("LOG_LEVEL")
            .unwrap_or_default()
            .trim()
            .to_lowercase()
            .as_str()
        {
            "" | "info" => Level::Info,
            "debug" => Level::Debug,
            "warn" | "warning" => Level::Warn,
            "error" => Level::Error,
            v => {
                return Err(format!(
                    "invalid LOG_LEVEL={v:?} (must be debug/info/warn/error)"
                ));
            }
        };

        // available_parallelism honours the container CPU quota.
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
        let pool_size = match int("POOL_SIZE", 0, 0, 64)? {
            0 => cpus.min(64),
            n => n,
        };
        let intra_threads = match int("INTRA_THREADS", 0, 0, 256)? {
            0 => (cpus / pool_size).max(1),
            n => n,
        };
        Ok(Config {
            addr: get("ADDR").unwrap_or(":8080".into()),
            model_path: get("MODEL_PATH")
                .unwrap_or("/models/yolo26n.onnx".into())
                .into(),
            img_size: int("IMG_SIZE", 640, 1, 2048)?,
            min_conf,
            intra_threads,
            pool_size,
            api_key: get("API_KEY").unwrap_or_default(),
            max_body_mb: int("MAX_BODY_MB", 8, 1, 64)?,
            log_level,
        })
    }

    /// Short model name: file name without extension or "-e2e" suffix.
    pub fn model_name(&self) -> String {
        let stem = self
            .model_path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        stem.strip_suffix("-e2e").unwrap_or(&stem).to_string()
    }
}

/// Parses a confidence threshold; NaN and infinities fail the range check.
pub fn parse_conf(v: &str) -> Option<f64> {
    v.trim().parse().ok().filter(|f| (0.0..=1.0).contains(f))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(vars: &[(&str, &str)]) -> Result<Config, String> {
        Config::load(|k| {
            vars.iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        })
    }

    #[test]
    fn defaults_and_empty_values() {
        let c = load(&[("API_KEY", ""), ("MODEL_URL", ""), ("POOL_SIZE", "")]).unwrap();
        assert_eq!(
            (c.addr.as_str(), c.img_size, c.max_body_mb),
            (":8080", 640, 8)
        );
        assert!(c.pool_size >= 1 && c.intra_threads >= 1);
        assert_eq!(c.model_name(), "yolo26n");
        assert_eq!(
            load(&[("MODEL_PATH", "/m/a-e2e.onnx")])
                .unwrap()
                .model_name(),
            "a"
        );
    }

    #[test]
    fn rejects_bad_values() {
        for bad in [
            ("POOL_SIZE", "65"),
            ("POOL_SIZE", "-1"),
            ("IMG_SIZE", "0"),
            ("MIN_CONF", "NaN"),
            ("MIN_CONF", "1.5"),
            ("MAX_BODY_MB", "x"),
            ("LOG_LEVEL", "loud"),
            ("MODEL_URL", "https://example.com/m.onnx"),
        ] {
            assert!(load(&[bad]).is_err(), "{bad:?}");
        }
    }
}
