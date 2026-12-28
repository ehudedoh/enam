//! Persistent application configuration.
//!
//! Secrets never belong in this file. Configuration is stored under
//! `$XDG_CONFIG_HOME/enam/config.json` (or `~/.config/enam/config.json`) and is
//! written atomically with owner-only permissions.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::safety::emergency_stop::{clamp_interval_ms, DEFAULT_DOUBLE_ESCAPE_MS};
use crate::vision::observation::ObservationConfig;
use crate::vision::preprocess::PreprocessMode;

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WindowConfig {
    /// Last known top-left position in desktop coordinates. On Wayland this is
    /// informational only because clients cannot position toplevels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<i32>,
    #[serde(default = "default_true")]
    pub always_on_top: bool,
}

fn default_true() -> bool {
    true
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            x: None,
            y: None,
            always_on_top: true,
        }
    }
}

/// User safety settings. The emergency gesture is always available even when
/// no AI provider is configured.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EmergencyStopConfig {
    /// Maximum time between two Escape presses, in milliseconds.
    pub double_escape_ms: u64,
}

impl Default for EmergencyStopConfig {
    fn default() -> Self {
        Self {
            double_escape_ms: DEFAULT_DOUBLE_ESCAPE_MS,
        }
    }
}

impl EmergencyStopConfig {
    /// Effective double-Escape interval, clamped to a safe short range.
    pub fn double_escape_interval(&self) -> Duration {
        Duration::from_millis(clamp_interval_ms(self.double_escape_ms))
    }
}

/// Local screen observation settings. Queue bounds default to the selected
/// mode's safe memory budget and may be tightened explicitly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VisionConfig {
    pub mode: PreprocessMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_frames: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<usize>,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            mode: PreprocessMode::Balanced,
            max_frames: None,
            max_bytes: None,
        }
    }
}

impl VisionConfig {
    /// Resolve the complete observation pipeline configuration.
    pub fn observation_config(&self) -> ObservationConfig {
        let mut config = ObservationConfig::for_mode(self.mode);
        if let Some(max_frames) = self.max_frames {
            config.max_frames = max_frames;
        }
        if let Some(max_bytes) = self.max_bytes {
            config.max_bytes = max_bytes;
        }
        config
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub schema_version: u32,
    pub window: WindowConfig,
    pub emergency_stop: EmergencyStopConfig,
    pub vision: VisionConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            window: WindowConfig::default(),
            emergency_stop: EmergencyStopConfig::default(),
            vision: VisionConfig::default(),
        }
    }
}

#[derive(Debug)]
pub enum ConfigError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Parse {
        path: PathBuf,
        message: String,
    },
    UnsupportedSchema {
        found: u32,
        supported: u32,
    },
    NoHomeDirectory,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(
                    f,
                    "cannot access configuration {}: {source}",
                    path.display()
                )
            }
            Self::Parse { path, message } => {
                write!(f, "invalid configuration {}: {message}", path.display())
            }
            Self::UnsupportedSchema { found, supported } => write!(
                f,
                "configuration schema version {found} is newer than supported version {supported}"
            ),
            Self::NoHomeDirectory => write!(f, "cannot determine configuration directory"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Resolve the default configuration file path following the XDG Base
/// Directory Specification.
pub fn default_config_path() -> Result<PathBuf, ConfigError> {
    if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME") {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir).join("enam").join("config.json"));
        }
    }
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .ok_or(ConfigError::NoHomeDirectory)?;
    Ok(PathBuf::from(home)
        .join(".config")
        .join("enam")
        .join("config.json"))
}

pub struct ConfigStore {
    path: PathBuf,
    config: AppConfig,
}

impl ConfigStore {
    pub fn load(path: PathBuf) -> Result<Self, ConfigError> {
        let config = match fs::read_to_string(&path) {
            Ok(contents) => {
                let config: AppConfig =
                    serde_json::from_str(&contents).map_err(|err| ConfigError::Parse {
                        path: path.clone(),
                        message: err.to_string(),
                    })?;
                if config.schema_version > SCHEMA_VERSION {
                    return Err(ConfigError::UnsupportedSchema {
                        found: config.schema_version,
                        supported: SCHEMA_VERSION,
                    });
                }
                if let Err(message) = config.vision.observation_config().validate() {
                    return Err(ConfigError::Parse {
                        path: path.clone(),
                        message: format!("invalid vision configuration: {message}"),
                    });
                }
                config
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => AppConfig::default(),
            Err(source) => {
                return Err(ConfigError::Io {
                    path: path.clone(),
                    source,
                })
            }
        };
        Ok(Self { path, config })
    }

    /// Load the configuration, falling back to defaults on error while keeping
    /// the error so the UI can report it.
    pub fn load_or_default(path: PathBuf) -> (Self, Option<ConfigError>) {
        match Self::load(path.clone()) {
            Ok(store) => (store, None),
            Err(err) => {
                let store = Self {
                    path,
                    config: AppConfig::default(),
                };
                (store, Some(err))
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut AppConfig {
        &mut self.config
    }

    pub fn set_window_position(&mut self, x: i32, y: i32) {
        self.config.window.x = Some(x);
        self.config.window.y = Some(y);
    }

    pub fn save(&self) -> Result<(), ConfigError> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|source| ConfigError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let json =
            serde_json::to_string_pretty(&self.config).map_err(|err| ConfigError::Parse {
                path: self.path.clone(),
                message: err.to_string(),
            })?;

        let tmp_path = self.path.with_extension("json.tmp");
        let mut options = OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&tmp_path).map_err(|source| ConfigError::Io {
            path: tmp_path.clone(),
            source,
        })?;
        file.write_all(json.as_bytes())
            .and_then(|_| file.write_all(b"\n"))
            .and_then(|_| file.sync_all())
            .map_err(|source| ConfigError::Io {
                path: tmp_path.clone(),
                source,
            })?;
        drop(file);
        fs::rename(&tmp_path, &self.path).map_err(|source| ConfigError::Io {
            path: self.path.clone(),
            source,
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety::emergency_stop::{MAX_DOUBLE_ESCAPE_MS, MIN_DOUBLE_ESCAPE_MS};
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    fn temp_path(name: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir()
            .join(format!(
                "enam-config-test-{}-{}-{}",
                std::process::id(),
                name,
                id
            ))
            .join("config.json")
    }

    #[test]
    fn missing_file_yields_defaults_without_creating_it() {
        let path = temp_path("missing");
        let store = ConfigStore::load(path.clone()).unwrap();
        assert_eq!(store.config().schema_version, SCHEMA_VERSION);
        assert!(store.config().window.always_on_top);
        assert_eq!(store.config().window.x, None);
        assert_eq!(
            store.config().emergency_stop.double_escape_ms,
            DEFAULT_DOUBLE_ESCAPE_MS
        );
        assert!(!path.exists());
    }

    #[test]
    fn save_and_reload_roundtrip_persists_position() {
        let path = temp_path("roundtrip");
        let mut store = ConfigStore::load(path.clone()).unwrap();
        store.set_window_position(120, 48);
        store.save().unwrap();

        let loaded = ConfigStore::load(path.clone()).unwrap();
        assert_eq!(loaded.config().window.x, Some(120));
        assert_eq!(loaded.config().window.y, Some(48));
        assert!(loaded.config().window.always_on_top);

        // No leftover temporary file.
        assert!(!path.with_extension("json.tmp").exists());
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn malformed_file_is_reported_and_falls_back() {
        let path = temp_path("malformed");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "{ not json").unwrap();

        let (store, error) = ConfigStore::load_or_default(path.clone());
        assert!(error.is_some());
        assert_eq!(store.config(), &AppConfig::default());
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn future_schema_is_rejected() {
        let path = temp_path("schema");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, r#"{"schema_version": 99, "window": {}}"#).unwrap();

        let (store, error) = ConfigStore::load_or_default(path.clone());
        assert!(matches!(
            error,
            Some(ConfigError::UnsupportedSchema { found: 99, .. })
        ));
        assert_eq!(store.config().schema_version, SCHEMA_VERSION);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn partial_window_config_uses_defaults() {
        let path = temp_path("partial");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            r#"{"schema_version": 1, "window": {"x": 10, "y": 20}}"#,
        )
        .unwrap();

        let store = ConfigStore::load(path.clone()).unwrap();
        assert_eq!(store.config().window.x, Some(10));
        assert_eq!(store.config().window.y, Some(20));
        assert!(store.config().window.always_on_top);
        assert_eq!(
            store.config().emergency_stop.double_escape_ms,
            DEFAULT_DOUBLE_ESCAPE_MS
        );
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn emergency_stop_interval_is_configurable_and_clamped() {
        let path = temp_path("emergency");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            r#"{"schema_version": 1, "emergency_stop": {"double_escape_ms": 350}}"#,
        )
        .unwrap();
        let store = ConfigStore::load(path.clone()).unwrap();
        assert_eq!(store.config().emergency_stop.double_escape_ms, 350);
        assert_eq!(
            store.config().emergency_stop.double_escape_interval(),
            Duration::from_millis(350)
        );

        fs::write(
            &path,
            r#"{"schema_version": 1, "emergency_stop": {"double_escape_ms": 1}}"#,
        )
        .unwrap();
        let store = ConfigStore::load(path.clone()).unwrap();
        assert_eq!(store.config().emergency_stop.double_escape_ms, 1);
        assert_eq!(
            store.config().emergency_stop.double_escape_interval(),
            Duration::from_millis(MIN_DOUBLE_ESCAPE_MS)
        );

        fs::write(
            &path,
            r#"{"schema_version": 1, "emergency_stop": {"double_escape_ms": 999999}}"#,
        )
        .unwrap();
        let store = ConfigStore::load(path.clone()).unwrap();
        assert_eq!(
            store.config().emergency_stop.double_escape_interval(),
            Duration::from_millis(MAX_DOUBLE_ESCAPE_MS)
        );
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn emergency_stop_settings_roundtrip() {
        let path = temp_path("emergency-roundtrip");
        let mut store = ConfigStore::load(path.clone()).unwrap();
        store.config_mut().emergency_stop.double_escape_ms = 420;
        store.save().unwrap();

        let loaded = ConfigStore::load(path.clone()).unwrap();
        assert_eq!(loaded.config().emergency_stop.double_escape_ms, 420);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn vision_defaults_to_balanced_mode() {
        let config = VisionConfig::default();
        assert_eq!(config.mode, PreprocessMode::Balanced);
        assert_eq!(config.max_frames, None);
        assert_eq!(config.max_bytes, None);
        let observation = config.observation_config();
        assert_eq!(observation.mode, PreprocessMode::Balanced);
        assert!(observation.validate().is_ok());
    }

    #[test]
    fn vision_settings_roundtrip_and_apply_bounds() {
        let path = temp_path("vision-roundtrip");
        let mut store = ConfigStore::load(path.clone()).unwrap();
        store.config_mut().vision = VisionConfig {
            mode: PreprocessMode::HighDetail,
            max_frames: Some(3),
            max_bytes: Some(1024 * 1024),
        };
        store.save().unwrap();

        let loaded = ConfigStore::load(path.clone()).unwrap();
        let vision = &loaded.config().vision;
        assert_eq!(vision.mode, PreprocessMode::HighDetail);
        assert_eq!(vision.max_frames, Some(3));
        assert_eq!(vision.max_bytes, Some(1024 * 1024));
        let observation = vision.observation_config();
        assert_eq!(observation.max_frames, 3);
        assert_eq!(observation.max_bytes, 1024 * 1024);
        assert_eq!(observation.preprocess.max_edge, 2560);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn invalid_vision_settings_are_reported_and_fall_back() {
        let path = temp_path("vision-invalid");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            r#"{"schema_version": 1, "vision": {"mode": "low_resource", "max_frames": 0}}"#,
        )
        .unwrap();

        let (store, error) = ConfigStore::load_or_default(path.clone());
        assert!(matches!(error, Some(ConfigError::Parse { .. })));
        assert_eq!(store.config(), &AppConfig::default());

        fs::write(
            &path,
            r#"{"schema_version": 1, "vision": {"mode": "cinema"}}"#,
        )
        .unwrap();
        let (_, error) = ConfigStore::load_or_default(path.clone());
        assert!(matches!(error, Some(ConfigError::Parse { .. })));
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
