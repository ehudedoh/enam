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

use crate::audio::capture::{AudioCaptureOptions, DEFAULT_MAX_BUFFER_SECONDS};
use crate::audio::language::SpeechLanguage;
use crate::audio::model::WhisperModelSize;
use crate::audio::stt::SttConfig;
use crate::audio::vad::VadConfig;
use crate::brain::provider::ProviderConfig;
use crate::control::permissions::PermissionSet;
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

/// Local audio input, speech recognition, and speech playback settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    /// CPAL input device name. `None` uses the system default microphone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_device: Option<String>,
    pub language: SpeechLanguage,
    pub model: WhisperModelSize,
    /// Optional explicit path to a whisper.cpp GGML model (including
    /// quantized models). `None` uses the managed model directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<PathBuf>,
    pub max_buffer_seconds: u32,
    pub whisper_threads: u16,
    pub tts_enabled: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            input_device: None,
            language: SpeechLanguage::English,
            model: WhisperModelSize::Base,
            model_path: None,
            max_buffer_seconds: DEFAULT_MAX_BUFFER_SECONDS,
            whisper_threads: 4,
            tts_enabled: true,
        }
    }
}

impl AudioConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self
            .input_device
            .as_deref()
            .is_some_and(|name| name.trim().is_empty())
        {
            return Err("audio input_device must not be empty".to_string());
        }
        if self.max_buffer_seconds == 0 || self.max_buffer_seconds > 600 {
            return Err("audio max_buffer_seconds must be between 1 and 600".to_string());
        }
        if self.whisper_threads == 0 || self.whisper_threads > 64 {
            return Err("audio whisper_threads must be between 1 and 64".to_string());
        }
        if self
            .model_path
            .as_ref()
            .is_some_and(|path| path.as_os_str().is_empty())
        {
            return Err("audio model_path must not be empty".to_string());
        }
        Ok(())
    }

    pub fn capture_options(&self) -> AudioCaptureOptions {
        AudioCaptureOptions {
            device_name: self.input_device.clone(),
            max_buffer_seconds: self.max_buffer_seconds,
            vad: VadConfig::default(),
            ..AudioCaptureOptions::default()
        }
    }

    pub fn stt_config(&self) -> SttConfig {
        SttConfig {
            model: self.model,
            model_path: self.model_path.clone(),
            language: self.language,
            threads: self.whisper_threads,
        }
    }
}

/// Persistent desktop-control permissions. The executor enforces these
/// before any real input backend can generate events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PermissionConfig {
    pub pointer: bool,
    pub keyboard: bool,
    pub text_entry: bool,
}

impl Default for PermissionConfig {
    fn default() -> Self {
        Self {
            pointer: true,
            keyboard: true,
            text_entry: true,
        }
    }
}

impl PermissionConfig {
    pub fn to_set(&self) -> PermissionSet {
        PermissionSet::none()
            .pointer(self.pointer)
            .keyboard(self.keyboard)
            .text_entry(self.text_entry)
    }
}

/// Privacy controls governing whether captured screenshots may be sent to a
/// cloud provider. Audio transcription and local Ollama inference stay local.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrivacyConfig {
    /// Explicitly permit screen images to leave the computer for a cloud
    /// provider such as Gemini.
    pub allow_cloud_vision: bool,
}

impl Default for PrivacyConfig {
    fn default() -> Self {
        Self {
            allow_cloud_vision: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub schema_version: u32,
    pub window: WindowConfig,
    pub emergency_stop: EmergencyStopConfig,
    pub vision: VisionConfig,
    pub audio: AudioConfig,
    /// AI provider selection and inference settings. API keys themselves are
    /// read from the environment variable named here, never stored in config.
    pub provider: ProviderConfig,
    /// User granted desktop-control permissions.
    pub permissions: PermissionConfig,
    /// Screen/audio transmission privacy controls.
    pub privacy: PrivacyConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            window: WindowConfig::default(),
            emergency_stop: EmergencyStopConfig::default(),
            vision: VisionConfig::default(),
            audio: AudioConfig::default(),
            provider: ProviderConfig::default(),
            permissions: PermissionConfig::default(),
            privacy: PrivacyConfig::default(),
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
                if let Err(message) = config.audio.validate() {
                    return Err(ConfigError::Parse {
                        path: path.clone(),
                        message: format!("invalid audio configuration: {message}"),
                    });
                }
                if let Err(message) = config.provider.validate() {
                    return Err(ConfigError::Parse {
                        path: path.clone(),
                        message: format!("invalid provider configuration: {message}"),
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

    pub fn set_permissions(&mut self, permissions: PermissionConfig) {
        self.config.permissions = permissions;
    }

    pub fn set_privacy(&mut self, privacy: PrivacyConfig) {
        self.config.privacy = privacy;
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
    fn permission_and_privacy_controls_roundtrip() {
        let path = temp_path("permissions");
        let mut store = ConfigStore::load(path.clone()).unwrap();
        assert!(store.config().permissions.pointer);
        assert!(store.config().permissions.keyboard);
        assert!(store.config().permissions.text_entry);
        assert!(store.config().privacy.allow_cloud_vision);
        assert_eq!(store.config().permissions.to_set(), PermissionSet::all());

        store.set_permissions(PermissionConfig {
            pointer: true,
            keyboard: false,
            text_entry: false,
        });
        store.set_privacy(PrivacyConfig {
            allow_cloud_vision: false,
        });
        store.save().unwrap();

        let loaded = ConfigStore::load(path.clone()).unwrap();
        assert!(loaded.config().permissions.pointer);
        assert!(!loaded.config().permissions.keyboard);
        assert!(!loaded.config().permissions.text_entry);
        assert!(!loaded.config().privacy.allow_cloud_vision);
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
    #[test]
    fn audio_defaults_and_roundtrip_are_explicit() {
        let config = AudioConfig::default();
        assert_eq!(config.language, SpeechLanguage::English);
        assert_eq!(config.model, WhisperModelSize::Base);
        assert!(config.tts_enabled);
        assert_eq!(config.max_buffer_seconds, DEFAULT_MAX_BUFFER_SECONDS);
        let capture = config.capture_options();
        assert_eq!(capture.device_name, None);
        assert_eq!(capture.max_buffer_seconds, DEFAULT_MAX_BUFFER_SECONDS);
        let stt = config.stt_config();
        assert_eq!(stt.language, SpeechLanguage::English);
        assert_eq!(stt.threads, 4);

        let path = temp_path("audio-roundtrip");
        let mut store = ConfigStore::load(path.clone()).unwrap();
        store.config_mut().audio = AudioConfig {
            input_device: Some("USB Microphone".to_string()),
            language: SpeechLanguage::French,
            model: WhisperModelSize::BaseQ5_1,
            model_path: Some(PathBuf::from("/models/custom.bin")),
            max_buffer_seconds: 20,
            whisper_threads: 2,
            tts_enabled: false,
        };
        store.save().unwrap();
        let loaded = ConfigStore::load(path.clone()).unwrap();
        assert_eq!(loaded.config().audio, store.config().audio);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn provider_defaults_and_roundtrip_never_store_secrets() {
        let config = AppConfig::default();
        assert_eq!(
            config.provider.provider,
            crate::brain::provider::ProviderKind::Gemini
        );
        assert_eq!(
            config.provider.model.as_deref(),
            Some(crate::brain::provider::DEFAULT_GEMINI_MODEL)
        );
        assert_eq!(config.provider.api_key_env, None);

        let path = temp_path("provider-roundtrip");
        let mut store = ConfigStore::load(path.clone()).unwrap();
        store.config_mut().provider = ProviderConfig {
            provider: crate::brain::provider::ProviderKind::Gemini,
            model: Some("gemini-test-model".to_string()),
            endpoint: Some("https://example.invalid/v1beta".to_string()),
            api_key_env: Some("ENAM_TEST_GEMINI_KEY".to_string()),
            temperature: 0.4,
            max_output_tokens: 2048,
            timeout_seconds: 45,
        };
        store.save().unwrap();
        let raw = fs::read_to_string(&path).unwrap();
        assert!(raw.contains("gemini-test-model"));
        assert!(raw.contains("ENAM_TEST_GEMINI_KEY"));
        assert!(!raw.contains("api_key\""));
        let loaded = ConfigStore::load(path.clone()).unwrap();
        assert_eq!(loaded.config().provider, store.config().provider);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn invalid_provider_settings_are_rejected() {
        let path = temp_path("provider-invalid");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        for body in [
            r#"{"schema_version": 1, "provider": {"temperature": 5.0}}"#,
            r#"{"schema_version": 1, "provider": {"max_output_tokens": 0}}"#,
            r#"{"schema_version": 1, "provider": {"timeout_seconds": 0}}"#,
            r#"{"schema_version": 1, "provider": {"endpoint": "ftp://bad"}}"#,
            r#"{"schema_version": 1, "provider": {"model": "  "}}"#,
            r#"{"schema_version": 1, "provider": {"provider": "unknown"}}"#,
        ] {
            fs::write(&path, body).unwrap();
            let (_, error) = ConfigStore::load_or_default(path.clone());
            assert!(matches!(error, Some(ConfigError::Parse { .. })), "{body}");
        }
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn invalid_audio_settings_are_rejected() {
        let path = temp_path("audio-invalid");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        for body in [
            r#"{"schema_version": 1, "audio": {"max_buffer_seconds": 0}}"#,
            r#"{"schema_version": 1, "audio": {"whisper_threads": 0}}"#,
            r#"{"schema_version": 1, "audio": {"input_device": "  "}}"#,
            r#"{"schema_version": 1, "audio": {"language": "klingon"}}"#,
        ] {
            fs::write(&path, body).unwrap();
            let (_, error) = ConfigStore::load_or_default(path.clone());
            assert!(matches!(error, Some(ConfigError::Parse { .. })), "{body}");
        }
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
