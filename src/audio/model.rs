//! Explicit local Whisper model management.
//!
//! ENAM never downloads a model silently at startup. Models live under
//! `$XDG_DATA_HOME/enam/models` (or `~/.local/share/enam/models`) and are only
//! fetched when the user runs the explicit download command, with visible
//! progress and validation before the file is accepted.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::str::FromStr;
use std::time::Duration;

/// GGML file magic used by whisper.cpp (`0x67676d6c`, little-endian "lmgg").
const GGML_FILE_MAGIC: u32 = 0x6767_6d6c;
const MIN_MODEL_BYTES: u64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WhisperModelSize {
    Tiny,
    #[default]
    Base,
    Small,
    TinyQ5_1,
    BaseQ5_1,
    SmallQ5_1,
}

impl WhisperModelSize {
    pub const ALL: [Self; 6] = [
        Self::Tiny,
        Self::Base,
        Self::Small,
        Self::TinyQ5_1,
        Self::BaseQ5_1,
        Self::SmallQ5_1,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Base => "base",
            Self::Small => "small",
            Self::TinyQ5_1 => "tiny-q5_1",
            Self::BaseQ5_1 => "base-q5_1",
            Self::SmallQ5_1 => "small-q5_1",
        }
    }

    pub fn file_name(self) -> &'static str {
        match self {
            Self::Tiny => "ggml-tiny.bin",
            Self::Base => "ggml-base.bin",
            Self::Small => "ggml-small.bin",
            Self::TinyQ5_1 => "ggml-tiny-q5_1.bin",
            Self::BaseQ5_1 => "ggml-base-q5_1.bin",
            Self::SmallQ5_1 => "ggml-small-q5_1.bin",
        }
    }

    pub fn url(self) -> &'static str {
        match self {
            Self::Tiny => "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
            Self::Base => "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
            Self::Small => {
                "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin"
            }
            Self::TinyQ5_1 => {
                "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-q5_1.bin"
            }
            Self::BaseQ5_1 => {
                "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin"
            }
            Self::SmallQ5_1 => {
                "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin"
            }
        }
    }

    /// Approximate download size used only to render progress and warnings.
    pub fn approximate_bytes(self) -> u64 {
        match self {
            Self::Tiny => 75_000_000,
            Self::Base => 148_000_000,
            Self::Small => 488_000_000,
            Self::TinyQ5_1 => 32_000_000,
            Self::BaseQ5_1 => 57_000_000,
            Self::SmallQ5_1 => 181_000_000,
        }
    }

    pub fn is_quantized(self) -> bool {
        matches!(self, Self::TinyQ5_1 | Self::BaseQ5_1 | Self::SmallQ5_1)
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Tiny => "fast, lowest resource use",
            Self::Base => "balanced accuracy and speed (default)",
            Self::Small => "higher accuracy, more CPU/RAM",
            Self::TinyQ5_1 => "quantized Q5_1 tiny model for low-memory CPUs",
            Self::BaseQ5_1 => "quantized Q5_1 base model for CPU inference",
            Self::SmallQ5_1 => "quantized Q5_1 small model for higher accuracy",
        }
    }
}

impl fmt::Display for WhisperModelSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for WhisperModelSize {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "tiny" => Ok(Self::Tiny),
            "base" => Ok(Self::Base),
            "small" => Ok(Self::Small),
            "tiny-q5_1" | "tiny-q5" => Ok(Self::TinyQ5_1),
            "base-q5_1" | "base-q5" => Ok(Self::BaseQ5_1),
            "small-q5_1" | "small-q5" => Ok(Self::SmallQ5_1),
            other => Err(format!(
                "unknown Whisper model '{other}' (expected tiny, base, small, tiny-q5_1, base-q5_1, or small-q5_1)"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    NoDataDirectory,
    Io { path: PathBuf, message: String },
    Missing { path: PathBuf },
    TooSmall { path: PathBuf, bytes: u64 },
    BadMagic { path: PathBuf },
    DownloaderMissing,
    DownloadFailed { status: Option<i32>, detail: String },
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDataDirectory => f.write_str("cannot determine the local data directory"),
            Self::Io { path, message } => {
                write!(f, "model file error at {}: {message}", path.display())
            }
            Self::Missing { path } => write!(
                f,
                "Whisper model not found at {}. Download one explicitly with `enam --download-model base`",
                path.display()
            ),
            Self::TooSmall { path, bytes } => write!(
                f,
                "model file {} is too small ({bytes} bytes); the download is incomplete",
                path.display()
            ),
            Self::BadMagic { path } => write!(
                f,
                "model file {} is not a whisper.cpp GGML model",
                path.display()
            ),
            Self::DownloaderMissing => {
                f.write_str("cannot download model: the `curl` executable is not available")
            }
            Self::DownloadFailed { status, detail } => {
                write!(
                    f,
                    "model download failed (curl exit status {status:?}): {detail}"
                )
            }
        }
    }
}

impl std::error::Error for ModelError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStatus {
    pub size: WhisperModelSize,
    pub path: PathBuf,
    pub available: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub estimated_total_bytes: u64,
}

impl DownloadProgress {
    pub fn fraction(self) -> f32 {
        if self.estimated_total_bytes == 0 {
            return 0.0;
        }
        (self.downloaded_bytes as f32 / self.estimated_total_bytes as f32).clamp(0.0, 1.0)
    }
}

pub fn default_model_dir() -> Result<PathBuf, ModelError> {
    if let Some(dir) = std::env::var_os("XDG_DATA_HOME") {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir).join("enam").join("models"));
        }
    }
    let home = std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .ok_or(ModelError::NoDataDirectory)?;
    Ok(PathBuf::from(home)
        .join(".local")
        .join("share")
        .join("enam")
        .join("models"))
}

/// Resolve the configured model override or the default model path.
pub fn resolve_model_path(
    size: WhisperModelSize,
    configured: Option<&Path>,
) -> Result<PathBuf, ModelError> {
    match configured {
        Some(path) => Ok(path.to_path_buf()),
        None => Ok(default_model_dir()?.join(size.file_name())),
    }
}

pub fn validate_model_file(path: &Path) -> Result<u64, ModelError> {
    let metadata = fs::metadata(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            ModelError::Missing {
                path: path.to_path_buf(),
            }
        } else {
            ModelError::Io {
                path: path.to_path_buf(),
                message: err.to_string(),
            }
        }
    })?;
    if !metadata.is_file() {
        return Err(ModelError::Io {
            path: path.to_path_buf(),
            message: "path is not a regular file".to_string(),
        });
    }
    let bytes = metadata.len();
    if bytes < MIN_MODEL_BYTES {
        return Err(ModelError::TooSmall {
            path: path.to_path_buf(),
            bytes,
        });
    }
    let mut file = File::open(path).map_err(|err| ModelError::Io {
        path: path.to_path_buf(),
        message: err.to_string(),
    })?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).map_err(|err| ModelError::Io {
        path: path.to_path_buf(),
        message: err.to_string(),
    })?;
    if u32::from_le_bytes(magic) != GGML_FILE_MAGIC {
        return Err(ModelError::BadMagic {
            path: path.to_path_buf(),
        });
    }
    Ok(bytes)
}

pub fn model_status(
    size: WhisperModelSize,
    configured: Option<&Path>,
) -> Result<ModelStatus, ModelError> {
    let path = resolve_model_path(size, configured)?;
    match validate_model_file(&path) {
        Ok(bytes) => Ok(ModelStatus {
            size,
            path,
            available: true,
            detail: format!("available ({:.1} MB)", bytes as f64 / 1_000_000.0),
        }),
        Err(err) => Ok(ModelStatus {
            size,
            path,
            available: false,
            detail: err.to_string(),
        }),
    }
}

/// Explicitly download and validate a Whisper model. Progress is reported via
/// the callback while `curl` transfers the file. The final file is moved into
/// place atomically only after GGML validation succeeds.
pub fn download_model(
    size: WhisperModelSize,
    directory: &Path,
    mut progress: impl FnMut(DownloadProgress),
) -> Result<PathBuf, ModelError> {
    fs::create_dir_all(directory).map_err(|err| ModelError::Io {
        path: directory.to_path_buf(),
        message: err.to_string(),
    })?;
    let destination = directory.join(size.file_name());
    if validate_model_file(&destination).is_ok() {
        return Ok(destination);
    }
    let part = directory.join(format!("{}.part", size.file_name()));
    let _ = fs::remove_file(&part);

    let mut child = Command::new("curl")
        .args([
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--output",
            part.to_str().ok_or_else(|| ModelError::Io {
                path: part.clone(),
                message: "non-UTF-8 download path".to_string(),
            })?,
            size.url(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                ModelError::DownloaderMissing
            } else {
                ModelError::DownloadFailed {
                    status: None,
                    detail: err.to_string(),
                }
            }
        })?;

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let downloaded = fs::metadata(&part).map(|meta| meta.len()).unwrap_or(0);
                progress(DownloadProgress {
                    downloaded_bytes: downloaded,
                    estimated_total_bytes: size.approximate_bytes(),
                });
                std::thread::sleep(Duration::from_millis(150));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(&part);
                return Err(ModelError::DownloadFailed {
                    status: None,
                    detail: err.to_string(),
                });
            }
        }
    };
    let output = child
        .wait_with_output()
        .map_err(|err| ModelError::DownloadFailed {
            status: None,
            detail: err.to_string(),
        })?;
    if !status.success() {
        let _ = fs::remove_file(&part);
        return Err(ModelError::DownloadFailed {
            status: status.code(),
            detail: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }
    let downloaded = fs::metadata(&part).map(|meta| meta.len()).unwrap_or(0);
    progress(DownloadProgress {
        downloaded_bytes: downloaded,
        estimated_total_bytes: size.approximate_bytes(),
    });
    if let Err(err) = validate_model_file(&part) {
        let _ = fs::remove_file(&part);
        return Err(err);
    }
    fs::rename(&part, &destination).map_err(|err| ModelError::Io {
        path: destination.clone(),
        message: err.to_string(),
    })?;
    Ok(destination)
}

/// Write a minimal valid header to a file for tests that only exercise model
/// validation and path handling.
#[cfg(test)]
pub(crate) fn write_test_model(path: &Path) -> Result<(), std::io::Error> {
    use std::io::Write;
    let mut file = File::create(path)?;
    file.write_all(&GGML_FILE_MAGIC.to_le_bytes())?;
    file.write_all(&vec![0u8; (MIN_MODEL_BYTES as usize) - 4])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("enam-model-{label}-{}-{nonce}", std::process::id()))
    }

    #[test]
    fn model_names_parse_and_describe_all_supported_sizes() {
        for size in WhisperModelSize::ALL {
            assert_eq!(size.label().parse::<WhisperModelSize>().unwrap(), size);
            assert!(size.url().ends_with(size.file_name()));
            assert!(size.approximate_bytes() > 1_000_000);
            assert!(!size.description().is_empty());
        }
        assert!("giant".parse::<WhisperModelSize>().is_err());
    }

    #[test]
    fn missing_corrupt_and_valid_models_are_distinguished() {
        let dir = temp_dir("validation");
        fs::create_dir_all(&dir).unwrap();
        let missing = dir.join("missing.bin");
        assert!(matches!(
            validate_model_file(&missing),
            Err(ModelError::Missing { .. })
        ));

        let corrupt = dir.join("corrupt.bin");
        File::create(&corrupt)
            .unwrap()
            .write_all(&[0u8; 2_000_000])
            .unwrap();
        assert!(matches!(
            validate_model_file(&corrupt),
            Err(ModelError::BadMagic { .. })
        ));

        let valid = dir.join("valid.bin");
        write_test_model(&valid).unwrap();
        assert!(validate_model_file(&valid).unwrap() >= MIN_MODEL_BYTES);

        let status = model_status(WhisperModelSize::Tiny, Some(&valid)).unwrap();
        assert!(status.available);
        let missing_status = model_status(WhisperModelSize::Tiny, Some(&missing)).unwrap();
        assert!(!missing_status.available);
        assert!(missing_status.detail.contains("not found"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn configured_path_overrides_default_path() {
        let custom = Path::new("/tmp/custom-ggml.bin");
        assert_eq!(
            resolve_model_path(WhisperModelSize::Small, Some(custom)).unwrap(),
            custom
        );
        let default = resolve_model_path(WhisperModelSize::Small, None).unwrap();
        assert!(default.ends_with(WhisperModelSize::Small.file_name()));
    }

    #[test]
    fn progress_fraction_is_clamped() {
        assert_eq!(
            DownloadProgress {
                downloaded_bytes: 50,
                estimated_total_bytes: 100
            }
            .fraction(),
            0.5
        );
        assert_eq!(
            DownloadProgress {
                downloaded_bytes: 150,
                estimated_total_bytes: 100
            }
            .fraction(),
            1.0
        );
    }

    #[test]
    fn existing_valid_model_is_not_downloaded_again() {
        let dir = temp_dir("existing");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(WhisperModelSize::Tiny.file_name());
        write_test_model(&path).unwrap();
        let mut progress_called = false;
        let result = download_model(WhisperModelSize::Tiny, &dir, |_| {
            progress_called = true;
        })
        .unwrap();
        assert_eq!(result, path);
        assert!(!progress_called);
        let _ = fs::remove_dir_all(&dir);
    }
}
