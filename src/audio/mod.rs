//! Audio capture, processing, local speech recognition, and playback.

pub mod capture;
pub mod language;
pub mod level;
pub mod model;
pub mod resample;
pub mod stt;
pub mod tts;
pub mod vad;

pub use capture::{
    list_input_devices, AudioCapture, AudioCaptureOptions, CaptureInfo, InputDevice,
};
pub use language::SpeechLanguage;
pub use level::AudioLevel;
pub use model::{
    default_model_dir, download_model, model_status, validate_model_file, DownloadProgress,
    ModelError, ModelStatus, WhisperModelSize,
};
pub use resample::{resample_mono, SincResampler, SPEECH_SAMPLE_RATE};
pub use stt::{SttConfig, SttError, Transcript, WhisperRecognizer};
pub use tts::{local_tts_available, SpeechPlayer, TtsError};
pub use vad::{VadConfig, VadEvent, VadState, VoiceActivityDetector};
