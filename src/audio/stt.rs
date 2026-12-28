//! Local CPU speech recognition using whisper.cpp through `whisper-rs`.
//!
//! Models are never loaded at application startup. The first transcription
//! validates the configured GGML model file, loads it into a whisper.cpp
//! context on CPU, and caches the context for later transcriptions.

use std::fmt;
use std::path::PathBuf;

use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use super::language::SpeechLanguage;
use super::model::{self, ModelError, WhisperModelSize};
use super::resample::SPEECH_SAMPLE_RATE;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SttConfig {
    pub model: WhisperModelSize,
    pub model_path: Option<PathBuf>,
    pub language: SpeechLanguage,
    pub threads: u16,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            model: WhisperModelSize::Base,
            model_path: None,
            language: SpeechLanguage::English,
            threads: 4,
        }
    }
}

impl SttConfig {
    pub fn validate(&self) -> Result<(), SttError> {
        if self.threads == 0 || self.threads > 64 {
            return Err(SttError::InvalidConfig(format!(
                "Whisper thread count {} is outside 1..=64",
                self.threads
            )));
        }
        if self
            .model_path
            .as_ref()
            .is_some_and(|path| path.as_os_str().is_empty())
        {
            return Err(SttError::InvalidConfig(
                "configured Whisper model path is empty".to_string(),
            ));
        }
        Ok(())
    }

    pub fn resolved_model_path(&self) -> Result<PathBuf, ModelError> {
        model::resolve_model_path(self.model, self.model_path.as_deref())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcript {
    pub text: String,
    pub language: SpeechLanguage,
}

#[derive(Debug)]
pub enum SttError {
    InvalidConfig(String),
    Model(ModelError),
    UnsupportedSampleRate(u32),
    EmptyAudio,
    EmptyTranscript,
    ModelLoad(String),
    Inference(String),
}

impl fmt::Display for SttError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => f.write_str(message),
            Self::Model(err) => write!(f, "{err}"),
            Self::UnsupportedSampleRate(rate) => write!(
                f,
                "speech recognition expects {SPEECH_SAMPLE_RATE} Hz mono audio, received {rate} Hz"
            ),
            Self::EmptyAudio => f.write_str("no audio was captured for speech recognition"),
            Self::EmptyTranscript => f.write_str("no speech was recognized"),
            Self::ModelLoad(message) => write!(f, "cannot load Whisper model: {message}"),
            Self::Inference(message) => write!(f, "Whisper transcription failed: {message}"),
        }
    }
}

impl std::error::Error for SttError {}

pub struct WhisperRecognizer {
    config: SttConfig,
    context: Option<WhisperContext>,
    loaded_path: Option<PathBuf>,
}

impl WhisperRecognizer {
    pub fn new(config: SttConfig) -> Self {
        Self {
            config,
            context: None,
            loaded_path: None,
        }
    }

    pub fn config(&self) -> &SttConfig {
        &self.config
    }

    pub fn is_loaded(&self) -> bool {
        self.context.is_some()
    }

    pub fn loaded_path(&self) -> Option<&std::path::Path> {
        self.loaded_path.as_deref()
    }

    /// Release a loaded model context while keeping configuration.
    pub fn unload(&mut self) {
        self.context = None;
        self.loaded_path = None;
    }

    fn ensure_context(&mut self) -> Result<&WhisperContext, SttError> {
        self.config.validate()?;
        if self.context.is_none() {
            let path = self.config.resolved_model_path().map_err(SttError::Model)?;
            model::validate_model_file(&path).map_err(SttError::Model)?;
            let path_text = path
                .to_str()
                .ok_or_else(|| SttError::ModelLoad("model path is not valid UTF-8".to_string()))?;
            let mut params = WhisperContextParameters::new();
            params.use_gpu(false);
            params.flash_attn(false);
            let context = WhisperContext::new_with_params(path_text, params)
                .map_err(|err| SttError::ModelLoad(err.to_string()))?;
            self.loaded_path = Some(path);
            self.context = Some(context);
        }
        self.context
            .as_ref()
            .ok_or_else(|| SttError::ModelLoad("model context was not initialized".to_string()))
    }

    /// Transcribe mono speech-rate audio locally. The sample rate is checked
    /// explicitly so malformed metadata can never silently alter recognition.
    pub fn transcribe(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<Transcript, SttError> {
        if sample_rate != SPEECH_SAMPLE_RATE {
            return Err(SttError::UnsupportedSampleRate(sample_rate));
        }
        if samples.is_empty() {
            return Err(SttError::EmptyAudio);
        }
        self.config.validate()?;
        let context = self.ensure_context()?;
        let mut state = context
            .create_state()
            .map_err(|err| SttError::Inference(err.to_string()))?;
        let language = self.config.language;
        let mut clean: Vec<f32> = samples
            .iter()
            .map(|sample| {
                if sample.is_finite() {
                    sample.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        // whisper.cpp rejects inputs shorter than one second. Very short
        // push-to-talk utterances are genuine speech, so pad the tail with
        // real silence instead of failing recognition.
        let minimum = (SPEECH_SAMPLE_RATE as usize * 11) / 10;
        if clean.len() < minimum {
            clean.resize(minimum, 0.0);
        }

        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_n_threads(i32::from(self.config.threads));
        params.set_language(Some(language.code()));
        params.set_translate(false);
        params.set_no_context(true);
        // Short push-to-talk utterances are decoded as one segment. Long
        // captures keep multi-segment decoding so audio past 30 s is not lost.
        params.set_single_segment(clean.len() <= SPEECH_SAMPLE_RATE as usize * 30);
        params.set_no_timestamps(true);
        params.set_suppress_blank(true);
        params.set_suppress_non_speech_tokens(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        state
            .full(params, &clean)
            .map_err(|err| SttError::Inference(err.to_string()))?;
        let segment_count = state
            .full_n_segments()
            .map_err(|err| SttError::Inference(err.to_string()))?;
        let mut text = String::new();
        for index in 0..segment_count {
            let segment = state
                .full_get_segment_text_lossy(index)
                .map_err(|err| SttError::Inference(err.to_string()))?;
            let segment = segment.trim();
            if segment.is_empty() {
                continue;
            }
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(segment);
        }
        let text = text.trim().to_string();
        if text.is_empty() {
            return Err(SttError::EmptyTranscript);
        }
        Ok(Transcript { text, language })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("enam-stt-{label}-{}-{nonce}", std::process::id()))
    }

    #[test]
    fn validates_configuration() {
        assert!(SttConfig::default().validate().is_ok());
        let bad_threads = SttConfig {
            threads: 0,
            ..SttConfig::default()
        };
        assert!(matches!(
            bad_threads.validate(),
            Err(SttError::InvalidConfig(_))
        ));
        let empty_path = SttConfig {
            model_path: Some(PathBuf::new()),
            ..SttConfig::default()
        };
        assert!(empty_path.validate().is_err());
    }

    #[test]
    fn rejects_bad_sample_rate_and_empty_audio_before_loading_model() {
        let mut recognizer = WhisperRecognizer::new(SttConfig::default());
        assert!(!recognizer.is_loaded());
        assert!(matches!(
            recognizer.transcribe(&[0.0; 16], 44_100),
            Err(SttError::UnsupportedSampleRate(44_100))
        ));
        assert!(matches!(
            recognizer.transcribe(&[], SPEECH_SAMPLE_RATE),
            Err(SttError::EmptyAudio)
        ));
        assert!(!recognizer.is_loaded());
    }

    #[test]
    fn missing_model_reports_actionable_error_and_stays_unloaded() {
        let dir = temp_dir("missing");
        std::fs::create_dir_all(&dir).unwrap();
        let mut recognizer = WhisperRecognizer::new(SttConfig {
            model_path: Some(dir.join("absent.bin")),
            ..SttConfig::default()
        });
        let err = recognizer
            .transcribe(&vec![0.0; 16_000], SPEECH_SAMPLE_RATE)
            .unwrap_err();
        assert!(matches!(err, SttError::Model(ModelError::Missing { .. })));
        assert!(err.to_string().contains("not found"));
        assert!(err.to_string().contains("--download-model"));
        assert!(!recognizer.is_loaded());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupted_model_is_rejected_before_loading() {
        let dir = temp_dir("corrupt");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("broken.bin");
        std::fs::write(&path, vec![0u8; 2_000_000]).unwrap();
        let mut recognizer = WhisperRecognizer::new(SttConfig {
            model_path: Some(path),
            ..SttConfig::default()
        });
        let err = recognizer
            .transcribe(&vec![0.0; 16_000], SPEECH_SAMPLE_RATE)
            .unwrap_err();
        assert!(matches!(err, SttError::Model(ModelError::BadMagic { .. })));
        assert!(!recognizer.is_loaded());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires ENAM_TEST_WHISPER_MODEL pointing to a real Whisper GGML model"]
    fn real_model_loads_and_runs_cpu_inference() {
        let path = PathBuf::from(
            std::env::var_os("ENAM_TEST_WHISPER_MODEL")
                .expect("set ENAM_TEST_WHISPER_MODEL to a real GGML model"),
        );
        let mut recognizer = WhisperRecognizer::new(SttConfig {
            model: WhisperModelSize::TinyQ5_1,
            model_path: Some(path),
            language: SpeechLanguage::French,
            threads: 2,
        });
        // Silence shorter than one second is genuine audio input; whisper.cpp
        // must receive it after tail padding and return cleanly.
        let samples = vec![0.0_f32; SPEECH_SAMPLE_RATE as usize * 4 / 5];
        match recognizer.transcribe(&samples, SPEECH_SAMPLE_RATE) {
            Ok(transcript) => assert!(!transcript.text.is_empty()),
            Err(SttError::EmptyTranscript) => {}
            Err(other) => panic!("unexpected real-model transcription error: {other}"),
        }
        assert!(recognizer.is_loaded());
    }

    #[test]
    fn custom_model_path_is_resolved() {
        let custom = Path::new("/tmp/custom.bin");
        let config = SttConfig {
            model: WhisperModelSize::Small,
            model_path: Some(custom.to_path_buf()),
            ..SttConfig::default()
        };
        assert_eq!(config.resolved_model_path().unwrap(), custom);
    }
}
