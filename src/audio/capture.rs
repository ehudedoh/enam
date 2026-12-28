//! Real microphone capture through CPAL.
//!
//! The capture stream uses the device's own native sample rate, channel count,
//! and sample format. Every callback downmixes to mono, computes a real RMS
//! level for the Floating Pill waveform, converts to the speech pipeline rate
//! with a real windowed-sinc resampler, feeds a genuine adaptive VAD, and keeps
//! only a bounded amount of 16 kHz mono audio in memory for local recognition.

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::audio::level::AudioLevel;
use crate::audio::resample::{SincResampler, SPEECH_SAMPLE_RATE};
use crate::audio::vad::{VadConfig, VadEvent, VoiceActivityDetector};

/// Default maximum audio retained for transcription (60 seconds of 16 kHz
/// mono f32 is about 3.8 MB).
pub const DEFAULT_MAX_BUFFER_SECONDS: u32 = 60;

/// Format negotiated with the input device. This is the device's actual
/// stream format, never an assumed 16 kHz mono format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureInfo {
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_format: SampleFormat,
    pub target_sample_rate: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputDevice {
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioCaptureOptions {
    /// Match an input device by its CPAL name. `None` uses the system default.
    pub device_name: Option<String>,
    pub target_rate: u32,
    pub max_buffer_seconds: u32,
    pub vad: VadConfig,
}

impl Default for AudioCaptureOptions {
    fn default() -> Self {
        Self {
            device_name: None,
            target_rate: SPEECH_SAMPLE_RATE,
            max_buffer_seconds: DEFAULT_MAX_BUFFER_SECONDS,
            vad: VadConfig::default(),
        }
    }
}

impl AudioCaptureOptions {
    pub fn validate(&self) -> Result<()> {
        if self.target_rate < 8_000 || self.target_rate > 96_000 {
            return Err(anyhow!(
                "invalid speech sample rate {} Hz (expected 8000..=96000)",
                self.target_rate
            ));
        }
        if self.max_buffer_seconds == 0 || self.max_buffer_seconds > 600 {
            return Err(anyhow!(
                "invalid audio buffer duration {} s (expected 1..=600)",
                self.max_buffer_seconds
            ));
        }
        self.vad.validate().map_err(|err| anyhow!("{err}"))
    }
}

/// Enumerate real CPAL input devices. Names are deduplicated because some
/// hosts expose the same physical microphone through multiple PCM plugins.
pub fn list_input_devices() -> Result<Vec<InputDevice>> {
    let host = cpal::default_host();
    let default_name = host.default_input_device().and_then(|d| d.name().ok());
    let mut devices = Vec::new();
    for device in host
        .input_devices()
        .context("Cannot enumerate microphone input devices")?
    {
        let Ok(name) = device.name() else {
            continue;
        };
        if devices
            .iter()
            .any(|existing: &InputDevice| existing.name == name)
        {
            continue;
        }
        let is_default = default_name.as_deref() == Some(name.as_str());
        devices.push(InputDevice { name, is_default });
    }
    Ok(devices)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceSelectionError(pub String);

impl std::fmt::Display for DeviceSelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DeviceSelectionError {}

struct PipelineState {
    resampler: SincResampler,
    samples: VecDeque<f32>,
    max_samples: usize,
    dropped_samples: u64,
    vad: VoiceActivityDetector,
    speech_detected: bool,
    utterance_ended: bool,
    stopped: bool,
}

struct SharedState {
    frames: AtomicU64,
    error: Mutex<Option<String>>,
    level: AudioLevel,
    pipeline: Mutex<PipelineState>,
}

impl SharedState {
    fn new(level: AudioLevel, input_rate: u32, options: &AudioCaptureOptions) -> Result<Self> {
        let resampler =
            SincResampler::new(input_rate, options.target_rate).map_err(|err| anyhow!("{err}"))?;
        let vad = VoiceActivityDetector::new(options.vad.clone())
            .map_err(|err| anyhow!("invalid VAD configuration: {err}"))?;
        let max_samples = options.target_rate as usize * options.max_buffer_seconds as usize;
        Ok(Self {
            frames: AtomicU64::new(0),
            error: Mutex::new(None),
            level,
            pipeline: Mutex::new(PipelineState {
                resampler,
                samples: VecDeque::with_capacity(max_samples.min(64 * 1024)),
                max_samples,
                dropped_samples: 0,
                vad,
                speech_detected: false,
                utterance_ended: false,
                stopped: false,
            }),
        })
    }

    fn record_error(&self, message: String) {
        self.level.clear();
        if let Ok(mut slot) = self.error.lock() {
            if slot.is_none() {
                *slot = Some(message);
            }
        }
    }

    fn process_mono(&self, mono: &[f32]) {
        if mono.is_empty() {
            return;
        }
        let Ok(mut state) = self.pipeline.lock() else {
            return;
        };
        if state.stopped {
            return;
        }
        let mut converted = Vec::with_capacity(
            (mono.len() as f64 * state.resampler.output_rate() as f64
                / state.resampler.input_rate() as f64)
                .ceil() as usize
                + 2,
        );
        if state.resampler.process(mono, &mut converted).is_err() {
            return;
        }
        push_bounded(&mut state, &converted);
        let events = state.vad.push(&converted);
        for event in events {
            match event {
                VadEvent::SpeechStarted | VadEvent::SpeechResumed => {
                    state.speech_detected = true;
                }
                VadEvent::EndOfUtterance => {
                    state.utterance_ended = true;
                }
                VadEvent::Silence | VadEvent::Pause => {}
            }
        }
    }
}

fn push_bounded(state: &mut PipelineState, samples: &[f32]) {
    for &sample in samples {
        if state.samples.len() >= state.max_samples {
            state.samples.pop_front();
            state.dropped_samples = state.dropped_samples.saturating_add(1);
        }
        state.samples.push_back(sample);
    }
}

/// Owns one active microphone stream. Dropping it stops the capture.
pub struct AudioCapture {
    stream: Option<Stream>,
    info: CaptureInfo,
    shared: Arc<SharedState>,
}

impl AudioCapture {
    /// Open the default input device and start capturing real audio.
    pub fn start(level: AudioLevel) -> Result<Self> {
        Self::start_with_options(level, AudioCaptureOptions::default())
    }

    /// Open a configured input device and start capturing real audio.
    pub fn start_with_options(level: AudioLevel, options: AudioCaptureOptions) -> Result<Self> {
        options.validate()?;
        let host = cpal::default_host();
        let device = match options.device_name.as_deref() {
            Some(wanted) => {
                let devices = list_input_devices()?;
                let available = devices
                    .iter()
                    .map(|device| device.name.clone())
                    .collect::<Vec<_>>();
                if !available.iter().any(|name| name == wanted) {
                    return Err(anyhow!(
                        "configured microphone '{}' was not found (available: {})",
                        wanted,
                        if available.is_empty() {
                            "none".to_string()
                        } else {
                            available.join(", ")
                        }
                    ));
                }
                let mut matching = host
                    .input_devices()
                    .context("Cannot enumerate microphone input devices")?
                    .filter(|device| device.name().ok().as_deref() == Some(wanted));
                matching
                    .next()
                    .ok_or_else(|| anyhow!("configured microphone '{}' is unavailable", wanted))?
            }
            None => host
                .default_input_device()
                .ok_or_else(|| anyhow!("No microphone input device is available"))?,
        };
        let device_name = device
            .name()
            .unwrap_or_else(|_| "Unknown input".to_string());

        let supported = choose_input_config(&device)?;
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let info = CaptureInfo {
            device_name,
            sample_rate: config.sample_rate.0,
            channels: config.channels,
            sample_format,
            target_sample_rate: options.target_rate,
        };

        let shared = Arc::new(SharedState::new(level, config.sample_rate.0, &options)?);

        let stream = build_stream(&device, &config, sample_format, Arc::clone(&shared))
            .with_context(|| format!("Cannot open microphone '{}'", info.device_name))?;
        stream
            .play()
            .context("Cannot start microphone capture stream")?;

        Ok(Self {
            stream: Some(stream),
            info,
            shared,
        })
    }

    pub fn info(&self) -> &CaptureInfo {
        &self.info
    }

    /// Number of input frames captured since the stream started.
    pub fn frames(&self) -> u64 {
        self.shared.frames.load(Ordering::Relaxed)
    }

    /// Duration of captured audio based on actual input frames and device rate.
    pub fn captured_seconds(&self) -> f64 {
        self.frames() as f64 / f64::from(self.info.sample_rate.max(1))
    }

    /// Number of resampled mono samples currently buffered for recognition.
    pub fn buffered_samples(&self) -> usize {
        self.shared
            .pipeline
            .lock()
            .map(|state| state.samples.len())
            .unwrap_or(0)
    }

    /// Samples discarded because the bounded buffer was full.
    pub fn dropped_samples(&self) -> u64 {
        self.shared
            .pipeline
            .lock()
            .map(|state| state.dropped_samples)
            .unwrap_or(0)
    }

    pub fn speech_detected(&self) -> bool {
        self.shared
            .pipeline
            .lock()
            .map(|state| state.speech_detected)
            .unwrap_or(false)
    }

    /// Returns true once when the VAD has detected the end of an utterance.
    pub fn take_utterance_end(&self) -> bool {
        self.shared
            .pipeline
            .lock()
            .map(|mut state| std::mem::take(&mut state.utterance_ended))
            .unwrap_or(false)
    }

    /// Returns and clears a stream error reported asynchronously by CPAL.
    pub fn take_error(&self) -> Option<String> {
        self.shared
            .error
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Take the buffered speech-rate mono audio and the count of samples that
    /// were dropped due to the bounded buffer limit.
    pub fn drain_samples(&self) -> (Vec<f32>, u64) {
        let Ok(mut state) = self.shared.pipeline.lock() else {
            return (Vec::new(), 0);
        };
        let samples = state.samples.drain(..).collect();
        let dropped = std::mem::take(&mut state.dropped_samples);
        (samples, dropped)
    }

    pub fn stop(&mut self) {
        self.stream.take();
        self.shared.level.clear();
        if let Ok(mut state) = self.shared.pipeline.lock() {
            if !state.stopped {
                let mut tail = Vec::new();
                if state.resampler.flush(&mut tail).is_ok() {
                    push_bounded(&mut state, &tail);
                }
                state.stopped = true;
            }
        }
    }
}

impl Drop for AudioCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn choose_input_config(device: &cpal::Device) -> Result<cpal::SupportedStreamConfig> {
    if let Ok(default) = device.default_input_config() {
        return Ok(default);
    }
    // Some ALSA/PipeWire setups fail to report a default configuration but do
    // enumerate supported ranges. Pick the first usable native range.
    let mut ranges = device
        .supported_input_configs()
        .context("Cannot enumerate microphone input configurations")?;
    let range = ranges
        .next()
        .ok_or_else(|| anyhow!("Microphone device exposes no input configuration"))?;
    Ok(range.with_max_sample_rate())
}

fn build_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    format: SampleFormat,
    shared: Arc<SharedState>,
) -> Result<Stream> {
    let error_shared = Arc::clone(&shared);
    let err_fn = move |err: cpal::StreamError| {
        error_shared.record_error(format!("Microphone stream error: {err}"));
    };

    match format {
        SampleFormat::F32 => build_typed::<f32>(device, config, shared, err_fn),
        SampleFormat::F64 => build_typed::<f64>(device, config, shared, err_fn),
        SampleFormat::I16 => build_typed::<i16>(device, config, shared, err_fn),
        SampleFormat::U16 => build_typed::<u16>(device, config, shared, err_fn),
        SampleFormat::I32 => build_typed::<i32>(device, config, shared, err_fn),
        SampleFormat::U32 => build_typed::<u32>(device, config, shared, err_fn),
        SampleFormat::I64 => build_typed::<i64>(device, config, shared, err_fn),
        SampleFormat::U64 => build_typed::<u64>(device, config, shared, err_fn),
        SampleFormat::I8 => build_typed::<i8>(device, config, shared, err_fn),
        SampleFormat::U8 => build_typed::<u8>(device, config, shared, err_fn),
        other => Err(anyhow!("Unsupported microphone sample format: {other:?}")),
    }
}

fn build_typed<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    shared: Arc<SharedState>,
    err_fn: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<Stream>
where
    T: SizedSample + Sample,
    f32: FromSample<T>,
{
    let channels = usize::from(config.channels.max(1));
    let callback_shared = Arc::clone(&shared);
    let stream = device
        .build_input_stream(
            config,
            move |input: &[T], _| {
                ingest_interleaved(input, channels, &callback_shared);
            },
            err_fn,
            None,
        )
        .context("Cannot build microphone input stream")?;
    Ok(stream)
}

fn ingest_interleaved<T>(input: &[T], channels: usize, shared: &SharedState)
where
    T: Sample,
    f32: FromSample<T>,
{
    if channels == 0 {
        return;
    }
    let mut mono_samples = Vec::with_capacity(input.len() / channels);
    let mut sum_squares = 0.0f64;
    for frame in input.chunks_exact(channels) {
        let mut mono = 0.0f64;
        for sample in frame {
            mono += f64::from(f32::from_sample(*sample));
        }
        mono /= channels as f64;
        let sample = mono as f32;
        mono_samples.push(sample);
        sum_squares += mono * mono;
    }
    if mono_samples.is_empty() {
        return;
    }
    shared
        .frames
        .fetch_add(mono_samples.len() as u64, Ordering::Relaxed);
    let rms = (sum_squares / mono_samples.len() as f64).sqrt() as f32;
    shared.level.set(rms);
    shared.process_mono(&mono_samples);
}

/// Pure RMS computation used by tests and as a reference for the callback.
#[cfg(test)]
fn rms_of(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|s| f64::from(*s) * f64::from(*s)).sum();
    (sum / samples.len() as f64).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shared(
        input_rate: u32,
        target_rate: u32,
        max_buffer_seconds: u32,
        vad: VadConfig,
    ) -> SharedState {
        let options = AudioCaptureOptions {
            device_name: None,
            target_rate,
            max_buffer_seconds,
            vad,
        };
        SharedState::new(AudioLevel::new(), input_rate, &options).unwrap()
    }

    fn sine_input(rate: u32, freq: f64, ms: u32, amplitude: f32) -> Vec<f32> {
        let count = rate as usize * ms as usize / 1000;
        (0..count)
            .map(|index| {
                let t = index as f64 / f64::from(rate);
                amplitude * (2.0 * std::f64::consts::PI * freq * t).sin() as f32
            })
            .collect()
    }

    #[test]
    fn downmix_averages_channels_and_reports_level() {
        let shared = shared(16_000, 16_000, 60, VadConfig::default());
        // Stereo frames: (1.0, -1.0) and (0.5, 0.5). Mono values: 0.0, 0.5.
        let input = [1.0f32, -1.0, 0.5, 0.5];
        ingest_interleaved(&input, 2, &shared);
        assert_eq!(shared.frames.load(Ordering::Relaxed), 2);
        let expected = rms_of(&[0.0, 0.5]);
        assert!((shared.level.get() - expected).abs() < 1e-6);
        let (samples, dropped) = {
            let mut state = shared.pipeline.lock().unwrap();
            (
                state.samples.drain(..).collect::<Vec<_>>(),
                state.dropped_samples,
            )
        };
        assert_eq!(dropped, 0);
        assert_eq!(samples, vec![0.0, 0.5]);

        // Partial trailing frame is ignored.
        ingest_interleaved(&[0.2f32], 2, &shared);
        assert_eq!(shared.frames.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn integer_samples_are_normalized() {
        let shared = shared(16_000, 16_000, 60, VadConfig::default());
        ingest_interleaved(&[i16::MAX, i16::MIN], 2, &shared);
        assert!(shared.level.get() < 0.001);
        ingest_interleaved(&[i16::MAX, i16::MAX], 2, &shared);
        assert!(shared.level.get() > 0.99);
    }

    #[test]
    fn callback_resamples_native_audio_to_speech_rate() {
        let shared = shared(48_000, 16_000, 60, VadConfig::default());
        let input = sine_input(48_000, 1000.0, 250, 0.5);
        for chunk in input.chunks(480) {
            ingest_interleaved(chunk, 1, &shared);
        }
        let mut state = shared.pipeline.lock().unwrap();
        let mut tail = Vec::new();
        state.resampler.flush(&mut tail).unwrap();
        push_bounded(&mut state, &tail);
        assert_eq!(state.dropped_samples, 0);
        assert!(
            (state.samples.len() as i64 - 4000).abs() <= 4,
            "{}",
            state.samples.len()
        );
        assert_eq!(state.resampler.input_rate(), 48_000);
        assert_eq!(state.resampler.output_rate(), 16_000);
        let samples: Vec<f32> = state.samples.iter().copied().collect();
        let rms = rms_of(&samples);
        assert!((rms - 0.5 / 2.0_f32.sqrt()).abs() < 0.03, "rms={rms}");
    }

    #[test]
    fn buffer_is_bounded_and_counts_dropped_samples() {
        let shared = shared(1000, 1000, 1, VadConfig::default());
        let input = vec![0.25f32; 2000];
        ingest_interleaved(&input, 1, &shared);
        let state = shared.pipeline.lock().unwrap();
        assert_eq!(state.samples.len(), 1000);
        assert_eq!(state.dropped_samples, 1000);
        assert_eq!(state.samples.front(), Some(&0.25));
    }

    #[test]
    fn speech_start_and_end_of_utterance_flags_come_from_real_vad() {
        let shared = shared(16_000, 16_000, 60, VadConfig::default());
        let speech = sine_input(16_000, 440.0, 200, 0.2);
        ingest_interleaved(&speech, 1, &shared);
        assert!(shared.pipeline.lock().unwrap().speech_detected);
        assert!(!shared.pipeline.lock().unwrap().utterance_ended);
        let silence = vec![0.0f32; 16_000 * 9 / 10];
        ingest_interleaved(&silence, 1, &shared);
        let state = shared.pipeline.lock().unwrap();
        assert!(state.utterance_ended);
        assert_eq!(state.vad.state(), crate::audio::vad::VadState::Silence);
        // Ensure the captured audio remains 16 kHz mono bounded data.
        assert!((state.samples.len() as i64 - 17_600).abs() <= 4);
    }

    #[test]
    fn asynchronous_errors_are_kept_once_and_clear_level() {
        let level = AudioLevel::new();
        let shared = shared(16_000, 16_000, 60, VadConfig::default());
        shared.level.set(0.5);
        let _ = level;
        shared.record_error("device disconnected".to_string());
        shared.record_error("second error".to_string());
        assert_eq!(shared.level.get(), 0.0);
        let taken = shared.error.lock().unwrap().take();
        assert_eq!(taken.as_deref(), Some("device disconnected"));
        assert!(shared.error.lock().unwrap().is_none());
    }

    #[test]
    fn options_validate_rates_and_buffer_duration() {
        AudioCaptureOptions::default().validate().unwrap();
        assert!(AudioCaptureOptions {
            target_rate: 0,
            ..AudioCaptureOptions::default()
        }
        .validate()
        .is_err());
        assert!(AudioCaptureOptions {
            max_buffer_seconds: 0,
            ..AudioCaptureOptions::default()
        }
        .validate()
        .is_err());
        assert!(AudioCaptureOptions {
            vad: VadConfig {
                frame_ms: 5,
                ..VadConfig::default()
            },
            ..AudioCaptureOptions::default()
        }
        .validate()
        .is_err());
    }
}
