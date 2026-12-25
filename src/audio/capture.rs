//! Real microphone capture through CPAL.
//!
//! The capture stream is created on the engine thread, uses the device's own
//! native sample rate and sample format, downmixes each frame to mono, and
//! computes a real RMS level for the Floating Pill waveform. No sample-rate
//! conversion is performed or claimed here; speech-to-text will consume audio
//! at its native rate through an explicit resampler in the audio milestone.

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::audio::level::AudioLevel;

/// Format negotiated with the input device. This is the device's actual
/// stream format, never an assumed 16 kHz mono format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureInfo {
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_format: SampleFormat,
}

struct SharedState {
    frames: AtomicU64,
    error: Mutex<Option<String>>,
    level: AudioLevel,
}

impl SharedState {
    fn record_error(&self, message: String) {
        self.level.clear();
        if let Ok(mut slot) = self.error.lock() {
            if slot.is_none() {
                *slot = Some(message);
            }
        }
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
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| anyhow!("No microphone input device is available"))?;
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
        };

        let shared = Arc::new(SharedState {
            frames: AtomicU64::new(0),
            error: Mutex::new(None),
            level,
        });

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

    /// Number of mono frames captured since the stream started.
    pub fn frames(&self) -> u64 {
        self.shared.frames.load(Ordering::Relaxed)
    }

    /// Duration of captured audio based on actual frames and device rate.
    pub fn captured_seconds(&self) -> f64 {
        self.frames() as f64 / f64::from(self.info.sample_rate.max(1))
    }

    /// Returns and clears a stream error reported asynchronously by CPAL.
    pub fn take_error(&self) -> Option<String> {
        self.shared
            .error
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    pub fn stop(&mut self) {
        self.stream.take();
        self.shared.level.clear();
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
    let mut sum_squares = 0.0f64;
    let mut frame_count = 0u64;
    for frame in input.chunks_exact(channels) {
        let mut mono = 0.0f64;
        for sample in frame {
            mono += f64::from(f32::from_sample(*sample));
        }
        mono /= channels as f64;
        sum_squares += mono * mono;
        frame_count += 1;
    }
    if frame_count == 0 {
        return;
    }
    shared.frames.fetch_add(frame_count, Ordering::Relaxed);
    let rms = (sum_squares / frame_count as f64).sqrt() as f32;
    shared.level.set(rms);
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

    #[test]
    fn downmix_averages_channels_and_reports_level() {
        let level = AudioLevel::new();
        let shared = SharedState {
            frames: AtomicU64::new(0),
            error: Mutex::new(None),
            level: level.clone(),
        };
        // Stereo frames: (1.0, -1.0) and (0.5, 0.5). Mono values: 0.0, 0.5.
        let input = [1.0f32, -1.0, 0.5, 0.5];
        ingest_interleaved(&input, 2, &shared);
        assert_eq!(shared.frames.load(Ordering::Relaxed), 2);
        let expected = rms_of(&[0.0, 0.5]);
        assert!((level.get() - expected).abs() < 1e-6);

        // Partial trailing frame is ignored.
        ingest_interleaved(&[0.2f32], 2, &shared);
        assert_eq!(shared.frames.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn integer_samples_are_normalized() {
        let level = AudioLevel::new();
        let shared = SharedState {
            frames: AtomicU64::new(0),
            error: Mutex::new(None),
            level: level.clone(),
        };
        // Full-scale i16 positive/negative values average to zero if opposite.
        ingest_interleaved(&[i16::MAX, i16::MIN], 2, &shared);
        assert!(level.get() < 0.001);
        ingest_interleaved(&[i16::MAX, i16::MAX], 2, &shared);
        // Subsequent callback overwrites the level with the latest RMS.
        assert!(level.get() > 0.99);
    }

    #[test]
    fn asynchronous_errors_are_kept_once_and_clear_level() {
        let level = AudioLevel::new();
        level.set(0.5);
        let shared = SharedState {
            frames: AtomicU64::new(0),
            error: Mutex::new(None),
            level: level.clone(),
        };
        shared.record_error("device disconnected".to_string());
        shared.record_error("second error".to_string());
        assert_eq!(level.get(), 0.0);
        let taken = shared.error.lock().unwrap().take();
        assert_eq!(taken.as_deref(), Some("device disconnected"));
        assert!(shared.error.lock().unwrap().is_none());
    }
}
