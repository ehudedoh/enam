//! Real streaming sample-rate conversion for microphone capture.
//!
//! Input devices are captured at whatever rate and channel count they actually
//! expose. Speech processing needs 16 kHz mono audio, so samples are downmixed
//! and converted with a windowed-sinc low-pass resampler. The resampler keeps
//! its input history and fractional phase across callback blocks, so chunk
//! boundaries do not introduce discontinuities or clicks.

use std::collections::VecDeque;
use std::f64::consts::PI;
use std::fmt;

/// Speech pipeline sample rate consumed by VAD and Whisper.
pub const SPEECH_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResampleError {
    InvalidRate(u32),
    InvalidState,
}

impl fmt::Display for ResampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRate(rate) => write!(f, "invalid sample rate: {rate} Hz"),
            Self::InvalidState => write!(f, "resampler was used after it was flushed"),
        }
    }
}

impl std::error::Error for ResampleError {}

/// Streaming mono sample-rate converter.
pub struct SincResampler {
    input_rate: u32,
    output_rate: u32,
    passthrough: bool,
    step: f64,
    cutoff: f64,
    half_width: usize,
    buffer: VecDeque<f32>,
    buffer_start: i64,
    next_index: f64,
    flushed: bool,
}

impl SincResampler {
    pub fn new(input_rate: u32, output_rate: u32) -> Result<Self, ResampleError> {
        if input_rate == 0 {
            return Err(ResampleError::InvalidRate(input_rate));
        }
        if output_rate == 0 {
            return Err(ResampleError::InvalidRate(output_rate));
        }
        let passthrough = input_rate == output_rate;
        let step = f64::from(input_rate) / f64::from(output_rate);
        // Low-pass cutoff relative to the input Nyquist frequency. When
        // downsampling this prevents aliasing; when upsampling the full input
        // band is preserved.
        let cutoff = if passthrough {
            1.0
        } else {
            (f64::from(output_rate) / f64::from(input_rate)).min(1.0)
        };
        let half_width = if passthrough {
            0
        } else {
            ((16.0 / cutoff).ceil() as usize).clamp(16, 64)
        };
        Ok(Self {
            input_rate,
            output_rate,
            passthrough,
            step,
            cutoff,
            half_width,
            buffer: VecDeque::with_capacity(prefix_capacity(half_width)),
            buffer_start: 0,
            next_index: 0.0,
            flushed: false,
        })
    }

    pub fn input_rate(&self) -> u32 {
        self.input_rate
    }

    pub fn output_rate(&self) -> u32 {
        self.output_rate
    }

    pub fn is_passthrough(&self) -> bool {
        self.passthrough
    }

    /// Convert one block of mono input samples and append converted samples.
    pub fn process(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<(), ResampleError> {
        if self.flushed {
            return Err(ResampleError::InvalidState);
        }
        if self.passthrough {
            output.extend_from_slice(input);
            return Ok(());
        }
        self.buffer.extend(input.iter().copied());
        self.emit_available(output, f64::INFINITY);
        self.trim();
        Ok(())
    }

    /// Emit the tail of the stream using zero padding past the final sample.
    /// After flushing, call [`Self::process`] returns [`ResampleError::InvalidState`].
    pub fn flush(&mut self, output: &mut Vec<f32>) -> Result<(), ResampleError> {
        if self.flushed {
            return Err(ResampleError::InvalidState);
        }
        if self.passthrough {
            self.flushed = true;
            return Ok(());
        }
        let input_end = self.buffer_start + self.buffer.len() as i64;
        self.buffer
            .extend(std::iter::repeat_n(0.0_f32, self.half_width + 2));
        self.emit_available(output, input_end as f64);
        self.buffer.clear();
        self.flushed = true;
        Ok(())
    }

    fn emit_available(&mut self, output: &mut Vec<f32>, limit: f64) {
        let half = self.half_width as i64;
        while self.next_index < limit {
            let end = self.buffer_start + self.buffer.len() as i64;
            let center = self.next_index.floor() as i64;
            if center + half > end - 1 {
                break;
            }
            let frac = self.next_index - center as f64;
            let mut sum = 0.0_f64;
            let mut weight_sum = 0.0_f64;
            for k in -(half - 1)..=half {
                let offset = frac - k as f64;
                let x = offset / half as f64;
                if x.abs() >= 1.0 {
                    continue;
                }
                let sinc_arg = self.cutoff * offset;
                let sinc = if sinc_arg.abs() < 1e-12 {
                    1.0
                } else {
                    (PI * sinc_arg).sin() / (PI * sinc_arg)
                };
                let window = 0.5 * (1.0 + (PI * x).cos());
                let weight = sinc * window;
                let index = center + k;
                if index >= self.buffer_start && index < end {
                    let sample = self.buffer[(index - self.buffer_start) as usize];
                    sum += f64::from(sample) * weight;
                    weight_sum += weight;
                }
            }
            if weight_sum.abs() > 1e-12 {
                output.push((sum / weight_sum) as f32);
            } else {
                output.push(0.0);
            }
            self.next_index += self.step;
        }
    }

    fn trim(&mut self) {
        let half = self.half_width as i64;
        let keep_from = self.next_index.floor() as i64 - half + 1;
        let drop = (keep_from - self.buffer_start).clamp(0, self.buffer.len() as i64);
        for _ in 0..drop {
            self.buffer.pop_front();
        }
        self.buffer_start += drop;
    }
}

fn prefix_capacity(half_width: usize) -> usize {
    half_width * 4 + 32
}

/// Convenience helper for finite buffers (tests and WAV import).
pub fn resample_mono(
    input: &[f32],
    input_rate: u32,
    output_rate: u32,
) -> Result<Vec<f32>, ResampleError> {
    let mut resampler = SincResampler::new(input_rate, output_rate)?;
    let mut output = Vec::with_capacity(
        ((input.len() as f64) * f64::from(output_rate) / f64::from(input_rate)).ceil() as usize,
    );
    resampler.process(input, &mut output)?;
    resampler.flush(&mut output)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq_hz: f64, rate: u32, seconds: f64, amplitude: f32) -> Vec<f32> {
        let count = (f64::from(rate) * seconds).round() as usize;
        (0..count)
            .map(|index| {
                let t = index as f64 / f64::from(rate);
                amplitude * (2.0 * PI * freq_hz * t).sin() as f32
            })
            .collect()
    }

    #[test]
    fn rejects_zero_sample_rates() {
        assert_eq!(
            SincResampler::new(0, 16_000).err(),
            Some(ResampleError::InvalidRate(0))
        );
        assert_eq!(
            SincResampler::new(48_000, 0).err(),
            Some(ResampleError::InvalidRate(0))
        );
    }

    #[test]
    fn equal_rates_are_passed_through_exactly() {
        let input = [0.0_f32, 0.25, -0.5, 1.0];
        let output = resample_mono(&input, 16_000, 16_000).unwrap();
        assert_eq!(output, input);
    }

    #[test]
    fn downsamples_48k_to_16k_with_length_and_tone_preserved() {
        let input = sine(1000.0, 48_000, 0.25, 0.5);
        let output = resample_mono(&input, 48_000, 16_000).unwrap();
        assert!(
            (output.len() as i64 - 4000).abs() <= 2,
            "len={}",
            output.len()
        );
        // Ignore filter edge transients and verify the tone is preserved with
        // the expected frequency and amplitude.
        let interior = &output[100..3900];
        let rms = (interior
            .iter()
            .map(|sample| f64::from(*sample).powi(2))
            .sum::<f64>()
            / interior.len() as f64)
            .sqrt();
        assert!((rms - 0.5 / 2_f64.sqrt()).abs() < 0.03, "rms={rms}");
        let crossings = interior
            .windows(2)
            .filter(|pair| (pair[0] >= 0.0) != (pair[1] >= 0.0))
            .count();
        // 1000 Hz over 0.2375 s is about 237.5 cycles -> ~475 crossings.
        assert!((crossings as i64 - 475).abs() < 12, "crossings={crossings}");
    }

    #[test]
    fn converts_44100_to_16k_and_upsamples_8k_to_16k() {
        let input = sine(440.0, 44_100, 0.5, 0.4);
        let output = resample_mono(&input, 44_100, 16_000).unwrap();
        let expected = (input.len() as f64 * 16_000.0 / 44_100.0).round() as i64;
        assert!((output.len() as i64 - expected).abs() <= 2);

        let input = sine(440.0, 8_000, 0.25, 0.4);
        let output = resample_mono(&input, 8_000, 16_000).unwrap();
        assert!((output.len() as i64 - 4000).abs() <= 2);
        let crossings = output[100..3900]
            .windows(2)
            .filter(|pair| (pair[0] >= 0.0) != (pair[1] >= 0.0))
            .count();
        // 440 Hz over 0.2375 s is ~104.5 cycles -> ~209 crossings.
        assert!((crossings as i64 - 209).abs() < 10, "crossings={crossings}");
    }

    #[test]
    fn streaming_chunk_boundaries_match_single_buffer() {
        let input = sine(730.0, 48_000, 0.3, 0.35);
        let whole = resample_mono(&input, 48_000, 16_000).unwrap();

        let mut resampler = SincResampler::new(48_000, 16_000).unwrap();
        let mut chunked = Vec::new();
        for chunk in input.chunks(173) {
            resampler.process(chunk, &mut chunked).unwrap();
        }
        resampler.flush(&mut chunked).unwrap();
        assert_eq!(whole.len(), chunked.len());
        for (expected, actual) in whole.iter().zip(&chunked) {
            assert!((expected - actual).abs() < 1e-6);
        }
    }

    #[test]
    fn rejects_processing_after_flush() {
        let mut resampler = SincResampler::new(48_000, 16_000).unwrap();
        let mut output = Vec::new();
        resampler.flush(&mut output).unwrap();
        assert_eq!(
            resampler.process(&[0.1], &mut output),
            Err(ResampleError::InvalidState)
        );
    }
}
