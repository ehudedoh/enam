//! Genuine signal-processing voice activity detection.
//!
//! This is a lightweight adaptive energy + zero-crossing detector operating on
//! fixed 20 ms frames of 16 kHz mono audio. It tracks the ambient noise floor,
//! requires several consecutive voiced frames before declaring speech, reports
//! short silent gaps as natural pauses, and reports end-of-utterance only after
//! a longer silence. It never fabricates speech events or transcripts.

use std::fmt;

use super::resample::SPEECH_SAMPLE_RATE;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadConfigError {
    InvalidFrameMs,
    InvalidStartFrames,
    InvalidPauseMs,
    InvalidEndMs,
    InvalidMinRms,
    InvalidNoiseMultiplier,
    InvalidMaxZcr,
}

impl fmt::Display for VadConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::InvalidFrameMs => "VAD frame duration must be between 10 and 50 ms",
            Self::InvalidStartFrames => "VAD speech start frames must be at least 1",
            Self::InvalidPauseMs => "VAD pause duration must be between 50 and 2000 ms",
            Self::InvalidEndMs => "VAD end-of-utterance duration must be at least the pause",
            Self::InvalidMinRms => "VAD minimum RMS threshold must be between 0 and 1",
            Self::InvalidNoiseMultiplier => "VAD noise multiplier must be greater than 1",
            Self::InvalidMaxZcr => "VAD maximum zero-crossing rate must be between 0 and 1",
        };
        f.write_str(message)
    }
}

impl std::error::Error for VadConfigError {}

#[derive(Debug, Clone, PartialEq)]
pub struct VadConfig {
    pub frame_ms: u32,
    pub start_frames: u32,
    pub pause_ms: u32,
    pub end_ms: u32,
    pub min_rms: f32,
    pub noise_multiplier: f32,
    pub max_zcr: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            frame_ms: 20,
            start_frames: 3,
            pause_ms: 250,
            end_ms: 700,
            min_rms: 0.01,
            noise_multiplier: 3.0,
            max_zcr: 0.45,
        }
    }
}

impl VadConfig {
    pub fn validate(&self) -> Result<(), VadConfigError> {
        if !(10..=50).contains(&self.frame_ms) {
            return Err(VadConfigError::InvalidFrameMs);
        }
        if self.start_frames == 0 {
            return Err(VadConfigError::InvalidStartFrames);
        }
        if !(50..=2000).contains(&self.pause_ms) {
            return Err(VadConfigError::InvalidPauseMs);
        }
        if self.end_ms < self.pause_ms || self.end_ms > 5000 {
            return Err(VadConfigError::InvalidEndMs);
        }
        if !self.min_rms.is_finite() || !(0.0..=1.0).contains(&self.min_rms) {
            return Err(VadConfigError::InvalidMinRms);
        }
        if !self.noise_multiplier.is_finite() || self.noise_multiplier <= 1.0 {
            return Err(VadConfigError::InvalidNoiseMultiplier);
        }
        if !self.max_zcr.is_finite() || !(0.0..=1.0).contains(&self.max_zcr) {
            return Err(VadConfigError::InvalidMaxZcr);
        }
        Ok(())
    }

    pub fn frame_samples(&self) -> usize {
        SPEECH_SAMPLE_RATE as usize * self.frame_ms as usize / 1000
    }

    pub fn pause_frames(&self) -> u32 {
        self.pause_ms.div_ceil(self.frame_ms)
    }

    pub fn end_frames(&self) -> u32 {
        self.end_ms.div_ceil(self.frame_ms)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadState {
    Silence,
    Speech,
    Pause,
}

/// Observable VAD transitions. Silent frames report `Silence` once per silent
/// region, speech reports `SpeechStarted`/`SpeechResumed`, natural pauses
/// report `Pause`, and sustained trailing silence reports `EndOfUtterance`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadEvent {
    Silence,
    SpeechStarted,
    Pause,
    SpeechResumed,
    EndOfUtterance,
}

pub struct VoiceActivityDetector {
    config: VadConfig,
    frame: Vec<f32>,
    state: VadState,
    noise_floor: f32,
    voiced_run: u32,
    silent_frames: u32,
    pause_reported: bool,
    silence_reported: bool,
}

impl VoiceActivityDetector {
    pub fn new(config: VadConfig) -> Result<Self, VadConfigError> {
        config.validate()?;
        Ok(Self {
            frame: Vec::with_capacity(config.frame_samples()),
            config,
            state: VadState::Silence,
            noise_floor: 0.001,
            voiced_run: 0,
            silent_frames: 0,
            pause_reported: false,
            silence_reported: false,
        })
    }

    pub fn state(&self) -> VadState {
        self.state
    }

    pub fn noise_floor(&self) -> f32 {
        self.noise_floor
    }

    pub fn is_speech(&self) -> bool {
        matches!(self.state, VadState::Speech | VadState::Pause)
    }

    /// Reset streaming frame state while keeping configuration.
    pub fn reset(&mut self) {
        self.frame.clear();
        self.state = VadState::Silence;
        self.noise_floor = 0.001;
        self.voiced_run = 0;
        self.silent_frames = 0;
        self.pause_reported = false;
        self.silence_reported = false;
    }

    /// Feed mono 16 kHz samples and return the events produced by complete
    /// frames. A partial trailing frame is buffered until more samples arrive.
    pub fn push(&mut self, samples: &[f32]) -> Vec<VadEvent> {
        let frame_len = self.config.frame_samples();
        let mut events = Vec::new();
        for &sample in samples {
            if !sample.is_finite() {
                continue;
            }
            self.frame.push(sample.clamp(-1.0, 1.0));
            if self.frame.len() == frame_len {
                if let Some(event) = self.process_frame() {
                    events.push(event);
                }
                self.frame.clear();
            }
        }
        events
    }

    fn process_frame(&mut self) -> Option<VadEvent> {
        let rms = self.frame_rms();
        let zcr = self.zero_crossing_rate();
        let threshold = (self.noise_floor * self.config.noise_multiplier).max(self.config.min_rms);
        let voiced = rms >= threshold && zcr <= self.config.max_zcr;

        match self.state {
            VadState::Silence => {
                if voiced {
                    self.voiced_run += 1;
                    if self.voiced_run >= self.config.start_frames {
                        self.state = VadState::Speech;
                        self.voiced_run = 0;
                        self.silent_frames = 0;
                        self.pause_reported = false;
                        self.silence_reported = false;
                        return Some(VadEvent::SpeechStarted);
                    }
                    return None;
                }
                self.voiced_run = 0;
                // Adapt only to non-voiced frames so speech does not pull the
                // noise estimate upward.
                self.noise_floor = (self.noise_floor * 0.95 + rms * 0.05).clamp(0.0001, 0.5);
                if !self.silence_reported {
                    self.silence_reported = true;
                    return Some(VadEvent::Silence);
                }
                None
            }
            VadState::Speech | VadState::Pause => {
                if voiced {
                    self.silent_frames = 0;
                    if self.state == VadState::Pause {
                        self.state = VadState::Speech;
                        self.pause_reported = false;
                        return Some(VadEvent::SpeechResumed);
                    }
                    None
                } else {
                    self.silent_frames += 1;
                    if self.silent_frames >= self.config.end_frames() {
                        self.state = VadState::Silence;
                        self.voiced_run = 0;
                        self.silent_frames = 0;
                        self.pause_reported = false;
                        self.silence_reported = true;
                        return Some(VadEvent::EndOfUtterance);
                    }
                    if !self.pause_reported && self.silent_frames >= self.config.pause_frames() {
                        self.state = VadState::Pause;
                        self.pause_reported = true;
                        return Some(VadEvent::Pause);
                    }
                    None
                }
            }
        }
    }

    fn frame_rms(&self) -> f32 {
        if self.frame.is_empty() {
            return 0.0;
        }
        let sum: f64 = self
            .frame
            .iter()
            .map(|sample| f64::from(*sample).powi(2))
            .sum();
        (sum / self.frame.len() as f64).sqrt() as f32
    }

    fn zero_crossing_rate(&self) -> f32 {
        if self.frame.len() < 2 {
            return 0.0;
        }
        let crossings = self
            .frame
            .windows(2)
            .filter(|pair| (pair[0] >= 0.0) != (pair[1] >= 0.0))
            .count();
        crossings as f32 / (self.frame.len() - 1) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq_hz: f64, ms: u32, amplitude: f32) -> Vec<f32> {
        let count = SPEECH_SAMPLE_RATE as usize * ms as usize / 1000;
        (0..count)
            .map(|index| {
                let t = index as f64 / f64::from(SPEECH_SAMPLE_RATE);
                amplitude * (2.0 * std::f64::consts::PI * freq_hz * t).sin() as f32
            })
            .collect()
    }

    fn silence(ms: u32) -> Vec<f32> {
        vec![0.0; SPEECH_SAMPLE_RATE as usize * ms as usize / 1000]
    }

    #[test]
    fn configuration_is_validated() {
        VadConfig::default().validate().unwrap();
        let bad_frame = VadConfig {
            frame_ms: 5,
            ..VadConfig::default()
        };
        assert_eq!(bad_frame.validate(), Err(VadConfigError::InvalidFrameMs));
        let bad_end = VadConfig {
            pause_ms: 500,
            end_ms: 400,
            ..VadConfig::default()
        };
        assert_eq!(bad_end.validate(), Err(VadConfigError::InvalidEndMs));
    }

    #[test]
    fn silence_reports_no_speech_and_single_silence_event() {
        let mut vad = VoiceActivityDetector::new(VadConfig::default()).unwrap();
        let events = vad.push(&silence(100));
        assert_eq!(events, vec![VadEvent::Silence]);
        assert_eq!(vad.state(), VadState::Silence);
        assert!(!vad.is_speech());
        assert!(vad.push(&silence(100)).is_empty());
    }

    #[test]
    fn speech_pause_resume_and_end_of_utterance_are_detected() {
        let mut vad = VoiceActivityDetector::new(VadConfig::default()).unwrap();
        let mut events = Vec::new();
        events.extend(vad.push(&tone(440.0, 200, 0.2)));
        assert!(events.contains(&VadEvent::SpeechStarted));
        assert_eq!(vad.state(), VadState::Speech);

        // A short natural pause (300 ms) is reported as Pause, then speech
        // resumes without ending the utterance.
        events.clear();
        events.extend(vad.push(&silence(300)));
        assert_eq!(events, vec![VadEvent::Pause]);
        assert_eq!(vad.state(), VadState::Pause);
        events.clear();
        events.extend(vad.push(&tone(440.0, 100, 0.2)));
        assert_eq!(events, vec![VadEvent::SpeechResumed]);
        assert_eq!(vad.state(), VadState::Speech);

        // A long silence ends the utterance exactly once.
        events.clear();
        events.extend(vad.push(&silence(900)));
        assert!(events.contains(&VadEvent::Pause));
        assert_eq!(
            events
                .iter()
                .filter(|event| **event == VadEvent::EndOfUtterance)
                .count(),
            1
        );
        assert_eq!(vad.state(), VadState::Silence);
        events.clear();
        events.extend(vad.push(&silence(300)));
        assert!(!events.contains(&VadEvent::EndOfUtterance));
    }

    #[test]
    fn broadband_noise_is_rejected_by_zero_crossing_gate() {
        let config = VadConfig {
            min_rms: 0.005,
            ..VadConfig::default()
        };
        let mut vad = VoiceActivityDetector::new(config).unwrap();
        // Alternating +-0.2 has high RMS and maximum zero-crossing rate.
        let noise: Vec<f32> = (0..1600)
            .map(|i| if i % 2 == 0 { 0.2 } else { -0.2 })
            .collect();
        let events = vad.push(&noise);
        assert!(!events.contains(&VadEvent::SpeechStarted));
        assert_eq!(vad.state(), VadState::Silence);
    }

    #[test]
    fn adaptive_floor_tracks_quiet_background() {
        let config = VadConfig {
            min_rms: 0.0001,
            ..VadConfig::default()
        };
        let mut vad = VoiceActivityDetector::new(config).unwrap();
        let low_noise = tone(100.0, 1000, 0.002);
        let _ = vad.push(&low_noise);
        assert!(vad.noise_floor() > 0.001);
        assert_eq!(vad.state(), VadState::Silence);
    }

    #[test]
    fn chunking_does_not_change_detection() {
        let signal = {
            let mut data = tone(660.0, 160, 0.25);
            data.extend(silence(800));
            data
        };
        let mut whole = VoiceActivityDetector::new(VadConfig::default()).unwrap();
        let whole_events = whole.push(&signal);
        let mut chunked = VoiceActivityDetector::new(VadConfig::default()).unwrap();
        let mut chunk_events = Vec::new();
        for chunk in signal.chunks(173) {
            chunk_events.extend(chunked.push(chunk));
        }
        assert_eq!(whole_events, chunk_events);
        assert!(chunk_events.contains(&VadEvent::SpeechStarted));
        assert!(chunk_events.contains(&VadEvent::EndOfUtterance));
    }
}
