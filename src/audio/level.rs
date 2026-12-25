//! Shared, lock-free microphone level published by the audio callback and read
//! by the GTK waveform visualizer on the main thread.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

#[derive(Clone, Default)]
pub struct AudioLevel {
    bits: Arc<AtomicU32>,
}

impl AudioLevel {
    pub fn new() -> Self {
        Self::default()
    }

    /// Store an RMS level clamped to the valid 0.0..=1.0 range.
    pub fn set(&self, rms: f32) {
        let value = if rms.is_finite() {
            rms.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.bits.store(value.to_bits(), Ordering::Relaxed);
    }

    pub fn get(&self) -> f32 {
        let bits = self.bits.load(Ordering::Relaxed);
        let value = f32::from_bits(bits);
        if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    pub fn clear(&self) {
        self.set(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_are_clamped_and_roundtrip() {
        let level = AudioLevel::new();
        assert_eq!(level.get(), 0.0);
        level.set(0.25);
        assert_eq!(level.get(), 0.25);
        level.set(4.0);
        assert_eq!(level.get(), 1.0);
        level.set(-1.0);
        assert_eq!(level.get(), 0.0);
    }

    #[test]
    fn non_finite_levels_become_silence() {
        let level = AudioLevel::new();
        level.set(f32::NAN);
        assert_eq!(level.get(), 0.0);
        level.set(f32::INFINITY);
        assert_eq!(level.get(), 0.0);
    }

    #[test]
    fn clones_share_the_same_level() {
        let level = AudioLevel::new();
        let observer = level.clone();
        level.set(0.5);
        assert_eq!(observer.get(), 0.5);
        observer.clear();
        assert_eq!(level.get(), 0.0);
    }
}
