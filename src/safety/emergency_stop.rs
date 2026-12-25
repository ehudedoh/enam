//! Double-Escape emergency stop detector.
//!
//! The detector is deliberately tiny and independent from GTK, the engine and
//! any AI provider. Every Escape key press is reported to [`DoubleEscape`];
//! when two presses arrive within the configured interval it reports a stop
//! request and resets so the next press starts a fresh pair.

use std::time::{Duration, Instant};

/// Default interval in milliseconds for the double-Escape gesture.
pub const DEFAULT_DOUBLE_ESCAPE_MS: u64 = 600;
/// Lower bound accepted for the configured interval.
pub const MIN_DOUBLE_ESCAPE_MS: u64 = 100;
/// Upper bound accepted for the configured interval.
pub const MAX_DOUBLE_ESCAPE_MS: u64 = 5_000;

/// Clamp a configured interval to the supported range.
pub fn clamp_interval_ms(ms: u64) -> u64 {
    ms.clamp(MIN_DOUBLE_ESCAPE_MS, MAX_DOUBLE_ESCAPE_MS)
}

/// Detects two Escape presses within a short interval.
#[derive(Debug, Clone)]
pub struct DoubleEscape {
    interval: Duration,
    last_press: Option<Instant>,
}

impl DoubleEscape {
    /// Create a detector with an already validated interval.
    pub fn new(interval: Duration) -> Self {
        Self {
            interval,
            last_press: None,
        }
    }

    /// Create a detector from a configured millisecond interval, clamping it
    /// to the supported range.
    pub fn from_millis(ms: u64) -> Self {
        Self::new(Duration::from_millis(clamp_interval_ms(ms)))
    }

    pub fn interval(&self) -> Duration {
        self.interval
    }

    /// Record one Escape press. Returns `true` when this press completes a
    /// double-Escape within the configured interval.
    pub fn press(&mut self, now: Instant) -> bool {
        let triggered = self
            .last_press
            .map(|previous| now.saturating_duration_since(previous) <= self.interval)
            .unwrap_or(false);
        if triggered {
            self.last_press = None;
        } else {
            self.last_press = Some(now);
        }
        triggered
    }

    /// Forget any half-completed gesture.
    pub fn reset(&mut self) {
        self.last_press = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_press_does_not_trigger() {
        let mut detector = DoubleEscape::new(Duration::from_millis(600));
        assert!(!detector.press(Instant::now()));
    }

    #[test]
    fn second_press_within_interval_triggers() {
        let start = Instant::now();
        let mut detector = DoubleEscape::new(Duration::from_millis(600));
        assert!(!detector.press(start));
        assert!(detector.press(start + Duration::from_millis(250)));
    }

    #[test]
    fn second_press_at_exact_interval_boundary_triggers() {
        let start = Instant::now();
        let mut detector = DoubleEscape::new(Duration::from_millis(600));
        assert!(!detector.press(start));
        assert!(detector.press(start + Duration::from_millis(600)));
    }

    #[test]
    fn second_press_after_interval_starts_a_new_pair() {
        let start = Instant::now();
        let mut detector = DoubleEscape::new(Duration::from_millis(600));
        assert!(!detector.press(start));
        let late = start + Duration::from_millis(900);
        assert!(!detector.press(late));
        assert!(detector.press(late + Duration::from_millis(100)));
    }

    #[test]
    fn trigger_resets_the_detector() {
        let start = Instant::now();
        let mut detector = DoubleEscape::new(Duration::from_millis(600));
        assert!(!detector.press(start));
        assert!(detector.press(start + Duration::from_millis(100)));
        assert!(!detector.press(start + Duration::from_millis(200)));
        assert!(detector.press(start + Duration::from_millis(300)));
    }

    #[test]
    fn three_quick_presses_trigger_once() {
        let start = Instant::now();
        let mut detector = DoubleEscape::new(Duration::from_millis(600));
        assert!(!detector.press(start));
        assert!(detector.press(start + Duration::from_millis(50)));
        assert!(!detector.press(start + Duration::from_millis(100)));
    }

    #[test]
    fn reset_clears_half_completed_gesture() {
        let start = Instant::now();
        let mut detector = DoubleEscape::new(Duration::from_millis(600));
        assert!(!detector.press(start));
        detector.reset();
        assert!(!detector.press(start + Duration::from_millis(100)));
        assert!(detector.press(start + Duration::from_millis(200)));
    }

    #[test]
    fn configured_interval_is_clamped() {
        assert_eq!(clamp_interval_ms(0), MIN_DOUBLE_ESCAPE_MS);
        assert_eq!(clamp_interval_ms(50), MIN_DOUBLE_ESCAPE_MS);
        assert_eq!(clamp_interval_ms(600), 600);
        assert_eq!(clamp_interval_ms(60_000), MAX_DOUBLE_ESCAPE_MS);
        assert_eq!(
            DoubleEscape::from_millis(1).interval(),
            Duration::from_millis(MIN_DOUBLE_ESCAPE_MS)
        );
        assert_eq!(
            DoubleEscape::from_millis(999_999).interval(),
            Duration::from_millis(MAX_DOUBLE_ESCAPE_MS)
        );
    }
}
