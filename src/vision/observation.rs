//! Observation engine: turns a live [`FrameSource`] into useful, bounded,
//! coordinate-aware visual context during an active task.
//!
//! The engine polls the source only when the observation policy says a new
//! sample is due, preprocesses frames to preserve resolution and coordinate
//! metadata, reduces duplicate frames before JPEG/PNG encoding, stores accepted
//! frames in a bounded memory queue, and emits typed observation events. It
//! never sends frames to a network service; local visual processing stays
//! separate from any cloud reasoning pipeline.

use std::sync::Arc;
use std::time::Duration;

use crate::control::geometry::Rect;

use super::capture::{CaptureError, FramePoll, FrameSource, MonitorInfo};
use super::change::{ChangeConfig, ChangeDetector};
use super::frame::CaptureBackendKind;
use super::policy::{ObservationPolicy, ObservationPolicyConfig};
use super::preprocess::{
    EncodedImageFormat, PreprocessConfig, PreprocessError, PreprocessMode, Preprocessor,
};
use super::queue::{FrameQueue, ProcessedFrame, QueuePush};

const LOW_RESOURCE_MAX_FRAMES: usize = 3;
const LOW_RESOURCE_MAX_BYTES: usize = 8 * 1024 * 1024;
const BALANCED_MAX_FRAMES: usize = 4;
const BALANCED_MAX_BYTES: usize = 24 * 1024 * 1024;
const HIGH_DETAIL_MAX_FRAMES: usize = 6;
const HIGH_DETAIL_MAX_BYTES: usize = 96 * 1024 * 1024;

/// Complete configuration of the local observation pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationConfig {
    pub mode: PreprocessMode,
    pub preprocess: PreprocessConfig,
    pub policy: ObservationPolicyConfig,
    pub change: ChangeConfig,
    /// Maximum frames retained in the bounded queue.
    pub max_frames: usize,
    /// Maximum total bytes (raw pixels + encoded payload) retained.
    pub max_bytes: usize,
}

impl ObservationConfig {
    pub fn for_mode(mode: PreprocessMode) -> Self {
        let (max_frames, max_bytes) = match mode {
            PreprocessMode::LowResource => (LOW_RESOURCE_MAX_FRAMES, LOW_RESOURCE_MAX_BYTES),
            PreprocessMode::Balanced => (BALANCED_MAX_FRAMES, BALANCED_MAX_BYTES),
            PreprocessMode::HighDetail => (HIGH_DETAIL_MAX_FRAMES, HIGH_DETAIL_MAX_BYTES),
        };
        Self {
            mode,
            preprocess: PreprocessConfig::for_mode(mode),
            policy: ObservationPolicyConfig::for_mode(mode),
            change: ChangeConfig::default(),
            max_frames,
            max_bytes,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.preprocess.mode != self.mode {
            return Err("preprocess mode must match observation mode".to_string());
        }
        if self.policy.mode != self.mode {
            return Err("observation policy mode must match observation mode".to_string());
        }
        self.preprocess
            .validate()
            .map_err(|err| format!("invalid preprocess config: {err}"))?;
        self.policy
            .validate()
            .map_err(|err| format!("invalid observation policy: {err}"))?;
        self.change.validate()?;
        FrameQueue::new(self.max_frames, self.max_bytes).map(|_| ())
    }
}

/// Why a captured frame did not enter the processed queue.
#[derive(Debug, Clone, PartialEq)]
pub enum FrameSkipReason {
    /// Content matched the previous accepted frame within tolerance.
    Duplicate { changed_ratio: f32, mean_delta: f32 },
    /// The processed frame is larger than the queue's total memory budget.
    TooLarge { bytes: usize, max_bytes: usize },
}

/// Why an observation session ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObservationStopReason {
    Requested,
    CaptureError(String),
}

/// Running counters reported in the stopped event.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ObservationStats {
    pub frames_captured: u64,
    pub frames_accepted: u64,
    pub duplicate_frames: u64,
    pub rejected_frames: u64,
    pub evicted_frames: u64,
    pub encoded_bytes: u64,
    pub queue_frames: usize,
    pub queue_bytes: usize,
}

/// Typed observation event. `elapsed` is measured from session start.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationEvent {
    pub elapsed: Duration,
    pub kind: ObservationEventKind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ObservationEventKind {
    Started {
        backend: CaptureBackendKind,
        mode: PreprocessMode,
        monitors: Vec<MonitorInfo>,
    },
    FrameAccepted {
        frame_id: u64,
        width: u32,
        height: u32,
        original_width: u32,
        original_height: u32,
        desktop_rect: Rect,
        monitor_index: Option<usize>,
        changed_ratio: f32,
        mean_delta: f32,
        desktop_regions: Vec<Rect>,
        encoded_bytes: usize,
        encoded_format: EncodedImageFormat,
        quality: u8,
        queue_frames: usize,
        queue_bytes: usize,
        evicted_ids: Vec<u64>,
        next_interval: Duration,
    },
    FrameSkipped {
        frame_id: u64,
        reason: FrameSkipReason,
        next_interval: Duration,
    },
    Error {
        message: String,
    },
    Stopped {
        reason: ObservationStopReason,
        stats: ObservationStats,
    },
}

impl ObservationEventKind {
    /// Short one-line status for UI logs.
    pub fn summary(&self) -> String {
        match self {
            Self::Started {
                backend,
                mode,
                monitors,
            } => format!(
                "Observation started: {} via {} mode ({} monitor{})",
                backend.label(),
                mode.label(),
                monitors.len(),
                if monitors.len() == 1 { "" } else { "s" }
            ),
            Self::FrameAccepted {
                frame_id,
                width,
                height,
                encoded_bytes,
                queue_frames,
                queue_bytes,
                desktop_regions,
                ..
            } => format!(
                "Observed frame #{frame_id}: {width}x{height}, {} encoded bytes, {} region(s), queue {queue_frames} frame(s)/{queue_bytes} bytes",
                encoded_bytes,
                desktop_regions.len()
            ),
            Self::FrameSkipped {
                frame_id, reason, ..
            } => match reason {
                FrameSkipReason::Duplicate {
                    changed_ratio,
                    mean_delta,
                } => format!(
                    "Skipped duplicate frame #{frame_id} (changed {:.2}%, mean delta {:.1})",
                    changed_ratio * 100.0,
                    mean_delta
                ),
                FrameSkipReason::TooLarge { bytes, max_bytes } => format!(
                    "Skipped frame #{frame_id}: {bytes} bytes exceeds queue budget {max_bytes}"
                ),
            },
            Self::Error { message } => format!("Observation error: {message}"),
            Self::Stopped { reason, stats } => match reason {
                ObservationStopReason::Requested => format!(
                    "Observation stopped: {} captured, {} accepted, {} duplicate, {} rejected",
                    stats.frames_captured,
                    stats.frames_accepted,
                    stats.duplicate_frames,
                    stats.rejected_frames
                ),
                ObservationStopReason::CaptureError(message) => {
                    format!("Observation stopped after capture error: {message}")
                }
            },
        }
    }
}

/// Stateful local observation session bound to a live capture source.
pub struct ObservationSession {
    config: ObservationConfig,
    source: Box<dyn FrameSource>,
    preprocessor: Preprocessor,
    detector: ChangeDetector,
    policy: ObservationPolicy,
    queue: FrameQueue,
    monitors: Vec<MonitorInfo>,
    sequence: u64,
    started: bool,
    stopped: bool,
    stop_reason: Option<ObservationStopReason>,
    next_capture_at: Duration,
    stats: ObservationStats,
}

impl ObservationSession {
    pub fn new(source: Box<dyn FrameSource>, config: ObservationConfig) -> Result<Self, String> {
        config.validate()?;
        let preprocessor =
            Preprocessor::new(config.preprocess.clone()).map_err(|err| err.to_string())?;
        let detector = ChangeDetector::new(config.change.clone())?;
        let policy = ObservationPolicy::new(config.policy)?;
        let queue = FrameQueue::new(config.max_frames, config.max_bytes)?;
        let monitors = source.monitors();
        Ok(Self {
            config,
            source,
            preprocessor,
            detector,
            policy,
            queue,
            monitors,
            sequence: 0,
            started: false,
            stopped: false,
            stop_reason: None,
            next_capture_at: Duration::ZERO,
            stats: ObservationStats::default(),
        })
    }

    pub fn config(&self) -> &ObservationConfig {
        &self.config
    }

    pub fn backend(&self) -> CaptureBackendKind {
        self.source.backend()
    }

    pub fn monitors(&self) -> &[MonitorInfo] {
        &self.monitors
    }

    pub fn queue(&self) -> &FrameQueue {
        &self.queue
    }

    pub fn latest(&self) -> Option<Arc<ProcessedFrame>> {
        self.queue.latest()
    }

    pub fn next_capture_at(&self) -> Duration {
        self.next_capture_at
    }

    /// Ignore the adaptive backoff for the next poll so an action result can
    /// be observed promptly. The policy schedule resumes after that capture.
    pub fn schedule_capture_now(&mut self) {
        self.next_capture_at = Duration::ZERO;
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn stop_reason(&self) -> Option<&ObservationStopReason> {
        self.stop_reason.as_ref()
    }

    pub fn stats(&self) -> &ObservationStats {
        &self.stats
    }

    pub fn last_error(&self) -> Option<&str> {
        match &self.stop_reason {
            Some(ObservationStopReason::CaptureError(message)) => Some(message.as_str()),
            _ => None,
        }
    }

    /// Event announcing the source and its monitor layout. It does not trigger
    /// capture or a portal permission prompt by itself.
    pub fn started_event(&mut self) -> ObservationEvent {
        self.started = true;
        ObservationEvent {
            elapsed: Duration::ZERO,
            kind: ObservationEventKind::Started {
                backend: self.source.backend(),
                mode: self.config.mode,
                monitors: self.monitors.clone(),
            },
        }
    }

    /// Poll the source if the adaptive schedule says a sample is due.
    pub fn poll_if_due(&mut self, timeout: Duration, elapsed: Duration) -> Vec<ObservationEvent> {
        if self.stopped || elapsed < self.next_capture_at {
            return Vec::new();
        }
        self.poll_once(timeout, elapsed)
    }

    /// Capture and process one frame immediately. The caller decides when a
    /// capture is due (see [`Self::poll_if_due`]).
    pub fn poll_once(&mut self, timeout: Duration, elapsed: Duration) -> Vec<ObservationEvent> {
        if self.stopped {
            return Vec::new();
        }
        match self.source.poll_frame(timeout) {
            Ok(FramePoll::NoNewFrame) => {
                // The source is alive but static; retry on the current policy
                // schedule without inventing a frame or event.
                self.next_capture_at = elapsed + self.policy.current_interval();
                Vec::new()
            }
            Ok(FramePoll::Frame(captured)) => self.process_captured(captured, elapsed),
            Err(CaptureError::Stopped) => self
                .finish(elapsed, ObservationStopReason::Requested)
                .into_iter()
                .collect(),
            Err(err) => self.fail(elapsed, err.to_string()),
        }
    }

    fn process_captured(
        &mut self,
        captured: super::capture::CapturedFrame,
        elapsed: Duration,
    ) -> Vec<ObservationEvent> {
        self.sequence = self.sequence.saturating_add(1);
        let frame_id = self.sequence;
        self.stats.frames_captured += 1;
        let captured_at = elapsed;
        let frame = match captured.into_frame(frame_id, captured_at, self.source.backend()) {
            Ok(frame) => frame,
            Err(err) => return self.fail(elapsed, format!("invalid captured frame: {err}")),
        };
        let prepared = self.preprocessor.prepare(frame);
        let had_previous = self.detector.previous_frame().is_some();
        let report = self.detector.update(&prepared.frame);

        if !report.changed {
            self.stats.duplicate_frames += 1;
            let next_interval = self.policy.record(false);
            self.next_capture_at = captured_at + next_interval;
            self.sync_queue_stats();
            return vec![ObservationEvent {
                elapsed: captured_at,
                kind: ObservationEventKind::FrameSkipped {
                    frame_id,
                    reason: FrameSkipReason::Duplicate {
                        changed_ratio: report.changed_ratio,
                        mean_delta: report.mean_delta,
                    },
                    next_interval,
                },
            }];
        }

        let mut desktop_regions = Vec::with_capacity(report.regions.len());
        for region in &report.regions {
            match prepared.frame.map_image_rect_to_desktop(*region) {
                Ok(mapped) => desktop_regions.push(mapped),
                Err(err) => {
                    return self.fail(
                        captured_at,
                        format!("cannot map changed region to desktop coordinates: {err}"),
                    );
                }
            }
        }
        if !had_previous && desktop_regions.is_empty() {
            desktop_regions.push(prepared.frame.metadata.desktop_rect);
        }

        let encoded = match self.preprocessor.encode(&prepared.frame) {
            Ok(encoded) => encoded,
            Err(err) => return self.fail(captured_at, encode_failure(err)),
        };
        let encoded_bytes = encoded.bytes.len();
        let encoded_format = encoded.format;
        let quality = encoded.quality;
        let width = prepared.frame.width;
        let height = prepared.frame.height;
        let original_width = prepared.frame.metadata.original_width;
        let original_height = prepared.frame.metadata.original_height;
        let desktop_rect = prepared.frame.metadata.desktop_rect;
        let monitor_index = prepared.frame.metadata.monitor_index;
        let processed = Arc::new(ProcessedFrame {
            frame: prepared.frame,
            encoded,
            changed_ratio: report.changed_ratio,
            desktop_regions: desktop_regions.clone(),
            change_signature: report.signature,
        });
        let push = self.queue.push(processed.clone());
        let next_interval = self.policy.record(true);
        self.next_capture_at = captured_at + next_interval;

        match push {
            QueuePush::Stored { evicted } => {
                self.stats.frames_accepted += 1;
                self.stats.evicted_frames += evicted.len() as u64;
                self.stats.encoded_bytes += encoded_bytes as u64;
                self.sync_queue_stats();
                vec![ObservationEvent {
                    elapsed: captured_at,
                    kind: ObservationEventKind::FrameAccepted {
                        frame_id,
                        width,
                        height,
                        original_width,
                        original_height,
                        desktop_rect,
                        monitor_index,
                        changed_ratio: report.changed_ratio,
                        mean_delta: report.mean_delta,
                        desktop_regions,
                        encoded_bytes,
                        encoded_format,
                        quality,
                        queue_frames: self.queue.len(),
                        queue_bytes: self.queue.bytes(),
                        evicted_ids: evicted,
                        next_interval,
                    },
                }]
            }
            QueuePush::RejectedTooLarge {
                frame_id,
                bytes,
                max_bytes,
            } => {
                self.stats.rejected_frames += 1;
                self.sync_queue_stats();
                vec![ObservationEvent {
                    elapsed: captured_at,
                    kind: ObservationEventKind::FrameSkipped {
                        frame_id,
                        reason: FrameSkipReason::TooLarge { bytes, max_bytes },
                        next_interval,
                    },
                }]
            }
        }
    }

    /// Stop the session if it is still running, releasing backend resources
    /// (closing a PipeWire stream and portal session) and returning the final
    /// stopped event with accumulated statistics.
    pub fn stop(
        &mut self,
        elapsed: Duration,
        reason: ObservationStopReason,
    ) -> Option<ObservationEvent> {
        if self.stopped {
            return None;
        }
        let event = self.finish(elapsed, reason);
        self.source.stop();
        event
    }

    fn finish(
        &mut self,
        elapsed: Duration,
        reason: ObservationStopReason,
    ) -> Option<ObservationEvent> {
        if self.stopped {
            return None;
        }
        self.stopped = true;
        self.stop_reason = Some(reason.clone());
        self.sync_queue_stats();
        Some(ObservationEvent {
            elapsed,
            kind: ObservationEventKind::Stopped {
                reason,
                stats: self.stats.clone(),
            },
        })
    }

    fn fail(&mut self, elapsed: Duration, message: String) -> Vec<ObservationEvent> {
        let error = ObservationEvent {
            elapsed,
            kind: ObservationEventKind::Error {
                message: message.clone(),
            },
        };
        let stopped = self.finish(elapsed, ObservationStopReason::CaptureError(message));
        let mut events = vec![error];
        if let Some(stopped) = stopped {
            events.push(stopped);
        }
        self.source.stop();
        events
    }

    fn sync_queue_stats(&mut self) {
        self.stats.queue_frames = self.queue.len();
        self.stats.queue_bytes = self.queue.bytes();
    }
}

impl Drop for ObservationSession {
    fn drop(&mut self) {
        if !self.stopped {
            self.source.stop();
            self.stopped = true;
        }
    }
}

fn encode_failure(err: PreprocessError) -> String {
    format!("cannot encode observed frame: {err}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::geometry::Rect;
    use crate::vision::capture::CapturedFrame;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    struct FakeSource {
        backend: CaptureBackendKind,
        monitors: Vec<MonitorInfo>,
        frames: VecDeque<Result<FramePoll, CaptureError>>,
        polls: Arc<AtomicUsize>,
        stopped: Arc<AtomicBool>,
    }

    impl FakeSource {
        fn new(frames: Vec<Result<FramePoll, CaptureError>>) -> (Self, FakeControls) {
            let polls = Arc::new(AtomicUsize::new(0));
            let stopped = Arc::new(AtomicBool::new(false));
            let controls = FakeControls {
                polls: Arc::clone(&polls),
                stopped: Arc::clone(&stopped),
            };
            (
                Self {
                    backend: CaptureBackendKind::X11,
                    monitors: vec![MonitorInfo::new(
                        0,
                        "primary",
                        Rect {
                            x: 0,
                            y: 0,
                            width: 640,
                            height: 480,
                        },
                        true,
                    )],
                    frames: frames.into(),
                    polls,
                    stopped,
                },
                controls,
            )
        }
    }

    struct FakeControls {
        polls: Arc<AtomicUsize>,
        stopped: Arc<AtomicBool>,
    }

    impl FrameSource for FakeSource {
        fn backend(&self) -> CaptureBackendKind {
            self.backend
        }

        fn monitors(&self) -> Vec<MonitorInfo> {
            self.monitors.clone()
        }

        fn poll_frame(&mut self, _timeout: Duration) -> Result<FramePoll, CaptureError> {
            self.polls.fetch_add(1, Ordering::SeqCst);
            self.frames.pop_front().unwrap_or(Ok(FramePoll::NoNewFrame))
        }

        fn stop(&mut self) {
            self.stopped.store(true, Ordering::SeqCst);
        }
    }

    fn captured(width: u32, height: u32, desktop_rect: Rect, pixels: Vec<u8>) -> CapturedFrame {
        CapturedFrame {
            width,
            height,
            pixels,
            desktop_rect,
            monitor_index: Some(0),
        }
    }

    fn solid(width: u32, height: u32, color: [u8; 4], desktop_rect: Rect) -> CapturedFrame {
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for _ in 0..(width * height) {
            pixels.extend_from_slice(&color);
        }
        captured(width, height, desktop_rect, pixels)
    }

    fn rect(x: i32, y: i32, width: i32, height: i32) -> Rect {
        Rect {
            x,
            y,
            width,
            height,
        }
    }

    fn balanced_config() -> ObservationConfig {
        ObservationConfig::for_mode(PreprocessMode::Balanced)
    }

    #[test]
    fn config_for_each_mode_is_valid_and_distinct() {
        let low = ObservationConfig::for_mode(PreprocessMode::LowResource);
        let balanced = ObservationConfig::for_mode(PreprocessMode::Balanced);
        let high = ObservationConfig::for_mode(PreprocessMode::HighDetail);
        assert!(low.validate().is_ok());
        assert!(balanced.validate().is_ok());
        assert!(high.validate().is_ok());
        assert!(low.max_frames <= balanced.max_frames);
        assert!(balanced.max_frames <= high.max_frames);
        assert!(low.max_bytes < balanced.max_bytes);
        assert!(balanced.max_bytes < high.max_bytes);
        assert!(low.preprocess.max_edge < balanced.preprocess.max_edge);
        assert!(balanced.preprocess.max_edge < high.preprocess.max_edge);

        let mut invalid = balanced_config();
        invalid.max_frames = 0;
        assert!(invalid.validate().is_err());
        let mut invalid = balanced_config();
        invalid.preprocess.mode = PreprocessMode::HighDetail;
        assert!(invalid.validate().is_err());
        let mut invalid = balanced_config();
        invalid.policy.mode = PreprocessMode::LowResource;
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn started_event_reports_backend_monitors_and_mode() {
        let (source, _controls) = FakeSource::new(Vec::new());
        let mut session = ObservationSession::new(Box::new(source), balanced_config()).unwrap();
        assert_eq!(session.next_capture_at(), Duration::ZERO);
        let event = session.started_event();
        assert_eq!(event.elapsed, Duration::ZERO);
        match &event.kind {
            ObservationEventKind::Started {
                backend,
                mode,
                monitors,
            } => {
                assert_eq!(*backend, CaptureBackendKind::X11);
                assert_eq!(*mode, PreprocessMode::Balanced);
                assert_eq!(monitors.len(), 1);
                assert_eq!(monitors[0].rect.width, 640);
                assert!(monitors[0].primary);
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert!(event.kind.summary().contains("Observation started"));
    }

    #[test]
    fn first_frame_is_accepted_preprocessed_and_stored_with_coordinates() {
        let desktop = rect(100, 200, 640, 480);
        let first = FramePoll::Frame(solid(64, 48, [10, 20, 30, 255], desktop));
        let (source, _controls) = FakeSource::new(vec![Ok(first)]);
        let mut session = ObservationSession::new(Box::new(source), balanced_config()).unwrap();

        let events = session.poll_once(Duration::from_millis(5), Duration::from_millis(40));
        assert_eq!(events.len(), 1);
        let event = &events[0];
        assert_eq!(event.elapsed, Duration::from_millis(40));
        match &event.kind {
            ObservationEventKind::FrameAccepted {
                frame_id,
                width,
                height,
                desktop_rect,
                desktop_regions,
                encoded_bytes,
                encoded_format,
                quality,
                queue_frames,
                queue_bytes,
                evicted_ids,
                next_interval,
                ..
            } => {
                assert_eq!(*frame_id, 1);
                assert_eq!((*width, *height), (64, 48));
                assert_eq!(*desktop_rect, desktop);
                assert_eq!(desktop_regions, &vec![desktop]);
                assert!(*encoded_bytes > 0);
                assert_eq!(*encoded_format, EncodedImageFormat::Jpeg);
                assert_eq!(*quality, 75);
                assert_eq!(*queue_frames, 1);
                assert!(*queue_bytes > 0);
                assert!(evicted_ids.is_empty());
                assert!(*next_interval < Duration::from_millis(1000));
            }
            other => panic!("unexpected event {other:?}"),
        }

        let queued = session.latest().expect("accepted frame is queued");
        assert_eq!(queued.frame.metadata.sequence, 1);
        assert_eq!(queued.frame.metadata.captured_at, Duration::from_millis(40));
        assert_eq!(queued.frame.metadata.desktop_rect, desktop);
        assert_eq!(queued.frame.metadata.backend, CaptureBackendKind::X11);
        assert_eq!(queued.encoded.bytes[..2], [0xFF, 0xD8]);
        assert_eq!(session.queue().len(), 1);
        assert_eq!(session.stats().frames_captured, 1);
        assert_eq!(session.stats().frames_accepted, 1);
        assert_eq!(session.queue().bytes(), queued.memory_bytes());
        assert!(session.next_capture_at() > Duration::from_millis(40));
    }

    #[test]
    fn duplicate_frames_are_skipped_without_encoding_or_growing_queue() {
        let desktop = rect(0, 0, 64, 48);
        let frame = solid(64, 48, [50, 60, 70, 255], desktop);
        let (source, controls) = FakeSource::new(vec![
            Ok(FramePoll::Frame(frame.clone())),
            Ok(FramePoll::Frame(frame)),
        ]);
        let mut session = ObservationSession::new(Box::new(source), balanced_config()).unwrap();

        let first = session.poll_once(Duration::ZERO, Duration::ZERO);
        assert!(matches!(
            first[0].kind,
            ObservationEventKind::FrameAccepted { .. }
        ));
        let bytes_after_first = session.stats().encoded_bytes;
        let second = session.poll_once(Duration::ZERO, Duration::from_millis(250));
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].elapsed, Duration::from_millis(250));
        match &second[0].kind {
            ObservationEventKind::FrameSkipped {
                frame_id,
                reason:
                    FrameSkipReason::Duplicate {
                        changed_ratio,
                        mean_delta,
                    },
                next_interval,
            } => {
                assert_eq!(*frame_id, 2);
                assert_eq!(*changed_ratio, 0.0);
                assert_eq!(*mean_delta, 0.0);
                assert!(*next_interval > Duration::from_millis(250));
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert_eq!(session.queue().len(), 1);
        assert_eq!(session.latest().unwrap().id(), 1);
        assert_eq!(session.stats().encoded_bytes, bytes_after_first);
        assert_eq!(session.stats().duplicate_frames, 1);
        assert_eq!(controls.polls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn localized_change_maps_regions_into_desktop_coordinates() {
        let desktop = rect(100, 200, 640, 480);
        let base = solid(64, 64, [0, 0, 0, 255], desktop);
        let mut changed_pixels = base.pixels.clone();
        // Change the top-left 8x8 image block.
        for y in 0..8usize {
            for x in 0..8usize {
                let index = (y * 64 + x) * 4;
                changed_pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        let changed = captured(64, 64, desktop, changed_pixels);
        let (source, _controls) = FakeSource::new(vec![
            Ok(FramePoll::Frame(base)),
            Ok(FramePoll::Frame(changed)),
        ]);
        let mut session = ObservationSession::new(Box::new(source), balanced_config()).unwrap();
        let _ = session.poll_once(Duration::ZERO, Duration::ZERO);
        let events = session.poll_once(Duration::ZERO, Duration::from_millis(200));
        match &events[0].kind {
            ObservationEventKind::FrameAccepted {
                desktop_regions,
                changed_ratio,
                ..
            } => {
                assert!(*changed_ratio > 0.0);
                assert_eq!(desktop_regions.len(), 1);
                let region = desktop_regions[0];
                assert_eq!(region.x, 100);
                assert_eq!(region.y, 200);
                assert!(region.width > 0 && region.width <= desktop.width);
                assert!(region.height > 0 && region.height <= desktop.height);
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert_eq!(session.queue().len(), 2);
    }

    #[test]
    fn queue_evicts_oldest_and_stays_within_limits() {
        let desktop = rect(0, 0, 64, 64);
        let mut frames = Vec::new();
        for shade in [10u8, 80, 160, 240] {
            frames.push(Ok(FramePoll::Frame(solid(
                64,
                64,
                [shade, shade, shade, 255],
                desktop,
            ))));
        }
        let mut config = balanced_config();
        config.max_frames = 2;
        let max_bytes = config.max_bytes;
        let (source, _controls) = FakeSource::new(frames);
        let mut session = ObservationSession::new(Box::new(source), config).unwrap();
        let mut elapsed = Duration::ZERO;
        let mut evicted_events = Vec::new();
        for _ in 0..4 {
            let events = session.poll_once(Duration::ZERO, elapsed);
            if let ObservationEventKind::FrameAccepted { evicted_ids, .. } = &events[0].kind {
                if !evicted_ids.is_empty() {
                    evicted_events.push(evicted_ids.clone());
                }
            }
            elapsed += Duration::from_millis(500);
        }
        assert_eq!(session.queue().len(), 2);
        assert_eq!(evicted_events, vec![vec![1], vec![2]]);
        assert_eq!(session.stats().evicted_frames, 2);
        assert_eq!(session.queue().latest().unwrap().id(), 4);
        assert_eq!(session.queue().oldest().unwrap().id(), 3);
        assert!(session.queue().bytes() <= max_bytes);
    }

    #[test]
    fn frame_larger_than_memory_budget_is_rejected_without_error() {
        let desktop = rect(0, 0, 64, 64);
        let mut config = balanced_config();
        config.max_frames = 2;
        config.max_bytes = 64;
        let (source, _controls) = FakeSource::new(vec![Ok(FramePoll::Frame(solid(
            64,
            64,
            [1, 2, 3, 255],
            desktop,
        )))]);
        let mut session = ObservationSession::new(Box::new(source), config).unwrap();
        let events = session.poll_once(Duration::ZERO, Duration::ZERO);
        match &events[0].kind {
            ObservationEventKind::FrameSkipped {
                frame_id,
                reason: FrameSkipReason::TooLarge { bytes, max_bytes },
                ..
            } => {
                assert_eq!(*frame_id, 1);
                assert!(*bytes > 64);
                assert_eq!(*max_bytes, 64);
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert!(session.queue().is_empty());
        assert_eq!(session.stats().rejected_frames, 1);
        assert_eq!(session.stats().frames_accepted, 0);
        assert!(!session.is_stopped());
    }

    #[test]
    fn poll_if_due_respects_adaptive_schedule_without_extra_polls() {
        let desktop = rect(0, 0, 64, 64);
        let (source, controls) = FakeSource::new(vec![
            Ok(FramePoll::Frame(solid(64, 64, [10, 10, 10, 255], desktop))),
            Ok(FramePoll::Frame(solid(
                64,
                64,
                [200, 200, 200, 255],
                desktop,
            ))),
            Ok(FramePoll::Frame(solid(64, 64, [30, 30, 30, 255], desktop))),
        ]);
        let mut session = ObservationSession::new(Box::new(source), balanced_config()).unwrap();
        let events = session.poll_if_due(Duration::ZERO, Duration::ZERO);
        assert_eq!(events.len(), 1);
        let next = session.next_capture_at();
        assert!(next > Duration::ZERO);
        let before = controls.polls.load(Ordering::SeqCst);
        assert!(session
            .poll_if_due(Duration::ZERO, next - Duration::from_millis(1))
            .is_empty());
        assert_eq!(controls.polls.load(Ordering::SeqCst), before);
        let events = session.poll_if_due(Duration::ZERO, next);
        assert_eq!(events.len(), 1);
        assert_eq!(session.stats().frames_accepted, 2);
    }

    #[test]
    fn no_new_frame_is_not_an_event_and_reschedules_polling() {
        let (source, controls) = FakeSource::new(vec![Ok(FramePoll::NoNewFrame)]);
        let mut session = ObservationSession::new(Box::new(source), balanced_config()).unwrap();
        let events = session.poll_if_due(Duration::from_millis(10), Duration::ZERO);
        assert!(events.is_empty());
        assert_eq!(controls.polls.load(Ordering::SeqCst), 1);
        assert_eq!(
            session.next_capture_at(),
            Duration::from_millis(1000),
            "no-frame retry uses the current balanced interval"
        );
        assert_eq!(session.stats().frames_captured, 0);
        assert!(!session.is_stopped());
    }

    #[test]
    fn capture_error_stops_session_with_error_and_stats() {
        let (source, controls) = FakeSource::new(vec![Err(CaptureError::Unavailable(
            "no display".to_string(),
        ))]);
        let mut session = ObservationSession::new(Box::new(source), balanced_config()).unwrap();
        let events = session.poll_once(Duration::ZERO, Duration::from_millis(5));
        assert_eq!(events.len(), 2);
        assert!(matches!(
            &events[0].kind,
            ObservationEventKind::Error { message } if message.contains("no display")
        ));
        match &events[1].kind {
            ObservationEventKind::Stopped {
                reason: ObservationStopReason::CaptureError(message),
                stats,
            } => {
                assert!(message.contains("no display"));
                assert_eq!(stats.frames_captured, 0);
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert!(session.is_stopped());
        assert!(session.last_error().is_some());
        assert!(controls.stopped.load(Ordering::SeqCst));
        assert!(session
            .poll_once(Duration::ZERO, Duration::from_secs(1))
            .is_empty());
        assert!(session
            .stop(Duration::from_secs(2), ObservationStopReason::Requested)
            .is_none());
    }

    #[test]
    fn stop_emits_final_stats_and_closes_source_once() {
        let desktop = rect(0, 0, 64, 48);
        let (source, controls) = FakeSource::new(vec![Ok(FramePoll::Frame(solid(
            64,
            48,
            [9, 8, 7, 255],
            desktop,
        )))]);
        let mut session = ObservationSession::new(Box::new(source), balanced_config()).unwrap();
        let _ = session.poll_once(Duration::ZERO, Duration::ZERO);
        let stopped = session
            .stop(Duration::from_millis(300), ObservationStopReason::Requested)
            .expect("stop event");
        assert_eq!(stopped.elapsed, Duration::from_millis(300));
        match stopped.kind {
            ObservationEventKind::Stopped { reason, stats } => {
                assert_eq!(reason, ObservationStopReason::Requested);
                assert_eq!(stats.frames_captured, 1);
                assert_eq!(stats.frames_accepted, 1);
                assert_eq!(stats.queue_frames, 1);
                assert!(stats.queue_bytes > 0);
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert!(controls.stopped.load(Ordering::SeqCst));
        assert!(session
            .stop(Duration::from_millis(400), ObservationStopReason::Requested)
            .is_none());
    }

    #[test]
    fn summary_lines_are_human_readable() {
        let event = ObservationEvent {
            elapsed: Duration::from_millis(10),
            kind: ObservationEventKind::Error {
                message: "Wayland portal unavailable".to_string(),
            },
        };
        assert!(event.kind.summary().contains("Observation error"));
        let skipped = ObservationEventKind::FrameSkipped {
            frame_id: 7,
            reason: FrameSkipReason::Duplicate {
                changed_ratio: 0.0,
                mean_delta: 0.0,
            },
            next_interval: Duration::from_secs(1),
        };
        assert!(skipped.summary().contains("duplicate frame #7"));
        let too_large = ObservationEventKind::FrameSkipped {
            frame_id: 8,
            reason: FrameSkipReason::TooLarge {
                bytes: 900,
                max_bytes: 800,
            },
            next_interval: Duration::from_secs(1),
        };
        assert!(too_large.summary().contains("exceeds queue budget"));
    }
}
