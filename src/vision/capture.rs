//! Capture backend abstraction shared by the X11 and Wayland ScreenCast
//! backends.
//!
//! Backends report monitor geometry in absolute desktop pixels and produce
//! tightly packed RGBA8 frames whose `desktop_rect` identifies the exact
//! region of the desktop they cover. The observation engine attaches sequence
//! numbers and timestamps when accepting a frame.

use std::fmt;
use std::time::Duration;

use crate::control::geometry::Rect;

use super::frame::{CaptureBackendKind, Frame, FrameError, FrameMetadata};

/// Monitor information reported by a capture backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonitorInfo {
    pub index: usize,
    pub name: String,
    /// Monitor bounds in absolute desktop pixels.
    pub rect: Rect,
    pub primary: bool,
}

impl MonitorInfo {
    pub fn new(index: usize, name: impl Into<String>, rect: Rect, primary: bool) -> Self {
        Self {
            index,
            name: name.into(),
            rect,
            primary,
        }
    }
}

/// Which part of the desktop to capture. Multiple-monitor selection is
/// represented up front so backends and the observation engine do not assume
/// a single fixed screen size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaptureTarget {
    /// The primary monitor, or the first monitor when none is marked primary.
    #[default]
    PrimaryMonitor,
    /// A specific zero-based monitor index from [`FrameSource::monitors`].
    Monitor(usize),
    /// The bounding box covering all monitors, when the backend supports it.
    AllMonitors,
}

/// Real capture failures. "Unavailable" means the backend cannot operate in
/// the current display session (for example X11 capture under XWayland or a
/// missing PipeWire runtime); "Failed" is a runtime request failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureError {
    Unavailable(String),
    PermissionDenied(String),
    Failed(String),
    Timeout {
        operation: &'static str,
        timeout: Duration,
    },
    Stopped,
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(message) => write!(f, "screen capture unavailable: {message}"),
            Self::PermissionDenied(message) => {
                write!(f, "screen capture permission denied: {message}")
            }
            Self::Failed(message) => write!(f, "screen capture failed: {message}"),
            Self::Timeout { operation, timeout } => write!(
                f,
                "screen capture operation {operation} timed out after {} ms",
                timeout.as_millis()
            ),
            Self::Stopped => write!(f, "screen capture session was stopped"),
        }
    }
}

impl std::error::Error for CaptureError {}

/// Raw RGBA8 frame returned by a capture backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    /// Absolute desktop region covered by this frame.
    pub desktop_rect: Rect,
    /// Monitor index when the frame covers a single monitor.
    pub monitor_index: Option<usize>,
}

impl CapturedFrame {
    /// Attach capture metadata and validate the frame before preprocessing.
    pub fn into_frame(
        self,
        sequence: u64,
        captured_at: Duration,
        backend: CaptureBackendKind,
    ) -> Result<Frame, FrameError> {
        let width = self.width;
        let height = self.height;
        let metadata = FrameMetadata {
            sequence,
            captured_at,
            backend,
            monitor_index: self.monitor_index,
            desktop_rect: self.desktop_rect,
            original_width: width,
            original_height: height,
        };
        Frame::new(width, height, self.pixels, metadata)
    }
}

/// Outcome of polling a capture source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FramePoll {
    /// A newly arrived frame.
    Frame(CapturedFrame),
    /// The source is alive but produced no new frame within the poll timeout
    /// (for example a PipeWire stream on an unchanged desktop).
    NoNewFrame,
}

/// A live screen source. Implementations are real backends: X11 native
/// capture or the Wayland ScreenCast portal with a PipeWire stream.
pub trait FrameSource: Send {
    fn backend(&self) -> CaptureBackendKind;

    /// Monitors known to the backend in absolute desktop coordinates.
    fn monitors(&self) -> Vec<MonitorInfo>;

    /// Wait up to `timeout` for a new frame. Returns [`FramePoll::NoNewFrame`]
    /// when the timeout expires without new content.
    fn poll_frame(&mut self, timeout: Duration) -> Result<FramePoll, CaptureError>;

    /// Release backend resources. Must be idempotent and must terminate the
    /// portal session / PipeWire stream where applicable.
    fn stop(&mut self);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::geometry::Rect;
    use crate::vision::frame::{CaptureBackendKind, FrameFormat};

    #[test]
    fn captured_frame_converts_to_coordinate_aware_frame() {
        let captured = CapturedFrame {
            width: 2,
            height: 1,
            pixels: vec![1, 2, 3, 255, 4, 5, 6, 255],
            desktop_rect: Rect {
                x: 1920,
                y: 10,
                width: 3840,
                height: 1080,
            },
            monitor_index: Some(1),
        };
        let frame = captured
            .into_frame(
                9,
                Duration::from_millis(450),
                CaptureBackendKind::WaylandPortal,
            )
            .unwrap();
        assert_eq!(frame.format, FrameFormat::Rgba8);
        assert_eq!((frame.width, frame.height), (2, 1));
        assert_eq!(frame.metadata.sequence, 9);
        assert_eq!(frame.metadata.captured_at, Duration::from_millis(450));
        assert_eq!(frame.metadata.backend, CaptureBackendKind::WaylandPortal);
        assert_eq!(frame.metadata.monitor_index, Some(1));
        assert_eq!(
            frame.metadata.desktop_rect,
            Rect {
                x: 1920,
                y: 10,
                width: 3840,
                height: 1080
            }
        );
        assert_eq!(frame.metadata.original_width, 2);
        assert_eq!(frame.metadata.original_height, 1);
        assert_eq!(
            frame.map_pixel_to_desktop(1, 0).unwrap(),
            crate::control::geometry::Point { x: 5759, y: 10 }
        );
    }

    #[test]
    fn captured_frame_rejects_invalid_payload() {
        let captured = CapturedFrame {
            width: 2,
            height: 2,
            pixels: vec![0; 4],
            desktop_rect: Rect {
                x: 0,
                y: 0,
                width: 2,
                height: 2,
            },
            monitor_index: Some(0),
        };
        assert!(captured
            .into_frame(1, Duration::ZERO, CaptureBackendKind::X11)
            .is_err());
    }
}
