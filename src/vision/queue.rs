//! Bounded frame memory with oldest-frame eviction.
//!
//! The queue enforces both a maximum number of frames and a maximum total
//! memory footprint so long observation sessions cannot grow without bound.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::control::geometry::Rect;

use super::frame::Frame;
use super::preprocess::EncodedImage;

/// A preprocessed frame plus its compressed representation and change data.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedFrame {
    pub frame: Frame,
    pub encoded: EncodedImage,
    /// Fraction of pixels that changed in this frame.
    pub changed_ratio: f32,
    /// Changed regions mapped to desktop coordinates.
    pub desktop_regions: Vec<Rect>,
    /// Content fingerprint of the preprocessed frame.
    pub change_signature: u64,
}

impl ProcessedFrame {
    pub fn id(&self) -> u64 {
        self.frame.metadata.sequence
    }

    pub fn timestamp_ms(&self) -> u128 {
        self.frame.metadata.captured_at.as_millis()
    }

    /// Memory charged against the queue budget (raw pixels + compressed bytes).
    pub fn memory_bytes(&self) -> usize {
        self.frame
            .pixels
            .len()
            .saturating_add(self.encoded.bytes.len())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueuePush {
    Stored {
        evicted: Vec<u64>,
    },
    RejectedTooLarge {
        frame_id: u64,
        bytes: usize,
        max_bytes: usize,
    },
}

#[derive(Debug, Clone)]
pub struct FrameQueue {
    max_frames: usize,
    max_bytes: usize,
    frames: VecDeque<Arc<ProcessedFrame>>,
    bytes: usize,
    evicted_frames: u64,
    rejected_frames: u64,
}

impl FrameQueue {
    pub fn new(max_frames: usize, max_bytes: usize) -> Result<Self, String> {
        if max_frames == 0 {
            return Err("frame queue max_frames must be at least 1".to_string());
        }
        if max_bytes == 0 {
            return Err("frame queue max_bytes must be at least 1".to_string());
        }
        Ok(Self {
            max_frames,
            max_bytes,
            frames: VecDeque::new(),
            bytes: 0,
            evicted_frames: 0,
            rejected_frames: 0,
        })
    }

    pub fn max_frames(&self) -> usize {
        self.max_frames
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn evicted_frames(&self) -> u64 {
        self.evicted_frames
    }

    pub fn rejected_frames(&self) -> u64 {
        self.rejected_frames
    }

    /// Insert a processed frame, evicting the oldest frames as needed.
    pub fn push(&mut self, frame: Arc<ProcessedFrame>) -> QueuePush {
        let bytes = frame.memory_bytes();
        let frame_id = frame.id();
        if bytes > self.max_bytes {
            self.rejected_frames += 1;
            return QueuePush::RejectedTooLarge {
                frame_id,
                bytes,
                max_bytes: self.max_bytes,
            };
        }

        let mut evicted = Vec::new();
        while !self.frames.is_empty()
            && (self.frames.len() >= self.max_frames || self.bytes + bytes > self.max_bytes)
        {
            if let Some(oldest) = self.frames.pop_front() {
                self.bytes = self.bytes.saturating_sub(oldest.memory_bytes());
                evicted.push(oldest.id());
                self.evicted_frames += 1;
            }
        }
        self.bytes += bytes;
        self.frames.push_back(frame);
        QueuePush::Stored { evicted }
    }

    pub fn latest(&self) -> Option<Arc<ProcessedFrame>> {
        self.frames.back().cloned()
    }

    pub fn oldest(&self) -> Option<Arc<ProcessedFrame>> {
        self.frames.front().cloned()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Arc<ProcessedFrame>> {
        self.frames.iter()
    }

    pub fn clear(&mut self) {
        self.frames.clear();
        self.bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::frame::{CaptureBackendKind, FrameMetadata};
    use crate::vision::preprocess::EncodedImageFormat;
    use std::time::Duration;

    fn processed(id: u64, raw_bytes: usize, encoded_bytes: usize) -> Arc<ProcessedFrame> {
        let pixels_len = raw_bytes.max(4);
        let side = ((pixels_len / 4) as f64).sqrt().max(1.0) as u32;
        let width = side;
        let height = side;
        let raw_len = width as usize * height as usize * 4;
        let frame = Frame::new(
            width,
            height,
            vec![0; raw_len],
            FrameMetadata {
                sequence: id,
                captured_at: Duration::from_millis(id * 10),
                backend: CaptureBackendKind::X11,
                monitor_index: Some(0),
                desktop_rect: Rect {
                    x: 0,
                    y: 0,
                    width: width as i32,
                    height: height as i32,
                },
                original_width: width,
                original_height: height,
            },
        )
        .unwrap();
        Arc::new(ProcessedFrame {
            frame,
            encoded: EncodedImage {
                bytes: vec![0; encoded_bytes],
                width,
                height,
                format: EncodedImageFormat::Jpeg,
                quality: 50,
            },
            changed_ratio: 0.1,
            desktop_regions: vec![],
            change_signature: id,
        })
    }

    #[test]
    fn evicts_oldest_when_frame_count_exceeded() {
        let mut queue = FrameQueue::new(2, 10_000_000).unwrap();
        let a = processed(1, 16, 10);
        let b = processed(2, 16, 10);
        let c = processed(3, 16, 10);
        assert_eq!(queue.push(a), QueuePush::Stored { evicted: vec![] });
        assert_eq!(queue.push(b), QueuePush::Stored { evicted: vec![] });
        assert_eq!(queue.push(c), QueuePush::Stored { evicted: vec![1] });
        assert_eq!(queue.len(), 2);
        assert_eq!(queue.latest().unwrap().id(), 3);
        assert_eq!(queue.oldest().unwrap().id(), 2);
        assert_eq!(queue.evicted_frames(), 1);
    }

    #[test]
    fn evicts_until_memory_budget_fits() {
        let a = processed(1, 16, 100);
        let b = processed(2, 16, 100);
        let c = processed(3, 16, 100);
        let frame_cost = a.memory_bytes();
        let mut queue = FrameQueue::new(10, frame_cost * 2).unwrap();
        assert!(matches!(queue.push(a), QueuePush::Stored { .. }));
        assert!(matches!(queue.push(b), QueuePush::Stored { .. }));
        assert_eq!(queue.bytes(), frame_cost * 2);
        assert_eq!(queue.push(c), QueuePush::Stored { evicted: vec![1] });
        assert_eq!(queue.bytes(), frame_cost * 2);
        assert_eq!(queue.len(), 2);
    }

    #[test]
    fn rejects_frame_larger_than_total_budget_without_dropping_existing() {
        let small = processed(1, 16, 10);
        let huge = processed(2, 4096, 100_000);
        let small_cost = small.memory_bytes();
        let mut queue = FrameQueue::new(4, small_cost + 10).unwrap();
        assert!(matches!(queue.push(small), QueuePush::Stored { .. }));
        match queue.push(huge) {
            QueuePush::RejectedTooLarge {
                frame_id,
                bytes,
                max_bytes,
            } => {
                assert_eq!(frame_id, 2);
                assert!(bytes > max_bytes);
            }
            other => panic!("expected rejection, got {other:?}"),
        }
        assert_eq!(queue.len(), 1);
        assert_eq!(queue.rejected_frames(), 1);
        assert_eq!(queue.latest().unwrap().id(), 1);
    }

    #[test]
    fn rejects_invalid_limits() {
        assert!(FrameQueue::new(0, 100).is_err());
        assert!(FrameQueue::new(1, 0).is_err());
    }
}
