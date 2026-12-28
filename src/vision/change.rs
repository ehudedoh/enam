//! Change detection and duplicate-frame reduction between successive frames.
//!
//! Frames are compared in RGBA image space; changed regions are returned as
//! image rectangles which the caller maps through [`Frame::map_image_rect_to_desktop`]
//! to preserve coordinates.

use crate::control::geometry::Rect;

use super::frame::Frame;

#[derive(Debug, Clone, PartialEq)]
pub struct ChangeConfig {
    /// Per-channel delta (0..=255) ignored as sensor/render noise.
    pub pixel_tolerance: u8,
    /// Minimum fraction of changed pixels needed to treat a frame as new.
    pub changed_ratio_threshold: f32,
    /// Coarse grid used to summarize changed regions.
    pub grid: u32,
}

impl Default for ChangeConfig {
    fn default() -> Self {
        Self {
            pixel_tolerance: 8,
            changed_ratio_threshold: 0.002,
            grid: 8,
        }
    }
}

impl ChangeConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.changed_ratio_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.changed_ratio_threshold)
        {
            return Err("change ratio threshold must be between 0 and 1".to_string());
        }
        if self.grid == 0 || self.grid > 64 {
            return Err("change grid must be between 1 and 64 cells".to_string());
        }
        Ok(())
    }
}

/// Result of comparing a new frame with the previous accepted frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ChangeReport {
    /// True when the frame differs enough to be worth storing/sending.
    pub changed: bool,
    /// Fraction of pixels whose max channel delta exceeded the tolerance.
    pub changed_ratio: f32,
    /// Mean per-pixel max-channel delta (0..=255).
    pub mean_delta: f32,
    /// Changed coarse grid cells in image coordinates (bounded by grid²).
    pub regions: Vec<Rect>,
    /// Sampled content fingerprint for diagnostics/deduplication logs.
    pub signature: u64,
}

impl ChangeReport {
    pub fn duplicate(&self) -> bool {
        !self.changed
    }
}

/// Stateful helper that remembers the previous comparison fingerprint while
/// delegating pixel comparison to [`detect_changes`].
#[derive(Debug, Clone)]
pub struct ChangeDetector {
    config: ChangeConfig,
    previous: Option<Frame>,
}

impl ChangeDetector {
    pub fn new(config: ChangeConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            previous: None,
        })
    }

    pub fn config(&self) -> &ChangeConfig {
        &self.config
    }

    pub fn previous_signature(&self) -> Option<u64> {
        self.previous.as_ref().map(|frame| frame.metadata.sequence)
    }

    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// Compare `current` against the previous accepted frame (or treat the
    /// first frame as changed) and remember accepted frames.
    pub fn update(&mut self, current: &Frame) -> ChangeReport {
        let report = detect_changes(self.previous.as_ref(), current, &self.config);
        if report.changed {
            self.previous = Some(current.clone());
        }
        report
    }

    pub fn previous_frame(&self) -> Option<&Frame> {
        self.previous.as_ref()
    }
}

/// Compare two frames deterministically. A missing previous frame always
/// produces a changed report with no regions.
pub fn detect_changes(
    previous: Option<&Frame>,
    current: &Frame,
    config: &ChangeConfig,
) -> ChangeReport {
    let signature = frame_signature(current);
    let Some(previous) = previous else {
        return ChangeReport {
            changed: true,
            changed_ratio: 1.0,
            mean_delta: 0.0,
            regions: Vec::new(),
            signature,
        };
    };

    if previous.width != current.width
        || previous.height != current.height
        || previous.pixels.len() != current.pixels.len()
    {
        return ChangeReport {
            changed: true,
            changed_ratio: 1.0,
            mean_delta: 255.0,
            regions: vec![Rect {
                x: 0,
                y: 0,
                width: current.width as i32,
                height: current.height as i32,
            }],
            signature,
        };
    }

    if previous.pixels == current.pixels {
        return ChangeReport {
            changed: false,
            changed_ratio: 0.0,
            mean_delta: 0.0,
            regions: Vec::new(),
            signature,
        };
    }

    let grid = config.grid.max(1);
    let width = current.width as usize;
    let height = current.height as usize;
    let cell_w = width.div_ceil(grid as usize);
    let cell_h = height.div_ceil(grid as usize);
    let cell_count = (grid * grid) as usize;
    let mut cell_changed = vec![false; cell_count];
    let total_pixels = width * height;
    let tolerance = u32::from(config.pixel_tolerance);
    let mut changed_pixels = 0usize;
    let mut delta_sum = 0u64;

    for y in 0..height {
        let row = y * width * 4;
        for x in 0..width {
            let index = row + x * 4;
            let pr = current.pixels[index];
            let pg = current.pixels[index + 1];
            let pb = current.pixels[index + 2];
            let pa = current.pixels[index + 3];
            let qr = previous.pixels[index];
            let qg = previous.pixels[index + 1];
            let qb = previous.pixels[index + 2];
            let qa = previous.pixels[index + 3];
            let delta = (pr.abs_diff(qr))
                .max(pg.abs_diff(qg))
                .max(pb.abs_diff(qb))
                .max(pa.abs_diff(qa));
            let delta = u32::from(delta);
            delta_sum += u64::from(delta);
            if delta > tolerance {
                changed_pixels += 1;
                let cell_x = (x / cell_w).min(grid as usize - 1);
                let cell_y = (y / cell_h).min(grid as usize - 1);
                cell_changed[cell_y * grid as usize + cell_x] = true;
            }
        }
    }

    let changed_ratio = changed_pixels as f32 / total_pixels.max(1) as f32;
    let mean_delta = delta_sum as f32 / total_pixels.max(1) as f32;
    let changed = changed_ratio > config.changed_ratio_threshold;

    let mut regions = Vec::new();
    if changed {
        for cell_y in 0..grid as usize {
            let mut cell_x = 0usize;
            while cell_x < grid as usize {
                if !cell_changed[cell_y * grid as usize + cell_x] {
                    cell_x += 1;
                    continue;
                }
                let start = cell_x;
                while cell_x < grid as usize && cell_changed[cell_y * grid as usize + cell_x] {
                    cell_x += 1;
                }
                let x = start * cell_w;
                let y = cell_y * cell_h;
                let right = (cell_x * cell_w).min(width);
                let bottom = ((cell_y + 1) * cell_h).min(height);
                if right > x && bottom > y {
                    regions.push(Rect {
                        x: x as i32,
                        y: y as i32,
                        width: (right - x) as i32,
                        height: (bottom - y) as i32,
                    });
                }
            }
        }
    }

    ChangeReport {
        changed,
        changed_ratio,
        mean_delta,
        regions: if changed { regions } else { Vec::new() },
        signature,
    }
}

/// Stable sampled fingerprint over the RGBA buffer (FNV-1a).
pub fn frame_signature(frame: &Frame) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let pixels = frame.pixel_count().max(1);
    let step = (pixels / 4096).max(1);
    let mut feed = |byte: u8| {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for byte in frame.width.to_le_bytes() {
        feed(byte);
    }
    for byte in frame.height.to_le_bytes() {
        feed(byte);
    }
    for pixel in (0..pixels).step_by(step) {
        let index = pixel * 4;
        let slice = &frame.pixels[index..index + 4];
        for byte in slice {
            feed(*byte);
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::frame::{CaptureBackendKind, FrameMetadata};
    use std::time::Duration;

    fn frame(width: u32, height: u32, fill: [u8; 4]) -> Frame {
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for _ in 0..width * height {
            pixels.extend_from_slice(&fill);
        }
        Frame::new(
            width,
            height,
            pixels,
            FrameMetadata {
                sequence: 1,
                captured_at: Duration::ZERO,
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
        .unwrap()
    }

    fn set_pixel(frame: &mut Frame, x: u32, y: u32, color: [u8; 4]) {
        let index = (y as usize * frame.width as usize + x as usize) * 4;
        frame.pixels[index..index + 4].copy_from_slice(&color);
    }

    #[test]
    fn first_frame_is_changed_and_identical_frame_is_duplicate() {
        let config = ChangeConfig::default();
        let a = frame(64, 64, [10, 20, 30, 255]);
        let report = detect_changes(None, &a, &config);
        assert!(report.changed);
        assert_eq!(report.changed_ratio, 1.0);

        let identical = a.clone();
        let report = detect_changes(Some(&a), &identical, &config);
        assert!(!report.changed);
        assert_eq!(report.changed_ratio, 0.0);
        assert_eq!(report.mean_delta, 0.0);
        assert!(report.regions.is_empty());
        assert!(report.duplicate());
    }

    #[test]
    fn noise_within_tolerance_is_duplicate() {
        let config = ChangeConfig {
            pixel_tolerance: 8,
            changed_ratio_threshold: 0.002,
            grid: 8,
        };
        let a = frame(64, 64, [100, 100, 100, 255]);
        let mut b = a.clone();
        for y in 0..64 {
            for x in 0..64 {
                set_pixel(&mut b, x, y, [108, 92, 105, 255]);
            }
        }
        let report = detect_changes(Some(&a), &b, &config);
        assert!(!report.changed);
        assert_eq!(report.changed_ratio, 0.0);
    }

    #[test]
    fn localized_change_reports_regions_and_ratio() {
        let config = ChangeConfig {
            pixel_tolerance: 4,
            changed_ratio_threshold: 0.002,
            grid: 8,
        };
        let a = frame(128, 128, [0, 0, 0, 255]);
        let mut b = a.clone();
        for y in 0..16 {
            for x in 0..16 {
                set_pixel(&mut b, x, y, [255, 255, 255, 255]);
            }
        }
        let report = detect_changes(Some(&a), &b, &config);
        assert!(report.changed);
        assert_eq!(report.regions.len(), 1);
        assert_eq!(
            report.regions[0],
            Rect {
                x: 0,
                y: 0,
                width: 16,
                height: 16
            }
        );
        let expected = 256.0 / (128.0 * 128.0);
        assert!((report.changed_ratio - expected).abs() < 1e-4);
        assert!(report.mean_delta > 0.0);
    }

    #[test]
    fn regions_merge_horizontally_and_spread_across_rows() {
        let config = ChangeConfig {
            pixel_tolerance: 0,
            changed_ratio_threshold: 0.0001,
            grid: 4,
        };
        let a = frame(64, 64, [0, 0, 0, 255]);
        let mut b = a.clone();
        // Two adjacent cells in the top row become one region.
        for y in 0..16 {
            for x in 0..32 {
                set_pixel(&mut b, x, y, [255, 0, 0, 255]);
            }
        }
        // A cell in the bottom-right corner.
        for y in 48..64 {
            for x in 48..64 {
                set_pixel(&mut b, x, y, [0, 255, 0, 255]);
            }
        }
        let report = detect_changes(Some(&a), &b, &config);
        assert!(report.changed);
        assert_eq!(report.regions.len(), 2);
        assert!(report.regions.contains(&Rect {
            x: 0,
            y: 0,
            width: 32,
            height: 16
        }));
        assert!(report.regions.contains(&Rect {
            x: 48,
            y: 48,
            width: 16,
            height: 16
        }));
    }

    #[test]
    fn dimension_change_is_always_changed_and_marks_full_frame() {
        let config = ChangeConfig::default();
        let a = frame(32, 32, [0, 0, 0, 255]);
        let b = frame(64, 32, [0, 0, 0, 255]);
        let report = detect_changes(Some(&a), &b, &config);
        assert!(report.changed);
        assert_eq!(report.changed_ratio, 1.0);
        assert_eq!(
            report.regions,
            vec![Rect {
                x: 0,
                y: 0,
                width: 64,
                height: 32
            }]
        );
    }

    #[test]
    fn config_validation_rejects_invalid_values() {
        assert!(ChangeConfig::default().validate().is_ok());
        let bad = ChangeConfig {
            grid: 0,
            ..ChangeConfig::default()
        };
        assert!(bad.validate().is_err());
        let bad = ChangeConfig {
            changed_ratio_threshold: f32::NAN,
            ..ChangeConfig::default()
        };
        assert!(bad.validate().is_err());
        assert!(ChangeDetector::new(bad).is_err());
    }

    #[test]
    fn detector_tracks_previous_accepted_frame() {
        let mut detector = ChangeDetector::new(ChangeConfig::default()).unwrap();
        assert_eq!(detector.previous_signature(), None);
        let a = frame(16, 16, [1, 2, 3, 255]);
        let report = detector.update(&a);
        assert!(report.changed);
        assert_eq!(detector.previous_signature(), Some(1));
        let b = a.clone();
        let report = detector.update(&b);
        assert!(!report.changed);
    }
}
