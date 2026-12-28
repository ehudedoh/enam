//! Frame preprocessing: resolution handling, compression and quality control.
//!
//! Preprocessing never discards coordinate metadata: the resized frame keeps
//! the original desktop rectangle and native resolution so any image pixel can
//! be mapped back to desktop coordinates.

use std::fmt;
use std::io::Cursor;

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::ExtendedColorType;
use image::ImageEncoder;
use serde::{Deserialize, Serialize};

use super::frame::Frame;

/// Operation profile for the observation pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PreprocessMode {
    /// Lower quality and lower frequency for constrained machines.
    LowResource,
    /// Default balance between visual fidelity and bandwidth.
    #[default]
    Balanced,
    /// More visual detail when the task needs it.
    HighDetail,
}

impl PreprocessMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::LowResource => "LOW_RESOURCE",
            Self::Balanced => "BALANCED",
            Self::HighDetail => "HIGH_DETAIL",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodedImageFormat {
    Jpeg,
    Png,
}

impl EncodedImageFormat {
    pub fn mime_type(self) -> &'static str {
        match self {
            Self::Jpeg => "image/jpeg",
            Self::Png => "image/png",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Png => "png",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreprocessConfig {
    pub mode: PreprocessMode,
    /// Longest edge of the prepared image in pixels. Images are never upscaled.
    pub max_edge: u32,
    /// JPEG quality 1..=100 (PNG is lossless and ignores this value).
    pub jpeg_quality: u8,
    pub format: EncodedImageFormat,
}

impl PreprocessConfig {
    pub fn for_mode(mode: PreprocessMode) -> Self {
        match mode {
            PreprocessMode::LowResource => Self {
                mode,
                max_edge: 960,
                jpeg_quality: 50,
                format: EncodedImageFormat::Jpeg,
            },
            PreprocessMode::Balanced => Self {
                mode,
                max_edge: 1280,
                jpeg_quality: 75,
                format: EncodedImageFormat::Jpeg,
            },
            PreprocessMode::HighDetail => Self {
                mode,
                max_edge: 2560,
                jpeg_quality: 92,
                format: EncodedImageFormat::Jpeg,
            },
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.max_edge < 16 || self.max_edge > 16_384 {
            return Err("preprocess max_edge must be between 16 and 16384".to_string());
        }
        if self.jpeg_quality == 0 || self.jpeg_quality > 100 {
            return Err("JPEG quality must be between 1 and 100".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreprocessError {
    InvalidConfig(String),
    EncodeFailed(String),
}

impl fmt::Display for PreprocessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid preprocess config: {message}"),
            Self::EncodeFailed(message) => write!(f, "cannot encode frame: {message}"),
        }
    }
}

impl std::error::Error for PreprocessError {}

/// Resized frame ready for change detection and optional encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreprocessedFrame {
    pub frame: Frame,
    pub quality: u8,
    pub format: EncodedImageFormat,
}

/// Compressed image payload. The coordinate mapping remains on the
/// [`PreprocessedFrame`]'s [`Frame`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedImage {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub format: EncodedImageFormat,
    pub quality: u8,
}

impl EncodedImage {
    pub fn mime_type(&self) -> &'static str {
        self.format.mime_type()
    }
}

pub struct Preprocessor {
    config: PreprocessConfig,
}

impl Preprocessor {
    pub fn new(config: PreprocessConfig) -> Result<Self, PreprocessError> {
        config.validate().map_err(PreprocessError::InvalidConfig)?;
        Ok(Self { config })
    }

    pub fn config(&self) -> &PreprocessConfig {
        &self.config
    }

    /// Resize a captured frame according to the configured mode while
    /// preserving timestamps, sequence and desktop coordinate metadata.
    pub fn prepare(&self, frame: Frame) -> PreprocessedFrame {
        let (target_w, target_h) =
            target_dimensions(frame.width, frame.height, self.config.max_edge);
        let resized = if target_w == frame.width && target_h == frame.height {
            frame
        } else {
            let pixels =
                resize_rgba_bilinear(&frame.pixels, frame.width, frame.height, target_w, target_h);
            let metadata = frame.metadata;
            Frame::new(target_w, target_h, pixels, metadata)
                .expect("resized frame dimensions and metadata are valid")
        };
        PreprocessedFrame {
            frame: resized,
            quality: self.config.jpeg_quality,
            format: self.config.format,
        }
    }

    pub fn encode(&self, frame: &Frame) -> Result<EncodedImage, PreprocessError> {
        encode_frame(frame, self.config.format, self.config.jpeg_quality)
    }

    pub fn preprocess(
        &self,
        frame: Frame,
    ) -> Result<(PreprocessedFrame, EncodedImage), PreprocessError> {
        let prepared = self.prepare(frame);
        let encoded = self.encode(&prepared.frame)?;
        Ok((prepared, encoded))
    }
}

/// Compute target dimensions that fit inside `max_edge` without upscaling.
pub fn target_dimensions(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    let longest = width.max(height);
    if longest <= max_edge {
        return (width, height);
    }
    let scale = f64::from(max_edge) / f64::from(longest);
    let mut new_w = (f64::from(width) * scale).round().max(1.0) as u32;
    let mut new_h = (f64::from(height) * scale).round().max(1.0) as u32;
    new_w = new_w.min(max_edge);
    new_h = new_h.min(max_edge);
    (new_w, new_h)
}

/// Bilinear RGBA resize. Opaque screen content keeps full alpha.
pub fn resize_rgba_bilinear(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut dst = vec![0u8; dst_w as usize * dst_h as usize * 4];
    let sw = src_w as f64;
    let sh = src_h as f64;
    let dw = dst_w as f64;
    let dh = dst_h as f64;
    for y in 0..dst_h {
        let fy = ((f64::from(y) + 0.5) * sh / dh - 0.5).clamp(0.0, sh - 1.0);
        let y0 = fy.floor() as u32;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - f64::from(y0);
        for x in 0..dst_w {
            let fx = ((f64::from(x) + 0.5) * sw / dw - 0.5).clamp(0.0, sw - 1.0);
            let x0 = fx.floor() as u32;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - f64::from(x0);
            let idx =
                |px: u32, py: u32| -> usize { (py as usize * src_w as usize + px as usize) * 4 };
            let i00 = idx(x0, y0);
            let i10 = idx(x1, y0);
            let i01 = idx(x0, y1);
            let i11 = idx(x1, y1);
            let out = (y as usize * dst_w as usize + x as usize) * 4;
            for channel in 0..4 {
                let top =
                    f64::from(src[i00 + channel]) * (1.0 - wx) + f64::from(src[i10 + channel]) * wx;
                let bottom =
                    f64::from(src[i01 + channel]) * (1.0 - wx) + f64::from(src[i11 + channel]) * wx;
                let value = top * (1.0 - wy) + bottom * wy;
                dst[out + channel] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

fn encode_frame(
    frame: &Frame,
    format: EncodedImageFormat,
    quality: u8,
) -> Result<EncodedImage, PreprocessError> {
    let mut bytes = Vec::new();
    match format {
        EncodedImageFormat::Jpeg => {
            let mut rgb = Vec::with_capacity(frame.pixel_count() * 3);
            for chunk in frame.pixels.as_chunks::<4>().0 {
                rgb.extend_from_slice(&chunk[..3]);
            }
            let encoder = JpegEncoder::new_with_quality(Cursor::new(&mut bytes), quality);
            encoder
                .write_image(&rgb, frame.width, frame.height, ExtendedColorType::Rgb8)
                .map_err(|err| PreprocessError::EncodeFailed(err.to_string()))?;
        }
        EncodedImageFormat::Png => {
            let encoder = PngEncoder::new(Cursor::new(&mut bytes));
            encoder
                .write_image(
                    &frame.pixels,
                    frame.width,
                    frame.height,
                    ExtendedColorType::Rgba8,
                )
                .map_err(|err| PreprocessError::EncodeFailed(err.to_string()))?;
        }
    }
    Ok(EncodedImage {
        bytes,
        width: frame.width,
        height: frame.height,
        format,
        quality,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::geometry::Rect;
    use crate::vision::frame::{CaptureBackendKind, FrameMetadata};
    use std::time::Duration;

    fn test_frame(width: u32, height: u32) -> Frame {
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for y in 0..height {
            for x in 0..width {
                pixels.extend_from_slice(&[
                    (x * 7 + y * 3) as u8,
                    (x * 11) as u8,
                    (y * 13) as u8,
                    255,
                ]);
            }
        }
        Frame::new(
            width,
            height,
            pixels,
            FrameMetadata {
                sequence: 7,
                captured_at: Duration::from_millis(250),
                backend: CaptureBackendKind::X11,
                monitor_index: Some(2),
                desktop_rect: Rect {
                    x: 1920,
                    y: 0,
                    width: 1920,
                    height: 1080,
                },
                original_width: width,
                original_height: height,
            },
        )
        .unwrap()
    }

    #[test]
    fn modes_scale_dimensions_without_upscaling() {
        let low =
            Preprocessor::new(PreprocessConfig::for_mode(PreprocessMode::LowResource)).unwrap();
        let (prepared, _) = low.preprocess(test_frame(1920, 1080)).unwrap();
        assert_eq!((prepared.frame.width, prepared.frame.height), (960, 540));

        let balanced =
            Preprocessor::new(PreprocessConfig::for_mode(PreprocessMode::Balanced)).unwrap();
        let prepared = balanced.prepare(test_frame(1920, 1080));
        assert_eq!((prepared.frame.width, prepared.frame.height), (1280, 720));

        let high =
            Preprocessor::new(PreprocessConfig::for_mode(PreprocessMode::HighDetail)).unwrap();
        let prepared = high.prepare(test_frame(1920, 1080));
        assert_eq!((prepared.frame.width, prepared.frame.height), (1920, 1080));

        // Small images are never upscaled even under high detail.
        let prepared = high.prepare(test_frame(320, 200));
        assert_eq!((prepared.frame.width, prepared.frame.height), (320, 200));
    }

    #[test]
    fn portrait_and_odd_aspect_ratios_preserve_aspect() {
        assert_eq!(target_dimensions(1080, 1920, 960), (540, 960));
        assert_eq!(target_dimensions(1000, 500, 500), (500, 250));
        assert_eq!(target_dimensions(1, 100, 50), (1, 50));
        assert_eq!(target_dimensions(100, 100, 50), (50, 50));
    }

    #[test]
    fn resized_frame_preserves_metadata_and_coordinate_mapping() {
        let preprocessor =
            Preprocessor::new(PreprocessConfig::for_mode(PreprocessMode::Balanced)).unwrap();
        let original = test_frame(1920, 1080);
        let (prepared, _) = preprocessor.preprocess(original).unwrap();
        assert_eq!(prepared.frame.metadata.sequence, 7);
        assert_eq!(
            prepared.frame.metadata.captured_at,
            Duration::from_millis(250)
        );
        assert_eq!(prepared.frame.metadata.monitor_index, Some(2));
        assert_eq!(
            prepared.frame.metadata.desktop_rect,
            Rect {
                x: 1920,
                y: 0,
                width: 1920,
                height: 1080
            }
        );
        assert_eq!(prepared.frame.metadata.original_width, 1920);
        assert_eq!(prepared.frame.metadata.original_height, 1080);

        // Top-left and bottom-right of a secondary monitor map correctly.
        assert_eq!(
            prepared.frame.map_pixel_to_desktop(0, 0).unwrap(),
            crate::control::geometry::Point { x: 1920, y: 0 }
        );
        assert_eq!(
            prepared.frame.map_pixel_to_desktop(1279, 719).unwrap(),
            crate::control::geometry::Point { x: 3839, y: 1079 }
        );
    }

    #[test]
    fn bilinear_resize_keeps_solid_color() {
        let src = [12, 34, 56, 255].repeat(4 * 4);
        let dst = resize_rgba_bilinear(&src, 4, 4, 2, 2);
        assert_eq!(dst, [12, 34, 56, 255].repeat(2 * 2));
    }

    #[test]
    fn jpeg_encoding_respects_quality_and_magic_bytes() {
        let frame = test_frame(256, 144);
        let low_cfg = PreprocessConfig {
            mode: PreprocessMode::LowResource,
            max_edge: 256,
            jpeg_quality: 30,
            format: EncodedImageFormat::Jpeg,
        };
        let high_cfg = PreprocessConfig {
            jpeg_quality: 95,
            ..low_cfg.clone()
        };
        let low = Preprocessor::new(low_cfg).unwrap().encode(&frame).unwrap();
        let high = Preprocessor::new(high_cfg).unwrap().encode(&frame).unwrap();
        assert_eq!(&low.bytes[..2], &[0xFF, 0xD8]);
        assert_eq!(&high.bytes[..2], &[0xFF, 0xD8]);
        assert_eq!(low.mime_type(), "image/jpeg");
        assert_eq!(low.quality, 30);
        assert!(high.bytes.len() > low.bytes.len());
    }

    #[test]
    fn png_encoding_is_lossless_and_has_png_signature() {
        let frame = test_frame(32, 32);
        let cfg = PreprocessConfig {
            mode: PreprocessMode::HighDetail,
            max_edge: 64,
            jpeg_quality: 80,
            format: EncodedImageFormat::Png,
        };
        let encoded = Preprocessor::new(cfg).unwrap().encode(&frame).unwrap();
        assert_eq!(&encoded.bytes[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(encoded.mime_type(), "image/png");
    }

    #[test]
    fn invalid_configs_are_rejected() {
        let mut cfg = PreprocessConfig::for_mode(PreprocessMode::Balanced);
        cfg.jpeg_quality = 0;
        assert!(Preprocessor::new(cfg).is_err());
        let mut cfg = PreprocessConfig::for_mode(PreprocessMode::Balanced);
        cfg.max_edge = 8;
        assert!(Preprocessor::new(cfg).is_err());
    }
}
