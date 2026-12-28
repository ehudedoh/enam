//! Captured frame representation with preserved desktop coordinate metadata.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use crate::control::geometry::{Point, Rect};

pub const RGBA_BYTES_PER_PIXEL: usize = 4;
/// Reject absurd dimensions early instead of attempting a multi-gigabyte
/// allocation on malformed backend data.
pub const MAX_FRAME_PIXELS: u64 = 100_000_000;

/// Screen capture backend that produced a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureBackendKind {
    X11,
    WaylandPortal,
}

impl CaptureBackendKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::X11 => "X11",
            Self::WaylandPortal => "Wayland ScreenCast portal (PipeWire)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameFormat {
    Rgba8,
}

impl FrameFormat {
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8 => RGBA_BYTES_PER_PIXEL,
        }
    }

    pub fn mime_type(self) -> &'static str {
        match self {
            Self::Rgba8 => "image/rgba8",
        }
    }
}

/// Errors produced when constructing or remapping a frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError {
    EmptyDimensions {
        width: u32,
        height: u32,
    },
    DimensionsTooLarge {
        width: u32,
        height: u32,
    },
    InvalidDesktopRect {
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    },
    PixelLengthMismatch {
        expected: usize,
        actual: usize,
    },
    PointOutOfBounds {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    InvalidCrop {
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    },
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyDimensions { width, height } => {
                write!(f, "frame dimensions {width}x{height} are empty")
            }
            Self::DimensionsTooLarge { width, height } => {
                write!(f, "frame dimensions {width}x{height} are too large")
            }
            Self::InvalidDesktopRect {
                x,
                y,
                width,
                height,
            } => write!(
                f,
                "invalid desktop rectangle {width}x{height}+{x}+{y} for captured frame"
            ),
            Self::PixelLengthMismatch { expected, actual } => write!(
                f,
                "frame pixel buffer has {actual} bytes, expected {expected}"
            ),
            Self::PointOutOfBounds {
                x,
                y,
                width,
                height,
            } => write!(
                f,
                "image point ({x}, {y}) is outside frame {width}x{height}"
            ),
            Self::InvalidCrop {
                x,
                y,
                width,
                height,
            } => write!(f, "invalid crop {width}x{height}+{x}+{y} inside frame"),
        }
    }
}

impl std::error::Error for FrameError {}

/// Metadata carried through preprocessing so model coordinates can always be
/// mapped back to absolute desktop pixels, even after resizing or cropping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameMetadata {
    /// Monotonic capture sequence number starting at 1.
    pub sequence: u64,
    /// Monotonic timestamp relative to the start of the observation session.
    pub captured_at: Duration,
    pub backend: CaptureBackendKind,
    /// Monitor index when the frame covers a single monitor; `None` means the
    /// frame covers the whole desktop virtual screen.
    pub monitor_index: Option<usize>,
    /// Desktop region covered by the full captured image.
    pub desktop_rect: Rect,
    /// Native captured resolution before preprocessing.
    pub original_width: u32,
    pub original_height: u32,
}

/// A tightly packed RGBA8 frame plus coordinate metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub format: FrameFormat,
    pub pixels: Vec<u8>,
    pub metadata: FrameMetadata,
}

impl Frame {
    pub fn new(
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        metadata: FrameMetadata,
    ) -> Result<Self, FrameError> {
        let format = FrameFormat::Rgba8;
        validate_dimensions(width, height)?;
        validate_desktop_rect(metadata.desktop_rect)?;
        let expected = expected_len(width, height, format)?;
        if pixels.len() != expected {
            return Err(FrameError::PixelLengthMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            format,
            pixels,
            metadata,
        })
    }

    pub fn stride(&self) -> usize {
        self.width as usize * self.format.bytes_per_pixel()
    }

    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    pub fn byte_len(&self) -> usize {
        self.pixels.len()
    }

    /// RGBA value of one image pixel.
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let index = (y as usize * self.width as usize + x as usize) * RGBA_BYTES_PER_PIXEL;
        let px = &self.pixels[index..index + RGBA_BYTES_PER_PIXEL];
        Some([px[0], px[1], px[2], px[3]])
    }

    /// Map a processed-image pixel back to an absolute desktop point using the
    /// preserved source rectangle, matching [`crate::control::geometry::ScreenGeometry::map_image_point`].
    pub fn map_pixel_to_desktop(&self, x: u32, y: u32) -> Result<Point, FrameError> {
        if x >= self.width || y >= self.height {
            return Err(FrameError::PointOutOfBounds {
                x,
                y,
                width: self.width,
                height: self.height,
            });
        }
        let nx = if self.width == 1 {
            0.0
        } else {
            f64::from(x) / f64::from(self.width - 1)
        };
        let ny = if self.height == 1 {
            0.0
        } else {
            f64::from(y) / f64::from(self.height - 1)
        };
        let rect = self.metadata.desktop_rect;
        let local_x = (nx * f64::from(rect.width - 1)).round() as i32;
        let local_y = (ny * f64::from(rect.height - 1)).round() as i32;
        Ok(Point {
            x: rect.x + local_x,
            y: rect.y + local_y,
        })
    }

    /// Map an image-space rectangle to the corresponding desktop rectangle.
    pub fn map_image_rect_to_desktop(&self, rect: Rect) -> Result<Rect, FrameError> {
        let width = self.width as i64;
        let height = self.height as i64;
        let x = i64::from(rect.x);
        let y = i64::from(rect.y);
        if x < 0 || y < 0 || rect.width <= 0 || rect.height <= 0 {
            return Err(FrameError::InvalidCrop {
                x: rect.x,
                y: rect.y,
                width: rect.width,
                height: rect.height,
            });
        }
        let x2 = x + i64::from(rect.width);
        let y2 = y + i64::from(rect.height);
        if x2 > width || y2 > height {
            return Err(FrameError::InvalidCrop {
                x: rect.x,
                y: rect.y,
                width: rect.width,
                height: rect.height,
            });
        }
        let top_left = self.map_pixel_to_desktop(rect.x as u32, rect.y as u32)?;
        let bottom_right = self.map_pixel_to_desktop(
            (rect.x + rect.width - 1) as u32,
            (rect.y + rect.height - 1) as u32,
        )?;
        Ok(Rect {
            x: top_left.x,
            y: top_left.y,
            width: bottom_right.x - top_left.x + 1,
            height: bottom_right.y - top_left.y + 1,
        })
    }

    /// Extract a sub-frame while preserving coordinate metadata for the crop.
    pub fn crop(&self, rect: Rect) -> Result<Frame, FrameError> {
        let width = self.width as i64;
        let height = self.height as i64;
        let x = i64::from(rect.x);
        let y = i64::from(rect.y);
        if x < 0
            || y < 0
            || rect.width <= 0
            || rect.height <= 0
            || x + i64::from(rect.width) > width
            || y + i64::from(rect.height) > height
        {
            return Err(FrameError::InvalidCrop {
                x: rect.x,
                y: rect.y,
                width: rect.width,
                height: rect.height,
            });
        }
        let desktop_rect = self.map_image_rect_to_desktop(rect)?;
        let mut pixels = Vec::with_capacity(rect.width as usize * rect.height as usize * 4);
        for row in 0..rect.height {
            let start = ((y + i64::from(row)) as usize * self.width as usize + x as usize)
                * RGBA_BYTES_PER_PIXEL;
            let end = start + rect.width as usize * RGBA_BYTES_PER_PIXEL;
            pixels.extend_from_slice(&self.pixels[start..end]);
        }
        let mut metadata = self.metadata.clone();
        metadata.desktop_rect = desktop_rect;
        Frame::new(rect.width as u32, rect.height as u32, pixels, metadata)
    }

    pub fn shared(self) -> Arc<Frame> {
        Arc::new(self)
    }
}

fn validate_dimensions(width: u32, height: u32) -> Result<(), FrameError> {
    if width == 0 || height == 0 {
        return Err(FrameError::EmptyDimensions { width, height });
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_FRAME_PIXELS {
        return Err(FrameError::DimensionsTooLarge { width, height });
    }
    Ok(())
}

fn validate_desktop_rect(rect: Rect) -> Result<(), FrameError> {
    if rect.width <= 0 || rect.height <= 0 {
        return Err(FrameError::InvalidDesktopRect {
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
        });
    }
    if i64::from(rect.x) + i64::from(rect.width) > i64::from(i32::MAX)
        || i64::from(rect.y) + i64::from(rect.height) > i64::from(i32::MAX)
    {
        return Err(FrameError::InvalidDesktopRect {
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
        });
    }
    Ok(())
}

fn expected_len(width: u32, height: u32, format: FrameFormat) -> Result<usize, FrameError> {
    let bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|v| v.checked_mul(format.bytes_per_pixel() as u64))
        .ok_or(FrameError::DimensionsTooLarge { width, height })?;
    usize::try_from(bytes).map_err(|_| FrameError::DimensionsTooLarge { width, height })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata(desktop_rect: Rect) -> FrameMetadata {
        FrameMetadata {
            sequence: 1,
            captured_at: Duration::from_millis(100),
            backend: CaptureBackendKind::X11,
            monitor_index: Some(0),
            desktop_rect,
            original_width: 1920,
            original_height: 1080,
        }
    }

    fn solid_frame(width: u32, height: u32, color: [u8; 4]) -> Frame {
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for _ in 0..width * height {
            pixels.extend_from_slice(&color);
        }
        Frame::new(
            width,
            height,
            pixels,
            metadata(Rect {
                x: 100,
                y: 50,
                width: 1920,
                height: 1080,
            }),
        )
        .unwrap()
    }

    #[test]
    fn validates_dimensions_and_buffer_length() {
        assert!(matches!(
            Frame::new(
                0,
                10,
                vec![],
                metadata(Rect {
                    x: 0,
                    y: 0,
                    width: 10,
                    height: 10
                })
            ),
            Err(FrameError::EmptyDimensions { .. })
        ));
        assert!(matches!(
            Frame::new(
                2,
                2,
                vec![0; 15],
                metadata(Rect {
                    x: 0,
                    y: 0,
                    width: 10,
                    height: 10
                })
            ),
            Err(FrameError::PixelLengthMismatch {
                expected: 16,
                actual: 15
            })
        ));
        assert!(matches!(
            Frame::new(
                2,
                2,
                vec![0; 16],
                metadata(Rect {
                    x: 0,
                    y: 0,
                    width: 0,
                    height: 10
                })
            ),
            Err(FrameError::InvalidDesktopRect { .. })
        ));
    }

    #[test]
    fn pixels_and_mapping_use_preserved_metadata() {
        let frame = solid_frame(4, 2, [1, 2, 3, 255]);
        assert_eq!(frame.pixel(0, 0), Some([1, 2, 3, 255]));
        assert_eq!(frame.pixel(3, 1), Some([1, 2, 3, 255]));
        assert_eq!(frame.pixel(4, 0), None);
        assert_eq!(frame.stride(), 16);

        // First and last image pixels map to the source monitor corners.
        assert_eq!(
            frame.map_pixel_to_desktop(0, 0).unwrap(),
            Point { x: 100, y: 50 }
        );
        assert_eq!(
            frame.map_pixel_to_desktop(3, 1).unwrap(),
            Point { x: 2019, y: 1129 }
        );
        assert!(frame.map_pixel_to_desktop(4, 0).is_err());
    }

    #[test]
    fn crop_preserves_coordinate_mapping_and_pixels() {
        let mut pixels = Vec::new();
        for y in 0..4u8 {
            for x in 0..4u8 {
                pixels.extend_from_slice(&[x, y, 7, 255]);
            }
        }
        let frame = Frame::new(
            4,
            4,
            pixels,
            metadata(Rect {
                x: 10,
                y: 20,
                width: 40,
                height: 40,
            }),
        )
        .unwrap();
        let cropped = frame
            .crop(Rect {
                x: 1,
                y: 2,
                width: 2,
                height: 2,
            })
            .unwrap();
        assert_eq!((cropped.width, cropped.height), (2, 2));
        assert_eq!(cropped.pixel(0, 0), Some([1, 2, 7, 255]));
        assert_eq!(cropped.pixel(1, 1), Some([2, 3, 7, 255]));
        assert_eq!(cropped.metadata.desktop_rect.x, 23);
        assert_eq!(cropped.metadata.desktop_rect.y, 46);
        assert_eq!(cropped.metadata.desktop_rect.width, 14);
        assert_eq!(cropped.metadata.desktop_rect.height, 14);
        assert_eq!(
            cropped.map_pixel_to_desktop(0, 0).unwrap(),
            Point { x: 23, y: 46 }
        );
        assert_eq!(
            cropped.map_pixel_to_desktop(1, 1).unwrap(),
            Point { x: 36, y: 59 }
        );
        assert!(frame
            .crop(Rect {
                x: 3,
                y: 0,
                width: 2,
                height: 1
            })
            .is_err());
    }
}
