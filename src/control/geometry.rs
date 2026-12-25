//! Screen geometry and coordinate conversion for desktop actions.
//!
//! Model-produced coordinates are never trusted blindly. They are mapped from
//! monitor-local, normalized or image coordinates into desktop pixels and
//! validated against the live monitor layout before input is generated.

use std::fmt;

use super::action::DesktopAction;

/// Screen rectangle in desktop pixels. The right and bottom edges are
/// exclusive when testing whether a point is inside.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Rect {
    pub fn right(self) -> i64 {
        i64::from(self.x) + i64::from(self.width)
    }

    pub fn bottom(self) -> i64 {
        i64::from(self.y) + i64::from(self.height)
    }

    pub fn contains(self, point: Point) -> bool {
        if self.width <= 0 || self.height <= 0 {
            return false;
        }
        let px = i64::from(point.x);
        let py = i64::from(point.y);
        px >= i64::from(self.x)
            && py >= i64::from(self.y)
            && px < self.right()
            && py < self.bottom()
    }

    fn is_valid(self) -> bool {
        self.width > 0
            && self.height > 0
            && i64::from(self.x) + i64::from(self.width) <= i64::from(i32::MAX)
            && i64::from(self.y) + i64::from(self.height) <= i64::from(i32::MAX)
    }
}

/// Absolute desktop point in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

/// Coordinate conversion failures. Every failure prevents action execution.
#[derive(Debug, Clone, PartialEq)]
pub enum GeometryError {
    NoMonitors,
    InvalidMonitor {
        index: usize,
    },
    InvalidPrimary {
        primary: usize,
        monitors: usize,
    },
    InvalidScaleFactor(i32),
    OutsideDesktop {
        x: i32,
        y: i32,
    },
    MonitorOutOfBounds {
        monitor: usize,
        x: i32,
        y: i32,
    },
    NonFinite,
    NormalizedOutOfRange {
        x: f64,
        y: f64,
    },
    InvalidImageSize {
        width: u32,
        height: u32,
    },
    ImagePointOutOfBounds {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoMonitors => write!(f, "no monitors are available for coordinate mapping"),
            Self::InvalidMonitor { index } => write!(f, "monitor {index} has invalid bounds"),
            Self::InvalidPrimary { primary, monitors } => write!(
                f,
                "primary monitor index {primary} is out of range (0..{monitors})"
            ),
            Self::InvalidScaleFactor(scale) => {
                write!(f, "invalid display scale factor {scale}")
            }
            Self::OutsideDesktop { x, y } => {
                write!(f, "point ({x}, {y}) is outside every monitor")
            }
            Self::MonitorOutOfBounds { monitor, x, y } => {
                write!(f, "point ({x}, {y}) is outside monitor {monitor}")
            }
            Self::NonFinite => write!(f, "coordinate is not a finite number"),
            Self::NormalizedOutOfRange { x, y } => {
                write!(f, "normalized point ({x}, {y}) is outside 0..=1")
            }
            Self::InvalidImageSize { width, height } => {
                write!(f, "image size {width}x{height} is invalid")
            }
            Self::ImagePointOutOfBounds {
                x,
                y,
                width,
                height,
            } => write!(f, "image point ({x}, {y}) is outside {width}x{height}"),
        }
    }
}

impl std::error::Error for GeometryError {}

/// Monitor layout in desktop pixels, used to validate and convert action
/// coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenGeometry {
    monitors: Vec<Rect>,
    primary: usize,
}

impl ScreenGeometry {
    pub fn new(monitors: Vec<Rect>, primary: usize) -> Result<Self, GeometryError> {
        if monitors.is_empty() {
            return Err(GeometryError::NoMonitors);
        }
        for (index, monitor) in monitors.iter().enumerate() {
            if !monitor.is_valid() {
                return Err(GeometryError::InvalidMonitor { index });
            }
        }
        if primary >= monitors.len() {
            return Err(GeometryError::InvalidPrimary {
                primary,
                monitors: monitors.len(),
            });
        }
        Ok(Self { monitors, primary })
    }

    /// Build physical monitor geometry from logical rectangles reported by
    /// GTK/GDK and an integer display scale factor.
    pub fn from_logical(
        monitors: &[Rect],
        scale_factor: i32,
        primary: usize,
    ) -> Result<Self, GeometryError> {
        if scale_factor < 1 {
            return Err(GeometryError::InvalidScaleFactor(scale_factor));
        }
        let mut scaled = Vec::with_capacity(monitors.len());
        for (index, monitor) in monitors.iter().enumerate() {
            let scale = i64::from(scale_factor);
            let scaled_rect = (|| {
                let x = i64::from(monitor.x).checked_mul(scale)?;
                let y = i64::from(monitor.y).checked_mul(scale)?;
                let width = i64::from(monitor.width).checked_mul(scale)?;
                let height = i64::from(monitor.height).checked_mul(scale)?;
                Some(Rect {
                    x: i32::try_from(x).ok()?,
                    y: i32::try_from(y).ok()?,
                    width: i32::try_from(width).ok()?,
                    height: i32::try_from(height).ok()?,
                })
            })();
            let Some(scaled_rect) = scaled_rect else {
                return Err(GeometryError::InvalidMonitor { index });
            };
            scaled.push(scaled_rect);
        }
        Self::new(scaled, primary)
    }

    pub fn monitors(&self) -> &[Rect] {
        &self.monitors
    }

    pub fn primary(&self) -> Rect {
        self.monitors[self.primary]
    }

    pub fn primary_index(&self) -> usize {
        self.primary
    }

    pub fn monitor(&self, index: usize) -> Result<Rect, GeometryError> {
        self.monitors
            .get(index)
            .copied()
            .ok_or(GeometryError::InvalidMonitor { index })
    }

    pub fn monitor_at(&self, point: Point) -> Option<usize> {
        self.monitors
            .iter()
            .position(|monitor| monitor.contains(point))
    }

    /// Check that a desktop point lies on at least one monitor.
    pub fn validate(&self, point: Point) -> Result<(), GeometryError> {
        if self.monitor_at(point).is_some() {
            Ok(())
        } else {
            Err(GeometryError::OutsideDesktop {
                x: point.x,
                y: point.y,
            })
        }
    }

    /// Convert a pixel offset inside one monitor to desktop coordinates.
    pub fn map_monitor_point(
        &self,
        monitor_index: usize,
        local: Point,
    ) -> Result<Point, GeometryError> {
        let monitor = self.monitor(monitor_index)?;
        let valid_local = local.x >= 0
            && local.y >= 0
            && i64::from(local.x) < i64::from(monitor.width)
            && i64::from(local.y) < i64::from(monitor.height);
        if !valid_local {
            return Err(GeometryError::MonitorOutOfBounds {
                monitor: monitor_index,
                x: local.x,
                y: local.y,
            });
        }
        Ok(Point {
            x: monitor.x + local.x,
            y: monitor.y + local.y,
        })
    }

    /// Map a normalized point in `0.0..=1.0` on a monitor to the nearest
    /// desktop pixel, inclusive of the monitor's last row/column.
    pub fn map_normalized_point(
        &self,
        monitor_index: usize,
        normalized_x: f64,
        normalized_y: f64,
    ) -> Result<Point, GeometryError> {
        if !normalized_x.is_finite() || !normalized_y.is_finite() {
            return Err(GeometryError::NonFinite);
        }
        if !(0.0..=1.0).contains(&normalized_x) || !(0.0..=1.0).contains(&normalized_y) {
            return Err(GeometryError::NormalizedOutOfRange {
                x: normalized_x,
                y: normalized_y,
            });
        }
        let monitor = self.monitor(monitor_index)?;
        let local_x = (normalized_x * f64::from(monitor.width - 1)).round() as i32;
        let local_y = (normalized_y * f64::from(monitor.height - 1)).round() as i32;
        self.map_monitor_point(
            monitor_index,
            Point {
                x: local_x,
                y: local_y,
            },
        )
    }

    /// Map a pixel in a captured image of a monitor to desktop pixels. The
    /// image is stretched proportionally over the monitor, so scaled captures
    /// map correctly as well as native-resolution captures.
    pub fn map_image_point(
        &self,
        monitor_index: usize,
        image_width: u32,
        image_height: u32,
        pixel_x: u32,
        pixel_y: u32,
    ) -> Result<Point, GeometryError> {
        if image_width == 0 || image_height == 0 {
            return Err(GeometryError::InvalidImageSize {
                width: image_width,
                height: image_height,
            });
        }
        if pixel_x >= image_width || pixel_y >= image_height {
            return Err(GeometryError::ImagePointOutOfBounds {
                x: pixel_x,
                y: pixel_y,
                width: image_width,
                height: image_height,
            });
        }
        let nx = if image_width == 1 {
            0.0
        } else {
            f64::from(pixel_x) / f64::from(image_width - 1)
        };
        let ny = if image_height == 1 {
            0.0
        } else {
            f64::from(pixel_y) / f64::from(image_height - 1)
        };
        self.map_normalized_point(monitor_index, nx, ny)
    }

    /// Validate desktop coordinates referenced by an action.
    pub fn validate_action(&self, action: &DesktopAction) -> Result<(), GeometryError> {
        match action {
            DesktopAction::PointerMove { x, y } | DesktopAction::PointerClick { x, y, .. } => {
                self.validate(Point { x: *x, y: *y })
            }
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::action::{ClickCount, MouseButton};

    fn rect(x: i32, y: i32, width: i32, height: i32) -> Rect {
        Rect {
            x,
            y,
            width,
            height,
        }
    }

    fn dual_monitor() -> ScreenGeometry {
        ScreenGeometry::new(vec![rect(0, 0, 1920, 1080), rect(1920, 0, 1366, 768)], 0).unwrap()
    }

    #[test]
    fn contains_uses_half_open_bounds() {
        let monitor = rect(100, 50, 300, 200);
        assert!(monitor.contains(Point { x: 100, y: 50 }));
        assert!(monitor.contains(Point { x: 399, y: 249 }));
        assert!(!monitor.contains(Point { x: 400, y: 249 }));
        assert!(!monitor.contains(Point { x: 100, y: 250 }));
        assert!(!monitor.contains(Point { x: 99, y: 50 }));
    }

    #[test]
    fn geometry_rejects_empty_or_invalid_layouts() {
        assert_eq!(
            ScreenGeometry::new(vec![], 0),
            Err(GeometryError::NoMonitors)
        );
        assert_eq!(
            ScreenGeometry::new(vec![rect(0, 0, 0, 100)], 0),
            Err(GeometryError::InvalidMonitor { index: 0 })
        );
        assert_eq!(
            ScreenGeometry::new(vec![rect(0, 0, 100, 100)], 1),
            Err(GeometryError::InvalidPrimary {
                primary: 1,
                monitors: 1
            })
        );
    }

    #[test]
    fn logical_monitors_scale_to_physical_pixels() {
        let geometry = ScreenGeometry::from_logical(&[rect(0, 0, 960, 540)], 2, 0).unwrap();
        assert_eq!(geometry.primary(), rect(0, 0, 1920, 1080));
        assert_eq!(
            ScreenGeometry::from_logical(&[rect(0, 0, 960, 540)], 0, 0),
            Err(GeometryError::InvalidScaleFactor(0))
        );
    }

    #[test]
    fn validates_points_across_offset_monitors() {
        let geometry = dual_monitor();
        assert_eq!(geometry.monitor_at(Point { x: 10, y: 10 }), Some(0));
        assert_eq!(geometry.monitor_at(Point { x: 1920, y: 10 }), Some(1));
        assert_eq!(geometry.validate(Point { x: 1919, y: 1079 }), Ok(()));
        assert_eq!(geometry.validate(Point { x: 3285, y: 767 }), Ok(()));
        assert_eq!(
            geometry.validate(Point { x: 3286, y: 10 }),
            Err(GeometryError::OutsideDesktop { x: 3286, y: 10 })
        );
        assert_eq!(
            geometry.validate(Point { x: -1, y: 10 }),
            Err(GeometryError::OutsideDesktop { x: -1, y: 10 })
        );
        assert_eq!(
            geometry.validate(Point { x: 2500, y: 900 }),
            Err(GeometryError::OutsideDesktop { x: 2500, y: 900 })
        );
    }

    #[test]
    fn monitor_local_points_become_desktop_points() {
        let geometry = dual_monitor();
        assert_eq!(
            geometry.map_monitor_point(1, Point { x: 0, y: 0 }),
            Ok(Point { x: 1920, y: 0 })
        );
        assert_eq!(
            geometry.map_monitor_point(1, Point { x: 1365, y: 767 }),
            Ok(Point { x: 3285, y: 767 })
        );
        assert_eq!(
            geometry.map_monitor_point(1, Point { x: 1366, y: 0 }),
            Err(GeometryError::MonitorOutOfBounds {
                monitor: 1,
                x: 1366,
                y: 0
            })
        );
        assert_eq!(
            geometry.map_monitor_point(2, Point { x: 0, y: 0 }),
            Err(GeometryError::InvalidMonitor { index: 2 })
        );
    }

    #[test]
    fn normalized_coordinates_map_inclusively() {
        let geometry = dual_monitor();
        assert_eq!(
            geometry.map_normalized_point(0, 0.0, 0.0),
            Ok(Point { x: 0, y: 0 })
        );
        assert_eq!(
            geometry.map_normalized_point(1, 1.0, 1.0),
            Ok(Point { x: 3285, y: 767 })
        );
        assert_eq!(
            geometry.map_normalized_point(0, 0.5, 0.5),
            Ok(Point { x: 960, y: 540 })
        );
        assert!(matches!(
            geometry.map_normalized_point(0, 1.1, 0.5),
            Err(GeometryError::NormalizedOutOfRange { .. })
        ));
        assert_eq!(
            geometry.map_normalized_point(0, f64::NAN, 0.5),
            Err(GeometryError::NonFinite)
        );
    }

    #[test]
    fn image_pixels_map_proportionally_to_desktop() {
        let geometry = dual_monitor();
        // Half-resolution capture of the second monitor.
        assert_eq!(
            geometry.map_image_point(1, 683, 384, 0, 0),
            Ok(Point { x: 1920, y: 0 })
        );
        assert_eq!(
            geometry.map_image_point(1, 683, 384, 682, 383),
            Ok(Point { x: 3285, y: 767 })
        );
        assert!(matches!(
            geometry.map_image_point(0, 1920, 1080, 1920, 0),
            Err(GeometryError::ImagePointOutOfBounds { .. })
        ));
        assert!(matches!(
            geometry.map_image_point(0, 0, 1080, 0, 0),
            Err(GeometryError::InvalidImageSize { .. })
        ));
    }

    #[test]
    fn validates_pointer_actions_before_execution() {
        let geometry = dual_monitor();
        let valid = DesktopAction::PointerClick {
            x: 2000,
            y: 300,
            button: MouseButton::Left,
            count: ClickCount::Single,
        };
        assert_eq!(geometry.validate_action(&valid), Ok(()));
        let invalid = DesktopAction::PointerMove { x: 5000, y: 300 };
        assert_eq!(
            geometry.validate_action(&invalid),
            Err(GeometryError::OutsideDesktop { x: 5000, y: 300 })
        );
        let relative = DesktopAction::PointerMoveRelative { dx: 100, dy: -20 };
        assert_eq!(geometry.validate_action(&relative), Ok(()));
    }
}
