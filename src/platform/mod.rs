//! Platform detection and window-manager integration.
//!
//! X11/XWayland gives us explicit window positioning and always-on-top hints.
//! Stock Wayland (including GNOME) does not let clients position toplevels or
//! force them above other windows, so ENAM falls back to compositor-managed
//! interactive moves and does not persist a position it cannot restore.

pub mod portal_permissions;
pub mod wayland_capture;
pub mod wayland_input;
pub mod x11;
pub mod x11_capture;
pub mod x11_input;

use gtk4::gdk;
use gtk4::gdk::prelude::*;

/// Whether the session is a Wayland session (with or without XWayland).
pub fn is_wayland_session() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
        || std::env::var("XDG_SESSION_TYPE")
            .map(|value| value == "wayland")
            .unwrap_or(false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowBackend {
    X11,
    Wayland,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlatformCapabilities {
    pub backend: WindowBackend,
    /// The application can place its toplevel at a chosen desktop position.
    pub can_position: bool,
    /// The window manager honors an always-on-top request.
    pub can_keep_above: bool,
    /// Saved window positions can be restored on the next launch.
    pub can_persist_position: bool,
}

impl PlatformCapabilities {
    pub fn detect(display: &gdk::Display) -> Self {
        match display.backend() {
            gdk::Backend::X11 => Self {
                backend: WindowBackend::X11,
                can_position: true,
                can_keep_above: true,
                can_persist_position: true,
            },
            gdk::Backend::Wayland => Self {
                backend: WindowBackend::Wayland,
                can_position: false,
                can_keep_above: false,
                can_persist_position: false,
            },
            _ => Self {
                backend: WindowBackend::Other,
                can_position: false,
                can_keep_above: false,
                can_persist_position: false,
            },
        }
    }

    /// Human-readable explanation for diagnostics and tooltips.
    pub fn summary(&self) -> &'static str {
        match self.backend {
            WindowBackend::X11 => "X11: move and always-on-top hints enabled",
            WindowBackend::Wayland => {
                "Wayland: compositor-managed move; screen position and always-on-top unavailable"
            }
            WindowBackend::Other => "Unsupported display backend: window positioning unavailable",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MonitorRect {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

impl MonitorRect {
    fn area(self) -> i64 {
        i64::from(self.width) * i64::from(self.height)
    }
}

fn monitor_rects(display: &gdk::Display) -> Vec<MonitorRect> {
    let model = display.monitors();
    let count = model.n_items();
    let mut rects = Vec::new();
    for index in 0..count {
        if let Some(monitor) = model
            .item(index)
            .and_then(|object| object.downcast::<gdk::Monitor>().ok())
        {
            let geometry = monitor.geometry();
            rects.push(MonitorRect {
                x: geometry.x(),
                y: geometry.y(),
                width: geometry.width(),
                height: geometry.height(),
            });
        }
    }
    rects
}

/// Monitor bounds `(x, y, width, height)` in desktop coordinates for
/// diagnostics and multi-monitor verification.
pub fn monitor_geometries(display: &gdk::Display) -> Vec<(i32, i32, i32, i32)> {
    monitor_rects(display)
        .into_iter()
        .map(|rect| (rect.x, rect.y, rect.width, rect.height))
        .collect()
}

/// Pure monitor-clamping logic, separated so multi-monitor edge cases can be
/// tested without a display server.
fn clamp_position_to_rects(
    rects: &[MonitorRect],
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) -> (i32, i32) {
    if rects.is_empty() {
        return (x, y);
    }

    let width = width.max(1);
    let height = height.max(1);
    let required_visible_width = width.min(64);
    let required_visible_height = height.min(32);

    let visible = rects.iter().any(|rect| {
        let overlap_x =
            (x.saturating_add(width)).min(rect.x.saturating_add(rect.width)) - x.max(rect.x);
        let overlap_y =
            (y.saturating_add(height)).min(rect.y.saturating_add(rect.height)) - y.max(rect.y);
        overlap_x >= required_visible_width && overlap_y >= required_visible_height
    });
    if visible {
        return (x, y);
    }

    let fallback = rects
        .iter()
        .max_by_key(|rect| rect.area())
        .copied()
        .unwrap_or(rects[0]);
    let max_x = fallback
        .x
        .saturating_add(fallback.width.saturating_sub(width))
        .max(fallback.x);
    let max_y = fallback
        .y
        .saturating_add(fallback.height.saturating_sub(height))
        .max(fallback.y);
    (x.clamp(fallback.x, max_x), y.clamp(fallback.y, max_y))
}

/// Keep a saved position visible on at least one monitor. If the saved point
/// lies outside every monitor (for example a disconnected display), the window
/// is placed inside the largest available monitor.
pub fn clamp_to_monitors(
    display: &gdk::Display,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) -> (i32, i32) {
    let rects = monitor_rects(display);
    clamp_position_to_rects(&rects, x, y, width, height)
}

/// Clamp a window so its full rectangle fits inside one monitor. The monitor
/// with the largest overlap against the requested rectangle wins (so an
/// expanded panel stays near the pill that opened it); if there is no overlap,
/// the largest monitor is used.
fn clamp_fully_to_rects(
    rects: &[MonitorRect],
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) -> (i32, i32) {
    if rects.is_empty() {
        return (x, y);
    }
    let width = width.max(1);
    let height = height.max(1);

    let overlap_area = |rect: &MonitorRect| -> i64 {
        let overlap_x =
            (x.saturating_add(width)).min(rect.x.saturating_add(rect.width)) - x.max(rect.x);
        let overlap_y =
            (y.saturating_add(height)).min(rect.y.saturating_add(rect.height)) - y.max(rect.y);
        if overlap_x > 0 && overlap_y > 0 {
            i64::from(overlap_x) * i64::from(overlap_y)
        } else {
            0
        }
    };

    let overlapping = rects
        .iter()
        .map(|rect| (overlap_area(rect), *rect))
        .filter(|(area, _)| *area > 0)
        .max_by_key(|(area, _)| *area)
        .map(|(_, rect)| rect);
    let target = overlapping.unwrap_or_else(|| {
        rects
            .iter()
            .max_by_key(|rect| rect.area())
            .copied()
            .unwrap_or(rects[0])
    });

    let max_x = target
        .x
        .saturating_add(target.width.saturating_sub(width))
        .max(target.x);
    let max_y = target
        .y
        .saturating_add(target.height.saturating_sub(height))
        .max(target.y);
    (x.clamp(target.x, max_x), y.clamp(target.y, max_y))
}

/// Clamp a window so its full rectangle fits inside one monitor.
pub fn clamp_fully_to_monitors(
    display: &gdk::Display,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) -> (i32, i32) {
    let rects = monitor_rects(display);
    clamp_fully_to_rects(&rects, x, y, width, height)
}

/// Default position for the Floating Pill: centered horizontally near the top
/// of the primary monitor, clamped into the available monitor work area.
fn default_position_in(
    rects: &[MonitorRect],
    primary: Option<MonitorRect>,
    width: i32,
    height: i32,
) -> (i32, i32) {
    let target = primary
        .or_else(|| rects.iter().max_by_key(|rect| rect.area()).copied())
        .or_else(|| rects.first().copied());
    let Some(rect) = target else {
        return (0, 0);
    };
    let width = width.max(1);
    let height = height.max(1);
    let vertical_margin = 24.min(rect.height.saturating_sub(height).max(0));
    let x = rect.x + rect.width.saturating_sub(width) / 2;
    let y = rect.y + vertical_margin;
    clamp_position_to_rects(rects, x, y, width, height)
}

/// Compute where the Floating Pill appears on first launch (no saved position).
/// GDK orders the monitor list with the primary monitor first.
pub fn default_pill_position(display: &gdk::Display, width: i32, height: i32) -> (i32, i32) {
    let rects = monitor_rects(display);
    let primary = display
        .monitors()
        .item(0)
        .and_then(|object| object.downcast::<gdk::Monitor>().ok())
        .map(|monitor| {
            let geometry = monitor.geometry();
            MonitorRect {
                x: geometry.x(),
                y: geometry.y(),
                width: geometry.width(),
                height: geometry.height(),
            }
        });
    default_position_in(&rects, primary, width, height)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: i32, y: i32, width: i32, height: i32) -> MonitorRect {
        MonitorRect {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn visible_position_is_left_untouched() {
        let monitors = [rect(0, 0, 1920, 1080)];
        assert_eq!(
            clamp_position_to_rects(&monitors, 400, 200, 310, 48),
            (400, 200)
        );
    }

    #[test]
    fn partially_visible_position_is_kept() {
        let monitors = [rect(0, 0, 1920, 1080)];
        // 64 px visible from the right edge and the full height.
        assert_eq!(
            clamp_position_to_rects(&monitors, 1856, 0, 310, 48),
            (1856, 0)
        );
    }

    #[test]
    fn offscreen_position_moves_into_largest_monitor() {
        let monitors = [rect(0, 0, 1280, 720), rect(1280, 0, 1920, 1080)];
        let (x, y) = clamp_position_to_rects(&monitors, 5000, -300, 310, 48);
        assert_eq!(x, 1280 + 1920 - 310);
        assert_eq!(y, 0);
    }

    #[test]
    fn disconnected_monitor_falls_back_to_remaining_monitor() {
        let monitors = [rect(0, 0, 1366, 768)];
        let (x, y) = clamp_position_to_rects(&monitors, 2200, 100, 310, 48);
        assert_eq!(x, 1366 - 310);
        assert_eq!(y, 100);
    }

    #[test]
    fn empty_monitor_list_preserves_position() {
        assert_eq!(clamp_position_to_rects(&[], 50, 60, 310, 48), (50, 60));
    }

    #[test]
    fn default_position_is_top_centered_on_primary_monitor() {
        let monitors = [rect(0, 0, 1280, 720), rect(1280, 0, 1920, 1080)];
        let primary = Some(rect(0, 0, 1280, 720));
        let (x, y) = default_position_in(&monitors, primary, 310, 48);
        assert_eq!(x, (1280 - 310) / 2);
        assert_eq!(y, 24);
    }

    #[test]
    fn default_position_falls_back_to_largest_monitor() {
        let monitors = [rect(0, 0, 800, 600), rect(800, 0, 1920, 1080)];
        let (x, y) = default_position_in(&monitors, None, 310, 48);
        assert_eq!(x, 800 + (1920 - 310) / 2);
        assert_eq!(y, 24);
    }

    #[test]
    fn default_position_survives_without_monitors() {
        assert_eq!(default_position_in(&[], None, 310, 48), (0, 0));
    }

    #[test]
    fn full_clamp_keeps_expanded_panel_inside_its_monitor() {
        let monitors = [rect(0, 0, 1920, 1080), rect(1920, 0, 1366, 768)];
        assert_eq!(
            clamp_fully_to_rects(&monitors, 1610, 32, 390, 520),
            (1530, 32)
        );
    }

    #[test]
    fn full_clamp_chooses_monitor_with_largest_overlap() {
        let monitors = [rect(0, 0, 1920, 1080), rect(1920, 0, 1366, 768)];
        // Mostly on the second monitor: keep it fully inside the second one.
        assert_eq!(
            clamp_fully_to_rects(&monitors, 1880, 300, 390, 520),
            (1920, 248)
        );
    }

    #[test]
    fn full_clamp_offscreen_panel_uses_largest_monitor() {
        let monitors = [rect(0, 0, 1366, 768), rect(1366, 0, 1920, 1080)];
        assert_eq!(
            clamp_fully_to_rects(&monitors, 5000, 5000, 390, 520),
            (1366 + 1920 - 390, 1080 - 520)
        );
    }

    #[test]
    fn full_clamp_without_monitors_preserves_position() {
        assert_eq!(clamp_fully_to_rects(&[], 300, 200, 390, 520), (300, 200));
    }
}
