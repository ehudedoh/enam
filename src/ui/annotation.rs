//! Temporary click-through screen annotation overlay.
//!
//! Annotations are drawn in real desktop coordinates on transparent native
//! windows covering each monitor. The overlay never accepts pointer input,
//! removes itself after a bounded timeout, and is replaced or cleared whenever
//! the engine sends a new annotation update.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

use gtk4 as gtk;
use gtk4::cairo;
use gtk4::prelude::*;
use gtk4::{gdk, glib};

use crate::app::events::ScreenAnnotation;
use crate::platform::x11;
use crate::platform::{self, WindowBackend};

const ANNOTATION_COLOR: (f64, f64, f64) = (0.98, 0.75, 0.14);
const LABEL_BACKGROUND: (f64, f64, f64, f64) = (0.08, 0.10, 0.14, 0.88);

struct OverlayInner {
    windows: Vec<gtk::Window>,
    source: Option<glib::SourceId>,
}

/// Owns currently visible annotation windows for the main GTK loop.
pub struct AnnotationOverlay {
    inner: Rc<RefCell<OverlayInner>>,
}

impl Default for AnnotationOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl AnnotationOverlay {
    pub fn new() -> Self {
        Self {
            inner: Rc::new(RefCell::new(OverlayInner {
                windows: Vec::new(),
                source: None,
            })),
        }
    }

    /// Show annotations using one transparent overlay per monitor, or clear
    /// the overlay when the list is empty.
    pub fn show(
        &self,
        parent: &gtk::ApplicationWindow,
        annotations: &[ScreenAnnotation],
        duration_ms: u64,
    ) {
        self.clear();
        if annotations.is_empty() {
            return;
        }
        let Some(display) = gdk::Display::default() else {
            return;
        };
        let monitor_model = display.monitors();
        let count = monitor_model.n_items();
        let mut windows = Vec::new();
        for index in 0..count {
            let Some(monitor) = monitor_model
                .item(index)
                .and_then(|object| object.downcast::<gdk::Monitor>().ok())
            else {
                continue;
            };
            let geometry = monitor.geometry();
            let origin_x = geometry.x();
            let origin_y = geometry.y();
            let width = geometry.width().max(1);
            let height = geometry.height().max(1);
            let drawn = annotations.to_vec();
            let drawing = gtk::DrawingArea::new();
            drawing.set_can_target(false);
            drawing.set_can_focus(false);
            drawing.set_content_width(width);
            drawing.set_content_height(height);
            drawing.set_draw_func(move |_, context, _width, _height| {
                draw_annotations(context, origin_x, origin_y, &drawn);
            });

            let window = gtk::Window::new();
            if let Some(application) = parent.application() {
                window.set_application(Some(&application));
            }
            window.set_decorated(false);
            window.set_resizable(false);
            window.set_can_focus(false);
            window.set_focusable(false);
            window.set_can_target(false);
            window.set_css_classes(&["annotation-overlay"]);
            window.set_child(Some(&drawing));
            window.set_default_size(width, height);

            let capabilities = platform::PlatformCapabilities::detect(&display);
            window.connect_realize(move |window| {
                // Empty input region: clicks, drags and keyboard focus pass
                // straight through to the application below.
                window.surface().set_input_region(&cairo::Region::create());
                if capabilities.backend == WindowBackend::X11 {
                    x11::move_window(window, origin_x, origin_y);
                }
            });

            window.present();
            if capabilities.backend == WindowBackend::Wayland {
                window.fullscreen_on_monitor(&monitor);
            }
            windows.push(window);
        }
        let inner = Rc::clone(&self.inner);
        let source =
            glib::timeout_add_local_once(Duration::from_millis(duration_ms.max(1)), move || {
                let mut state = inner.borrow_mut();
                for window in state.windows.drain(..) {
                    window.close();
                }
                state.source = None;
            });
        let mut state = self.inner.borrow_mut();
        state.windows = windows;
        state.source = Some(source);
    }

    /// Remove all annotation windows and cancel the expiry timer.
    pub fn clear(&self) {
        let mut state = self.inner.borrow_mut();
        if let Some(source) = state.source.take() {
            source.remove();
        }
        for window in state.windows.drain(..) {
            window.close();
        }
    }
}

impl Drop for AnnotationOverlay {
    fn drop(&mut self) {
        self.clear();
    }
}

fn draw_annotations(
    context: &cairo::Context,
    origin_x: i32,
    origin_y: i32,
    annotations: &[ScreenAnnotation],
) {
    let ox = f64::from(origin_x);
    let oy = f64::from(origin_y);
    for annotation in annotations {
        context.save().ok();
        draw_annotation(context, ox, oy, annotation);
        context.restore().ok();
    }
}

fn set_stroke(context: &cairo::Context, width: f64) {
    context.set_source_rgba(
        ANNOTATION_COLOR.0,
        ANNOTATION_COLOR.1,
        ANNOTATION_COLOR.2,
        0.96,
    );
    context.set_line_width(width);
    context.set_line_cap(cairo::LineCap::Round);
    context.set_line_join(cairo::LineJoin::Round);
}

fn draw_annotation(context: &cairo::Context, ox: f64, oy: f64, annotation: &ScreenAnnotation) {
    match annotation {
        ScreenAnnotation::Circle {
            x,
            y,
            radius,
            label,
        } => {
            let cx = f64::from(*x) - ox;
            let cy = f64::from(*y) - oy;
            let r = f64::from(*radius);
            context.set_source_rgba(
                ANNOTATION_COLOR.0,
                ANNOTATION_COLOR.1,
                ANNOTATION_COLOR.2,
                0.16,
            );
            context.arc(cx, cy, r, 0.0, std::f64::consts::TAU);
            context.fill_preserve().ok();
            set_stroke(context, 4.0);
            let _ = context.stroke();
            if let Some(label) = label {
                draw_label_text(context, cx + r + 10.0, cy - r - 10.0, label);
            }
        }
        ScreenAnnotation::Arrow {
            from_x,
            from_y,
            to_x,
            to_y,
            label,
        } => {
            let fx = f64::from(*from_x) - ox;
            let fy = f64::from(*from_y) - oy;
            let tx = f64::from(*to_x) - ox;
            let ty = f64::from(*to_y) - oy;
            set_stroke(context, 4.0);
            context.move_to(fx, fy);
            context.line_to(tx, ty);
            let _ = context.stroke();
            let angle = (ty - fy).atan2(tx - fx);
            let head = 18.0;
            for offset in [0.45, -0.45] {
                context.move_to(tx, ty);
                context.line_to(
                    tx - head * (angle + offset).cos(),
                    ty - head * (angle + offset).sin(),
                );
            }
            let _ = context.stroke();
            if let Some(label) = label {
                draw_label_text(
                    context,
                    (fx + tx) / 2.0 + 10.0,
                    (fy + ty) / 2.0 - 14.0,
                    label,
                );
            }
        }
        ScreenAnnotation::Region {
            x,
            y,
            width,
            height,
            label,
        } => {
            let rx = f64::from(*x) - ox;
            let ry = f64::from(*y) - oy;
            let rw = f64::from(*width);
            let rh = f64::from(*height);
            context.set_source_rgba(
                ANNOTATION_COLOR.0,
                ANNOTATION_COLOR.1,
                ANNOTATION_COLOR.2,
                0.16,
            );
            context.rectangle(rx, ry, rw, rh);
            context.fill_preserve().ok();
            set_stroke(context, 3.0);
            let _ = context.stroke();
            if let Some(label) = label {
                draw_label_text(context, rx + 8.0, ry + 22.0, label);
            }
        }
        ScreenAnnotation::Label { x, y, text } => {
            draw_label_text(context, f64::from(*x) - ox, f64::from(*y) - oy, text);
        }
        ScreenAnnotation::Click { x, y, label } => {
            let cx = f64::from(*x) - ox;
            let cy = f64::from(*y) - oy;
            set_stroke(context, 3.5);
            context.arc(cx, cy, 18.0, 0.0, std::f64::consts::TAU);
            let _ = context.stroke();
            context.arc(cx, cy, 5.0, 0.0, std::f64::consts::TAU);
            let _ = context.fill();
            let arm = 26.0;
            for (dx, dy) in [(arm, 0.0), (-arm, 0.0), (0.0, arm), (0.0, -arm)] {
                context.move_to(cx + dx * 0.55, cy + dy * 0.55);
                context.line_to(cx + dx, cy + dy);
            }
            let _ = context.stroke();
            if let Some(label) = label {
                draw_label_text(context, cx + 26.0, cy - 26.0, label);
            }
        }
    }
}

fn draw_label_text(context: &cairo::Context, x: f64, y: f64, text: &str) {
    context.select_font_face("Sans", cairo::FontSlant::Normal, cairo::FontWeight::Bold);
    context.set_font_size(15.0);
    let Ok(extents) = context.text_extents(text) else {
        return;
    };
    let padding = 7.0;
    context.set_source_rgba(
        LABEL_BACKGROUND.0,
        LABEL_BACKGROUND.1,
        LABEL_BACKGROUND.2,
        LABEL_BACKGROUND.3,
    );
    context.rectangle(
        x - padding,
        y - extents.height() - padding + 4.0,
        extents.width() + padding * 2.0,
        extents.height() + padding * 2.0,
    );
    context.fill_preserve().ok();
    context.set_source_rgba(
        ANNOTATION_COLOR.0,
        ANNOTATION_COLOR.1,
        ANNOTATION_COLOR.2,
        1.0,
    );
    context.set_line_width(1.5);
    let _ = context.stroke();
    context.move_to(x, y);
    context.set_source_rgb(0.96, 0.97, 0.98);
    context.show_text(text).ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annotations_use_absolute_coordinates_and_optional_labels() {
        let annotation = ScreenAnnotation::Click {
            x: 40,
            y: 80,
            label: Some("Click here".to_string()),
        };
        assert_eq!(annotation.label(), Some("Click here"));
        assert!(matches!(
            ScreenAnnotation::Label {
                x: 1,
                y: 2,
                text: "Note".to_string()
            }
            .label(),
            Some("Note")
        ));
    }
}
