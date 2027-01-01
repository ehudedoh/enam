//! The native GTK4 Floating Pill.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use gtk4 as gtk;
use gtk4::prelude::*;
use gtk4::{gdk, pango};

use crate::app::events::UiCommand;
use crate::app::state::{AgentState, Snapshot};
use crate::platform::{x11, PlatformCapabilities, WindowBackend};
use crate::ui::waveform::Waveform;
use crate::ui::{CommandSink, PushToTalk, ToggleExpand};

/// Fixed pill size so state changes never resize or shift the floating window.
pub const PILL_WIDTH: i32 = 310;
pub const PILL_HEIGHT: i32 = 48;

/// Convert a drag gesture offset (in logical coordinates) into a new absolute
/// window position, accounting for the surface scale factor on HiDPI displays.
fn dragged_position(origin: (i32, i32), offset: (f64, f64), scale_factor: i32) -> (i32, i32) {
    let scale = f64::from(scale_factor.max(1));
    (
        origin.0 + (offset.0 * scale).round() as i32,
        origin.1 + (offset.1 * scale).round() as i32,
    )
}

fn css_state(state: AgentState) -> &'static str {
    match state {
        AgentState::Idle => "idle",
        AgentState::Listening => "listening",
        AgentState::Processing => "processing",
        AgentState::Observing => "observing",
        AgentState::Acting => "acting",
        AgentState::Waiting => "waiting",
        AgentState::Interrupted => "interrupted",
        AgentState::Completed => "completed",
        AgentState::Error => "error",
    }
}
fn clear_container(container: &gtk::Box) {
    while let Some(child) = container.first_child() {
        container.remove(&child);
    }
}

fn status_label(text: &str, class: &str, max_chars: i32) -> gtk::Label {
    let label = gtk::Label::new(Some(text));
    label.set_css_classes(&[class]);
    label.set_ellipsize(pango::EllipsizeMode::End);
    label.set_max_width_chars(max_chars);
    label.set_xalign(0.0);
    label.set_valign(gtk::Align::Center);
    label
}

fn icon(name: &str, class: &str) -> gtk::Image {
    let image = gtk::Image::from_icon_name(name);
    image.set_pixel_size(16);
    image.set_css_classes(&[class]);
    image.set_valign(gtk::Align::Center);
    image
}

fn icon_button(
    icon_name: &str,
    tooltip: &str,
    extra_classes: &[&str],
    on_click: impl Fn() + 'static,
) -> gtk::Button {
    let button = gtk::Button::from_icon_name(icon_name);
    button.set_tooltip_text(Some(tooltip));
    button.set_valign(gtk::Align::Center);
    let mut classes = vec!["flat-icon"];
    classes.extend_from_slice(extra_classes);
    button.set_css_classes(&classes);
    button.connect_clicked(move |_| on_click());
    button
}

pub struct PillView {
    pub root: gtk::Box,
    drag_handle: gtk::Box,
    brand_dot: gtk::Box,
    body: gtk::Box,
    controls: gtk::Box,
    waveform: Waveform,
    send: CommandSink,
    toggle_expand: ToggleExpand,
    ptt: PushToTalk,
    current_state: Cell<AgentState>,
}

impl PillView {
    pub fn new(send: CommandSink, toggle_expand: ToggleExpand, ptt: PushToTalk) -> Self {
        let root = gtk::Box::new(gtk::Orientation::Horizontal, 4);
        root.set_css_classes(&["pill-surface", "state-idle"]);
        root.set_valign(gtk::Align::Center);
        root.set_size_request(PILL_WIDTH, PILL_HEIGHT);

        // Drag handle with subtle ENAM identity.
        let drag_handle = gtk::Box::new(gtk::Orientation::Horizontal, 4);
        drag_handle.set_css_classes(&["drag-handle"]);
        drag_handle.set_valign(gtk::Align::Center);
        drag_handle.set_tooltip_text(Some("Drag to move ENAM"));
        drag_handle.set_cursor_from_name(Some("grab"));

        let brand_dot = gtk::Box::new(gtk::Orientation::Horizontal, 0);
        brand_dot.set_css_classes(&["brand-dot", "state-idle"]);
        brand_dot.set_valign(gtk::Align::Center);

        let brand_label = gtk::Label::new(Some("ENAM"));
        brand_label.set_css_classes(&["brand-label"]);
        brand_label.set_valign(gtk::Align::Center);

        drag_handle.append(&brand_dot);
        drag_handle.append(&brand_label);

        // Clicking the body opens the expanded conversation panel.
        let body = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        body.set_css_classes(&["pill-body"]);
        body.set_valign(gtk::Align::Center);
        body.set_hexpand(true);
        body.set_tooltip_text(Some("Open conversation"));
        let body_click = gtk::GestureClick::new();
        body_click.set_button(gdk::BUTTON_PRIMARY);
        let toggle_for_body = Rc::clone(&toggle_expand);
        body_click.connect_pressed(move |_, presses, _, _| {
            if presses == 1 {
                toggle_for_body();
            }
        });
        body.add_controller(body_click);

        let controls = gtk::Box::new(gtk::Orientation::Horizontal, 2);
        controls.set_valign(gtk::Align::Center);

        root.append(&drag_handle);
        root.append(&body);
        root.append(&controls);

        let view = Self {
            root,
            drag_handle,
            brand_dot,
            body,
            controls,
            waveform: Waveform::new(),
            send,
            toggle_expand,
            ptt,
            current_state: Cell::new(AgentState::Idle),
        };
        view.render(&Snapshot {
            state: AgentState::Idle,
            status: "Ready".to_string(),
            detail: None,
            task: None,
            current_action: None,
            confirmation: None,
            resumable: false,
        });
        view
    }

    pub fn render(&self, snapshot: &Snapshot) {
        let state = snapshot.state;
        let state_name = css_state(state);
        self.current_state.set(state);

        self.root
            .set_css_classes(&["pill-surface", &format!("state-{state_name}")]);
        self.brand_dot
            .set_css_classes(&["brand-dot", &format!("state-{state_name}")]);

        clear_container(&self.body);
        clear_container(&self.controls);

        match state {
            AgentState::Idle => {
                let label = status_label(&snapshot.status, "pill-status", 20);
                self.body.append(&label);
            }
            AgentState::Listening => {
                self.body.append(&self.waveform.widget);
                let label = status_label("Listening", "pill-status", 14);
                self.body.append(&label);
            }
            AgentState::Processing => {
                let spinner = gtk::Spinner::new();
                spinner.start();
                spinner.set_valign(gtk::Align::Center);
                spinner.set_size_request(16, 16);
                self.body.append(&spinner);
                let label = status_label("Processing…", "pill-status", 22);
                label.set_tooltip_text(Some(&snapshot.status));
                self.body.append(&label);
            }
            AgentState::Observing => {
                let image = icon("dialog-information-symbolic", "icon-working");
                self.body.append(&image);
                let label = status_label("Observing screen…", "pill-status", 22);
                if let Some(detail) = &snapshot.detail {
                    label.set_tooltip_text(Some(detail));
                }
                self.body.append(&label);
            }
            AgentState::Acting => {
                let image = icon("emblem-system-symbolic", "icon-working");
                self.body.append(&image);
                let text = snapshot.current_action.as_deref().unwrap_or("Acting…");
                let label = status_label(text, "pill-status", 24);
                label.set_tooltip_text(Some(text));
                self.body.append(&label);
            }
            AgentState::Waiting => {
                let image = icon("dialog-question-symbolic", "icon-waiting");
                self.body.append(&image);
                let text = snapshot
                    .confirmation
                    .as_ref()
                    .map(|request| request.prompt.as_str())
                    .or(snapshot.detail.as_deref())
                    .unwrap_or("Confirmation needed");
                let label = status_label(text, "pill-status", 24);
                label.set_tooltip_text(Some(text));
                self.body.append(&label);
            }
            AgentState::Interrupted => {
                let image = icon("media-playback-pause-symbolic", "icon-interrupted");
                self.body.append(&image);
                let label = status_label(&snapshot.status, "pill-status", 22);
                if let Some(detail) = &snapshot.detail {
                    label.set_tooltip_text(Some(detail));
                }
                self.body.append(&label);
            }
            AgentState::Completed => {
                let image = icon("object-select-symbolic", "icon-completed");
                self.body.append(&image);
                let summary = snapshot.detail.as_deref().unwrap_or("Task completed");
                let label = status_label(summary, "pill-status", 24);
                label.set_tooltip_text(Some(summary));
                self.body.append(&label);
            }
            AgentState::Error => {
                let image = icon("dialog-error-symbolic", "icon-error");
                self.body.append(&image);
                let message = snapshot.detail.as_deref().unwrap_or("An error occurred");
                let label = status_label(message, "pill-status", 24);
                label.set_tooltip_text(Some(message));
                self.body.append(&label);
            }
        }

        self.build_controls(snapshot);
    }

    fn build_controls(&self, snapshot: &Snapshot) {
        let send = Rc::clone(&self.send);
        let toggle = Rc::clone(&self.toggle_expand);

        let expand = icon_button("go-up-symbolic", "Open conversation", &[], move || {
            toggle();
        });

        match snapshot.state {
            AgentState::Idle => {
                self.controls.append(&self.ptt_button());
                self.controls.append(&expand);
            }
            AgentState::Listening => {
                let send_stop = Rc::clone(&send);
                self.controls.append(&icon_button(
                    "media-playback-stop-symbolic",
                    "Release to finish listening",
                    &["recording-button"],
                    move || {
                        send_stop(UiCommand::StopListening);
                    },
                ));
                self.controls.append(&expand);
            }
            AgentState::Processing | AgentState::Observing | AgentState::Acting => {
                // Live voice steering and manual takeover stay reachable from
                // the pill while a task is running.
                self.controls.append(&self.ptt_button());
                let send_takeover = Rc::clone(&send);
                self.controls.append(&icon_button(
                    "media-playback-pause-symbolic",
                    "Pause for manual control",
                    &["resume-button"],
                    move || {
                        send_takeover(UiCommand::TakeOver);
                    },
                ));
                let send_interrupt = Rc::clone(&send);
                self.controls.append(&icon_button(
                    "process-stop-symbolic",
                    "Stop task",
                    &["stop-button"],
                    move || {
                        send_interrupt(UiCommand::Stop);
                    },
                ));
                self.controls.append(&expand);
            }
            AgentState::Waiting => {
                let send_confirm = Rc::clone(&send);
                self.controls.append(&icon_button(
                    "object-select-symbolic",
                    "Confirm",
                    &["confirm-button"],
                    move || {
                        send_confirm(UiCommand::Confirm);
                    },
                ));
                let send_reject = Rc::clone(&send);
                self.controls.append(&icon_button(
                    "window-close-symbolic",
                    "Decline",
                    &["stop-button"],
                    move || {
                        send_reject(UiCommand::Reject);
                    },
                ));
                self.controls.append(&expand);
            }
            AgentState::Interrupted => {
                if snapshot.resumable {
                    let send_resume = Rc::clone(&send);
                    self.controls.append(&icon_button(
                        "media-playback-start-symbolic",
                        "Resume task",
                        &["resume-button"],
                        move || {
                            send_resume(UiCommand::Resume);
                        },
                    ));
                }
                let send_cancel = Rc::clone(&send);
                self.controls.append(&icon_button(
                    "window-close-symbolic",
                    "Cancel task",
                    &["stop-button"],
                    move || {
                        send_cancel(UiCommand::Cancel);
                    },
                ));
                self.controls.append(&expand);
            }
            AgentState::Completed => {
                self.controls.append(&self.ptt_button());
                let send_dismiss = Rc::clone(&send);
                self.controls.append(&icon_button(
                    "window-close-symbolic",
                    "Dismiss result",
                    &[],
                    move || {
                        send_dismiss(UiCommand::Dismiss);
                    },
                ));
                self.controls.append(&expand);
            }
            AgentState::Error => {
                self.controls.append(&self.ptt_button());
                let send_dismiss = Rc::clone(&send);
                self.controls.append(&icon_button(
                    "window-close-symbolic",
                    "Dismiss error",
                    &[],
                    move || {
                        send_dismiss(UiCommand::Dismiss);
                    },
                ));
                self.controls.append(&expand);
            }
        }
    }

    fn ptt_button(&self) -> gtk::Button {
        let button = gtk::Button::from_icon_name("audio-input-microphone-symbolic");
        button.set_css_classes(&["flat-icon", "mic-button"]);
        button.set_valign(gtk::Align::Center);
        button.set_tooltip_text(Some("Hold to talk (push-to-talk)"));
        self.ptt.attach(&button, &self.send);
        button
    }

    pub fn update_level(&self, level: f32) {
        if self.current_state.get() == AgentState::Listening {
            self.waveform.push_level(level);
        }
    }

    pub fn reset_level(&self) {
        self.waveform.reset();
    }

    /// Install backend-specific drag handling on the pill's drag handle.
    ///
    /// X11 moves the real X window and reports the final position for
    /// persistence. Wayland uses the compositor's interactive move request and
    /// does not pretend that a position can be saved or restored.
    pub fn attach_drag(
        &self,
        window: &gtk::ApplicationWindow,
        capabilities: PlatformCapabilities,
        initial_position: Rc<RefCell<Option<(i32, i32)>>>,
        on_moved: Rc<dyn Fn(i32, i32)>,
    ) {
        match capabilities.backend {
            WindowBackend::X11 => {
                let drag = gtk::GestureDrag::new();
                drag.set_button(gdk::BUTTON_PRIMARY);
                let window_clone = window.clone();
                let start = Rc::new(RefCell::new(None::<(i32, i32)>));
                let last = Rc::new(Cell::new((0i32, 0i32)));

                let begin_start = Rc::clone(&start);
                let begin_last = Rc::clone(&last);
                let begin_initial = Rc::clone(&initial_position);
                let begin_window = window_clone.clone();
                drag.connect_drag_begin(move |_, _, _| {
                    let origin =
                        x11::window_position(&begin_window).or_else(|| *begin_initial.borrow());
                    if let Some(position) = origin {
                        *begin_start.borrow_mut() = Some(position);
                        begin_last.set(position);
                        *begin_initial.borrow_mut() = Some(position);
                    }
                });

                let update_start = Rc::clone(&start);
                let update_last = Rc::clone(&last);
                let update_initial = Rc::clone(&initial_position);
                let update_window = window_clone.clone();
                drag.connect_drag_update(move |_, offset_x, offset_y| {
                    let Some((origin_x, origin_y)) = *update_start.borrow() else {
                        return;
                    };
                    let (next_x, next_y) = dragged_position(
                        (origin_x, origin_y),
                        (offset_x, offset_y),
                        update_window.scale_factor(),
                    );
                    if x11::move_window(&update_window, next_x, next_y) {
                        update_last.set((next_x, next_y));
                        *update_initial.borrow_mut() = Some((next_x, next_y));
                    }
                });

                let end_start = Rc::clone(&start);
                let end_last = Rc::clone(&last);
                let end_window = window_clone;
                drag.connect_drag_end(move |_, _, _| {
                    if end_start.borrow().is_some() {
                        // Read back the real position so window-manager
                        // constraints (for example a top panel) are persisted.
                        let (x, y) =
                            x11::window_position(&end_window).unwrap_or_else(|| end_last.get());
                        on_moved(x, y);
                    }
                });

                self.drag_handle.add_controller(drag);
            }
            WindowBackend::Wayland | WindowBackend::Other => {
                let click = gtk::GestureClick::new();
                click.set_button(gdk::BUTTON_PRIMARY);
                let window_clone = window.clone();
                click.connect_pressed(move |gesture, _, x, y| {
                    let Some(device) = gesture.device() else {
                        return;
                    };
                    let timestamp = gesture.current_event_time();
                    let surface = window_clone.surface();
                    if let Ok(toplevel) = surface.downcast::<gdk::Toplevel>() {
                        toplevel.begin_move(&device, gdk::BUTTON_PRIMARY as i32, x, y, timestamp);
                    }
                });
                self.drag_handle.add_controller(click);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::dragged_position;

    #[test]
    fn drag_offsets_translate_origin_at_unit_scale() {
        assert_eq!(dragged_position((100, 50), (25.4, -10.6), 1), (125, 39));
    }

    #[test]
    fn drag_offsets_respect_hidpi_scale_factor() {
        assert_eq!(dragged_position((100, 50), (25.0, -10.0), 2), (150, 30));
    }

    #[test]
    fn drag_offsets_never_divide_by_zero() {
        assert_eq!(dragged_position((10, 20), (3.0, 4.0), 0), (13, 24));
    }

    #[test]
    fn drag_offsets_can_move_to_negative_coordinates() {
        assert_eq!(dragged_position((10, 20), (-100.0, -200.0), 1), (-90, -180));
    }
}
