//! Compact expanded conversation panel opened from the Floating Pill.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use gtk4 as gtk;
use gtk4::pango;
use gtk4::prelude::*;

use crate::app::config::{PermissionConfig, PrivacyConfig};
use crate::app::events::{ChatMessage, ProviderStatus, Role, UiCommand};
use crate::app::state::{AgentState, ConfirmationKind, Snapshot};
use crate::ui::{CommandSink, PushToTalk, QuitApp, SettingsChanged, ToggleExpand};
use crate::vision::runtime::VisionStatus;

pub const PANEL_WIDTH: i32 = 390;
pub const PANEL_HEIGHT: i32 = 590;
const MAX_DISPLAYED_MESSAGES: usize = 200;

fn small_text_button(
    label: &str,
    extra_class: Option<&str>,
    on_click: impl Fn() + 'static,
) -> gtk::Button {
    let button = gtk::Button::with_label(label);
    let mut classes = vec!["small-text-button"];
    if let Some(extra) = extra_class {
        classes.push(extra);
    }
    button.set_css_classes(&classes);
    button.set_valign(gtk::Align::Center);
    button.connect_clicked(move |_| on_click());
    button
}

pub struct ExpandedPanel {
    pub root: gtk::Box,
    status_label: gtk::Label,
    provider_label: gtk::Label,
    vision_label: gtk::Label,
    scrolled: gtk::ScrolledWindow,
    list: gtk::ListBox,
    placeholder: RefCell<Option<gtk::ListBoxRow>>,
    rows: RefCell<VecDeque<gtk::ListBoxRow>>,
    task_box: gtk::Box,
    task_text: gtk::Label,
    action_box: gtk::Box,
    action_text: gtk::Label,
    detail_box: gtk::Box,
    detail_text: gtk::Label,
    detail_buttons: gtk::Box,
    entry: gtk::Entry,
    mic_button: gtk::Button,
    stop_button: gtk::Button,
    pause_button: gtk::Button,
    send: CommandSink,
}

impl ExpandedPanel {
    pub fn new(
        send: CommandSink,
        collapse: ToggleExpand,
        quit: QuitApp,
        ptt: PushToTalk,
        permissions: PermissionConfig,
        privacy: PrivacyConfig,
        on_settings: SettingsChanged,
    ) -> Self {
        let root = gtk::Box::new(gtk::Orientation::Vertical, 10);
        root.set_css_classes(&["panel-surface"]);
        root.set_size_request(PANEL_WIDTH, PANEL_HEIGHT);

        // ---------- Header ----------
        let header = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        let brand_dot = gtk::Box::new(gtk::Orientation::Horizontal, 0);
        brand_dot.set_css_classes(&["brand-dot", "state-idle"]);
        brand_dot.set_valign(gtk::Align::Center);
        let title = gtk::Label::new(Some("ENAM"));
        title.set_css_classes(&["panel-title"]);
        title.set_valign(gtk::Align::Center);
        title.set_hexpand(false);
        let spacer = gtk::Box::new(gtk::Orientation::Horizontal, 0);
        spacer.set_hexpand(true);
        let state_badge = gtk::Label::new(Some("Idle"));
        state_badge.set_css_classes(&["panel-state-label"]);
        state_badge.set_valign(gtk::Align::Center);
        let collapse_button = gtk::Button::from_icon_name("go-down-symbolic");
        collapse_button.set_css_classes(&["flat-icon"]);
        collapse_button.set_tooltip_text(Some("Collapse to Floating Pill"));
        collapse_button.set_valign(gtk::Align::Center);
        let collapse_cb = Rc::clone(&collapse);
        collapse_button.connect_clicked(move |_| collapse_cb());
        let quit_button = gtk::Button::from_icon_name("window-close-symbolic");
        quit_button.set_css_classes(&["flat-icon"]);
        quit_button.set_tooltip_text(Some("Quit ENAM"));
        quit_button.set_valign(gtk::Align::Center);
        quit_button.connect_clicked(move |_| quit());
        header.append(&brand_dot);
        header.append(&title);
        header.append(&spacer);
        header.append(&state_badge);
        header.append(&collapse_button);
        header.append(&quit_button);
        root.append(&header);

        // ---------- Provider status ----------
        let provider_label = gtk::Label::new(Some("Provider: not configured"));
        provider_label.set_css_classes(&["provider-label"]);
        provider_label.set_halign(gtk::Align::Start);
        provider_label.set_xalign(0.0);
        provider_label.set_ellipsize(pango::EllipsizeMode::End);
        provider_label.set_tooltip_text(Some("Status of the configured AI provider"));
        root.append(&provider_label);

        // ---------- Local observation status ----------
        let vision_label = gtk::Label::new(Some("Vision: BALANCED · idle (no capture)"));
        vision_label.set_css_classes(&["provider-label", "vision-label"]);
        vision_label.set_halign(gtk::Align::Start);
        vision_label.set_xalign(0.0);
        vision_label.set_ellipsize(pango::EllipsizeMode::End);
        vision_label.set_tooltip_text(Some("Status of local screen observation"));
        root.append(&vision_label);

        // ---------- Permissions & privacy controls ----------
        let settings_caption = gtk::Label::new(Some("PERMISSIONS & PRIVACY"));
        settings_caption.set_css_classes(&["task-caption"]);
        settings_caption.set_xalign(0.0);
        let settings_grid = gtk::Box::new(gtk::Orientation::Vertical, 4);
        let permission_row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        let pointer_check = gtk::CheckButton::with_label("Pointer");
        let keyboard_check = gtk::CheckButton::with_label("Keyboard");
        let text_check = gtk::CheckButton::with_label("Text");
        pointer_check.set_active(permissions.pointer);
        keyboard_check.set_active(permissions.keyboard);
        text_check.set_active(permissions.text_entry);
        pointer_check.set_tooltip_text(Some(
            "Allow automated pointer movement, clicks and scrolling",
        ));
        keyboard_check.set_tooltip_text(Some("Allow automated key presses and shortcuts"));
        text_check.set_tooltip_text(Some("Allow automated text entry"));
        permission_row.append(&pointer_check);
        permission_row.append(&keyboard_check);
        permission_row.append(&text_check);

        let privacy_row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        let cloud_check = gtk::CheckButton::with_label("Allow cloud screenshots");
        cloud_check.set_active(privacy.allow_cloud_vision);
        cloud_check.set_tooltip_text(Some(
            "When enabled, captured screenshots may be sent to a cloud provider such as Gemini. Local Ollama and audio transcription never leave this computer.",
        ));
        privacy_row.append(&cloud_check);
        let privacy_note = gtk::Label::new(Some(
            "Audio and screen capture stay local unless cloud screenshots are enabled.",
        ));
        privacy_note.set_css_classes(&["privacy-note"]);
        privacy_note.set_wrap(true);
        privacy_note.set_xalign(0.0);
        privacy_note.set_max_width_chars(48);
        settings_grid.append(&permission_row);
        settings_grid.append(&privacy_row);
        settings_grid.append(&privacy_note);
        root.append(&settings_caption);
        root.append(&settings_grid);

        let settings_state = Rc::new(RefCell::new((permissions, privacy)));
        {
            let state = Rc::clone(&settings_state);
            let send = Rc::clone(&send);
            let on_settings = Rc::clone(&on_settings);
            pointer_check.connect_toggled(move |button| {
                let (permissions, privacy) = {
                    let mut state = state.borrow_mut();
                    state.0.pointer = button.is_active();
                    (state.0.clone(), state.1.clone())
                };
                send(UiCommand::SetPermissions {
                    pointer: permissions.pointer,
                    keyboard: permissions.keyboard,
                    text_entry: permissions.text_entry,
                });
                on_settings(permissions, privacy);
            });
        }
        {
            let state = Rc::clone(&settings_state);
            let send = Rc::clone(&send);
            let on_settings = Rc::clone(&on_settings);
            keyboard_check.connect_toggled(move |button| {
                let (permissions, privacy) = {
                    let mut state = state.borrow_mut();
                    state.0.keyboard = button.is_active();
                    (state.0.clone(), state.1.clone())
                };
                send(UiCommand::SetPermissions {
                    pointer: permissions.pointer,
                    keyboard: permissions.keyboard,
                    text_entry: permissions.text_entry,
                });
                on_settings(permissions, privacy);
            });
        }
        {
            let state = Rc::clone(&settings_state);
            let send = Rc::clone(&send);
            let on_settings = Rc::clone(&on_settings);
            text_check.connect_toggled(move |button| {
                let (permissions, privacy) = {
                    let mut state = state.borrow_mut();
                    state.0.text_entry = button.is_active();
                    (state.0.clone(), state.1.clone())
                };
                send(UiCommand::SetPermissions {
                    pointer: permissions.pointer,
                    keyboard: permissions.keyboard,
                    text_entry: permissions.text_entry,
                });
                on_settings(permissions, privacy);
            });
        }
        {
            let state = Rc::clone(&settings_state);
            let send = Rc::clone(&send);
            let on_settings = Rc::clone(&on_settings);
            cloud_check.connect_toggled(move |button| {
                let (permissions, privacy) = {
                    let mut state = state.borrow_mut();
                    state.1.allow_cloud_vision = button.is_active();
                    (state.0.clone(), state.1.clone())
                };
                send(UiCommand::SetCloudVision(privacy.allow_cloud_vision));
                on_settings(permissions, privacy);
            });
        }

        // ---------- Conversation ----------
        let list = gtk::ListBox::new();
        list.set_css_classes(&["conversation-list"]);
        list.set_selection_mode(gtk::SelectionMode::None);
        list.set_valign(gtk::Align::Start);

        let placeholder_label = gtk::Label::new(Some(
            "No messages yet. Type a request below or use the microphone.",
        ));
        placeholder_label.set_css_classes(&["empty-hint"]);
        placeholder_label.set_wrap(true);
        placeholder_label.set_max_width_chars(36);
        placeholder_label.set_justify(gtk::Justification::Center);
        let placeholder_row = gtk::ListBoxRow::new();
        placeholder_row.set_activatable(false);
        placeholder_row.set_selectable(false);
        placeholder_row.set_child(Some(&placeholder_label));
        list.append(&placeholder_row);

        let scrolled = gtk::ScrolledWindow::new();
        scrolled.set_css_classes(&["conversation-scroll"]);
        scrolled.set_policy(gtk::PolicyType::Never, gtk::PolicyType::Automatic);
        scrolled.set_child(Some(&list));
        scrolled.set_vexpand(true);
        scrolled.set_min_content_height(160);
        scrolled.set_max_content_height(300);
        root.append(&scrolled);

        // ---------- Current task and action ----------
        let task_text = gtk::Label::new(None);
        task_text.set_css_classes(&["task-text"]);
        task_text.set_xalign(0.0);
        task_text.set_ellipsize(pango::EllipsizeMode::End);
        task_text.set_max_width_chars(44);
        let task_caption = gtk::Label::new(Some("TASK"));
        task_caption.set_css_classes(&["task-caption"]);
        task_caption.set_xalign(0.0);
        let task_box = gtk::Box::new(gtk::Orientation::Vertical, 2);
        task_box.set_css_classes(&["task-box"]);
        task_box.append(&task_caption);
        task_box.append(&task_text);
        task_box.set_visible(false);
        root.append(&task_box);

        let action_text = gtk::Label::new(None);
        action_text.set_css_classes(&["task-text"]);
        action_text.set_xalign(0.0);
        action_text.set_ellipsize(pango::EllipsizeMode::End);
        action_text.set_max_width_chars(44);
        let action_caption = gtk::Label::new(Some("CURRENT ACTION"));
        action_caption.set_css_classes(&["task-caption"]);
        action_caption.set_xalign(0.0);
        let action_box = gtk::Box::new(gtk::Orientation::Vertical, 2);
        action_box.set_css_classes(&["task-box"]);
        action_box.append(&action_caption);
        action_box.append(&action_text);
        action_box.set_visible(false);
        root.append(&action_box);

        // ---------- Detail / confirmation / error banner ----------
        let detail_text = gtk::Label::new(None);
        detail_text.set_css_classes(&["detail-text"]);
        detail_text.set_wrap(true);
        detail_text.set_xalign(0.0);
        detail_text.set_max_width_chars(46);
        let detail_buttons = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        detail_buttons.set_halign(gtk::Align::End);
        let detail_box = gtk::Box::new(gtk::Orientation::Vertical, 7);
        detail_box.set_css_classes(&["detail-banner"]);
        detail_box.append(&detail_text);
        detail_box.append(&detail_buttons);
        detail_box.set_visible(false);
        root.append(&detail_box);

        // ---------- Input controls ----------
        let input_row = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        input_row.set_valign(gtk::Align::Center);

        let input_box = gtk::Box::new(gtk::Orientation::Horizontal, 4);
        input_box.set_css_classes(&["input-box"]);
        input_box.set_hexpand(true);
        input_box.set_valign(gtk::Align::Center);

        let entry = gtk::Entry::new();
        entry.set_css_classes(&["enam-entry"]);
        entry.set_placeholder_text(Some("Message ENAM…"));
        entry.set_hexpand(true);
        entry.set_valign(gtk::Align::Center);

        let send_button = gtk::Button::from_icon_name("document-send-symbolic");
        send_button.set_css_classes(&["flat-icon", "send-button"]);
        send_button.set_tooltip_text(Some("Send message"));
        send_button.set_valign(gtk::Align::Center);
        send_button.set_sensitive(false);

        input_box.append(&entry);
        input_box.append(&send_button);
        input_row.append(&input_box);

        let mic_button = gtk::Button::from_icon_name("audio-input-microphone-symbolic");
        mic_button.set_css_classes(&["flat-icon", "mic-button"]);
        mic_button.set_tooltip_text(Some("Hold to talk (push-to-talk)"));
        mic_button.set_valign(gtk::Align::Center);
        ptt.attach(&mic_button, &send);

        let stop_button = gtk::Button::from_icon_name("process-stop-symbolic");
        stop_button.set_css_classes(&["flat-icon", "stop-button"]);
        stop_button.set_tooltip_text(Some("Stop task"));
        stop_button.set_valign(gtk::Align::Center);
        stop_button.set_sensitive(false);
        {
            let send_stop = Rc::clone(&send);
            stop_button.connect_clicked(move |_| {
                send_stop(UiCommand::Stop);
            });
        }

        let pause_button = gtk::Button::from_icon_name("media-playback-pause-symbolic");
        pause_button.set_css_classes(&["flat-icon", "resume-button"]);
        pause_button.set_tooltip_text(Some("Pause automated input for manual takeover"));
        pause_button.set_valign(gtk::Align::Center);
        pause_button.set_sensitive(false);
        {
            let send_pause = Rc::clone(&send);
            pause_button.connect_clicked(move |_| {
                send_pause(UiCommand::TakeOver);
            });
        }

        input_row.append(&mic_button);
        input_row.append(&pause_button);
        input_row.append(&stop_button);
        root.append(&input_row);

        // Wire text submission.
        {
            let entry_for_changed = entry.clone();
            let send_for_changed = send_button.clone();
            entry.connect_changed(move |_| {
                send_for_changed.set_sensitive(!entry_for_changed.text().trim().is_empty());
            });
        }
        {
            let entry_for_send = entry.clone();
            let send_for_send = Rc::clone(&send);
            send_button.connect_clicked(move |_| {
                submit_entry(&entry_for_send, &send_for_send);
            });
        }
        {
            let entry_for_activate = entry.clone();
            let send_for_activate = Rc::clone(&send);
            entry.connect_activate(move |_| {
                submit_entry(&entry_for_activate, &send_for_activate);
            });
        }

        Self {
            root,
            status_label: state_badge,
            provider_label,
            vision_label,
            scrolled,
            list,
            placeholder: RefCell::new(Some(placeholder_row)),
            rows: RefCell::new(VecDeque::new()),
            task_box,
            task_text,
            action_box,
            action_text,
            detail_box,
            detail_text,
            detail_buttons,
            entry,
            mic_button,
            stop_button,
            pause_button,
            send,
        }
    }

    /// Move keyboard focus into the conversation text field.
    pub fn focus_entry(&self) {
        self.entry.grab_focus();
    }

    pub fn update_provider(&self, status: &ProviderStatus) {
        self.provider_label
            .set_text(&format!("Provider: {}", status.label));
        if status.available {
            self.provider_label
                .set_css_classes(&["provider-label", "available"]);
        } else {
            self.provider_label.set_css_classes(&["provider-label"]);
        }
    }

    pub fn update_vision(&self, status: &VisionStatus) {
        self.vision_label
            .set_text(&format!("Vision: {}", status.summary));
        if status.active {
            self.vision_label
                .set_css_classes(&["provider-label", "vision-label", "available"]);
        } else {
            self.vision_label
                .set_css_classes(&["provider-label", "vision-label"]);
        }
        let stats = &status.stats;
        let mut tooltip = format!(
            "Mode: {}\nCaptured: {}\nAccepted: {}\nDuplicate: {}\nRejected: {}\nQueue: {} frame(s), {} byte(s)",
            status.mode.label(),
            stats.frames_captured,
            stats.frames_accepted,
            stats.duplicate_frames,
            stats.rejected_frames,
            stats.queue_frames,
            stats.queue_bytes
        );
        if let Some(backend) = status.backend {
            tooltip.push_str(&format!("\nBackend: {}", backend.label()));
        }
        if let Some(error) = &status.last_error {
            tooltip.push_str(&format!("\nLast error: {error}"));
        }
        self.vision_label.set_tooltip_text(Some(&tooltip));
    }

    pub fn append_message(&self, message: &ChatMessage) {
        if let Some(placeholder) = self.placeholder.borrow_mut().take() {
            self.list.remove(&placeholder);
        }

        let row = gtk::ListBoxRow::new();
        row.set_activatable(false);
        row.set_selectable(false);

        let container = gtk::Box::new(gtk::Orientation::Horizontal, 0);
        container.set_margin_top(3);
        container.set_margin_bottom(3);
        container.set_halign(match message.role {
            Role::User => gtk::Align::End,
            Role::Assistant | Role::System => gtk::Align::Start,
        });

        let bubble = gtk::Label::new(Some(&message.text));
        bubble.set_wrap(true);
        bubble.set_wrap_mode(pango::WrapMode::WordChar);
        bubble.set_max_width_chars(34);
        bubble.set_xalign(0.0);
        bubble.set_selectable(true);
        let role_class = match message.role {
            Role::User => "msg-user",
            Role::Assistant => "msg-assistant",
            Role::System => "msg-system",
        };
        bubble.set_css_classes(&["message-bubble", role_class]);
        container.append(&bubble);
        row.set_child(Some(&container));
        self.list.append(&row);
        self.rows.borrow_mut().push_back(row);

        while self.rows.borrow().len() > MAX_DISPLAYED_MESSAGES {
            if let Some(oldest) = self.rows.borrow_mut().pop_front() {
                self.list.remove(&oldest);
            }
        }

        let scrolled = self.scrolled.clone();
        glib::idle_add_local_once(move || {
            let adjustment = scrolled.vadjustment();
            adjustment.set_value(adjustment.upper() - adjustment.page_size());
        });
    }

    pub fn render(&self, snapshot: &Snapshot) {
        self.status_label.set_text(snapshot.state.label());

        // Current task.
        if let Some(task) = &snapshot.task {
            self.task_text.set_text(task);
            self.task_text.set_tooltip_text(Some(task));
            self.task_box.set_visible(true);
        } else {
            self.task_box.set_visible(false);
        }

        // Current action.
        if let Some(action) = &snapshot.current_action {
            self.action_text.set_text(action);
            self.action_text.set_tooltip_text(Some(action));
            self.action_box.set_visible(true);
        } else {
            self.action_box.set_visible(false);
        }

        // Detail banner and its contextual actions.
        self.clear_buttons();
        let detail = snapshot.detail.as_deref().unwrap_or("");
        match snapshot.state {
            AgentState::Error => {
                self.show_detail(
                    "detail-banner error",
                    if detail.is_empty() {
                        "An unknown error occurred."
                    } else {
                        detail
                    },
                );
                let send = Rc::clone(&self.send);
                self.detail_buttons.append(&small_text_button(
                    "Dismiss",
                    Some("accent"),
                    move || {
                        send(UiCommand::Dismiss);
                    },
                ));
            }
            AgentState::Waiting => {
                if let Some(request) = &snapshot.confirmation {
                    let prefix = match request.kind {
                        ConfirmationKind::SensitiveAction => "Confirmation required",
                        ConfirmationKind::Clarification => "Clarification needed",
                    };
                    self.show_detail(
                        "detail-banner confirm",
                        &format!("{prefix}: {}", request.prompt),
                    );
                    let send_confirm = Rc::clone(&self.send);
                    self.detail_buttons.append(&small_text_button(
                        "Confirm",
                        Some("accent"),
                        move || {
                            send_confirm(UiCommand::Confirm);
                        },
                    ));
                    let send_reject = Rc::clone(&self.send);
                    self.detail_buttons.append(&small_text_button(
                        "Decline",
                        Some("danger"),
                        move || {
                            send_reject(UiCommand::Reject);
                        },
                    ));
                } else {
                    self.detail_box.set_visible(false);
                }
            }
            AgentState::Interrupted => {
                self.show_detail(
                    "detail-banner confirm",
                    if detail.is_empty() {
                        "Interrupted."
                    } else {
                        detail
                    },
                );
                if snapshot.resumable {
                    let send_resume = Rc::clone(&self.send);
                    self.detail_buttons.append(&small_text_button(
                        "Resume",
                        Some("accent"),
                        move || {
                            send_resume(UiCommand::Resume);
                        },
                    ));
                }
                let send_cancel = Rc::clone(&self.send);
                self.detail_buttons.append(&small_text_button(
                    "Cancel task",
                    Some("danger"),
                    move || {
                        send_cancel(UiCommand::Cancel);
                    },
                ));
            }
            AgentState::Completed => {
                self.show_detail(
                    "detail-banner info",
                    if detail.is_empty() {
                        "Task completed and verified."
                    } else {
                        detail
                    },
                );
                let send = Rc::clone(&self.send);
                self.detail_buttons
                    .append(&small_text_button("Dismiss", None, move || {
                        send(UiCommand::Dismiss);
                    }));
            }
            _ => {
                self.detail_box.set_visible(false);
            }
        }

        // Microphone control reflects the actual capture state.
        if snapshot.state == AgentState::Listening {
            self.mic_button
                .set_icon_name("media-playback-stop-symbolic");
            self.mic_button
                .set_css_classes(&["flat-icon", "recording-button"]);
            self.mic_button
                .set_tooltip_text(Some("Release to finish listening"));
            self.mic_button.set_sensitive(true);
        } else {
            self.mic_button
                .set_icon_name("audio-input-microphone-symbolic");
            self.mic_button
                .set_css_classes(&["flat-icon", "mic-button"]);
            self.mic_button
                .set_tooltip_text(Some("Hold to talk (push-to-talk)"));
            // Voice steering stays available while ENAM works: pressing the
            // microphone cancels the current run and starts a new listening
            // session in the same conversation. It is unavailable only while
            // already listening.
            self.mic_button
                .set_sensitive(snapshot.state != AgentState::Listening);
        }

        self.stop_button.set_sensitive(snapshot.can_stop());
        self.pause_button.set_sensitive(matches!(
            snapshot.state,
            AgentState::Processing | AgentState::Observing | AgentState::Acting
        ));
        self.entry.set_sensitive(true);
    }

    fn show_detail(&self, css_classes: &str, text: &str) {
        self.detail_box
            .set_css_classes(&css_classes.split(' ').collect::<Vec<_>>());
        self.detail_text.set_text(text);
        self.detail_box.set_visible(true);
    }

    fn clear_buttons(&self) {
        while let Some(child) = self.detail_buttons.first_child() {
            self.detail_buttons.remove(&child);
        }
    }
}

fn submit_entry(entry: &gtk::Entry, send: &CommandSink) {
    let text = entry.text();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    send(UiCommand::SubmitText(trimmed.to_string()));
    entry.set_text("");
}
