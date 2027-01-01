//! Application CSS for the Floating Pill and expanded panel.

use gtk4 as gtk;

const CSS: &str = r#"
window.enam-window {
    background-color: transparent;
}

.enam-root {
    background-color: transparent;
}

/* ---------- Floating Pill ---------- */

.pill-surface {
    background-color: rgba(20, 23, 30, 0.97);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 28px;
    padding: 7px 9px 7px 13px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
}

.pill-surface.state-listening {
    border-color: rgba(110, 168, 254, 0.65);
}

.pill-surface.state-processing,
.pill-surface.state-observing,
.pill-surface.state-acting {
    border-color: rgba(125, 211, 252, 0.45);
}

.pill-surface.state-waiting {
    border-color: rgba(245, 158, 11, 0.60);
}

.pill-surface.state-interrupted {
    border-color: rgba(251, 146, 60, 0.55);
}

.pill-surface.state-completed {
    border-color: rgba(74, 222, 128, 0.50);
}

.pill-surface.state-error {
    border-color: rgba(248, 113, 113, 0.60);
}

.drag-handle {
    background-color: transparent;
    border-radius: 18px;
    padding: 4px 4px 4px 2px;
}

.drag-handle:hover {
    background-color: rgba(255, 255, 255, 0.05);
}

.brand-dot {
    background-color: #6ea8fe;
    border-radius: 5px;
    min-width: 10px;
    min-height: 10px;
    margin: 0 2px;
}

.brand-dot.state-idle { background-color: #7c8798; }
.brand-dot.state-listening { background-color: #6ea8fe; }
.brand-dot.state-processing,
.brand-dot.state-observing,
.brand-dot.state-acting { background-color: #7dd3fc; }
.brand-dot.state-waiting { background-color: #f59e0b; }
.brand-dot.state-interrupted { background-color: #fb923c; }
.brand-dot.state-completed { background-color: #4ade80; }
.brand-dot.state-error { background-color: #f87171; }

.brand-label {
    color: #e8eef7;
    font-size: 12px;
    font-weight: 700;
    margin-left: 4px;
}

.pill-body {
    padding: 3px 6px;
    border-radius: 16px;
}

.pill-status {
    color: #d6deea;
    font-size: 12px;
    font-weight: 600;
}

.pill-substatus {
    color: #8d98a8;
    font-size: 11px;
}

.icon-idle { color: #9aa6b8; }
.icon-listening { color: #6ea8fe; }
.icon-working { color: #7dd3fc; }
.icon-waiting { color: #f59e0b; }
.icon-interrupted { color: #fb923c; }
.icon-completed { color: #4ade80; }
.icon-error { color: #f87171; }

button.flat-icon {
    background: none;
    background-color: transparent;
    border: none;
    box-shadow: none;
    padding: 0;
    min-width: 32px;
    min-height: 32px;
    border-radius: 16px;
    color: #dbe3ee;
}

button.flat-icon:hover {
    background-color: rgba(255, 255, 255, 0.10);
}

button.flat-icon:active {
    background-color: rgba(255, 255, 255, 0.16);
}

button.mic-button {
    background-color: #2a3442;
    color: #e8eef7;
}

button.mic-button:hover {
    background-color: #34445a;
}

button.recording-button {
    background-color: rgba(110, 168, 254, 0.20);
    color: #b9d8ff;
}

button.recording-button:hover {
    background-color: rgba(110, 168, 254, 0.30);
}

button.stop-button {
    background-color: rgba(248, 113, 113, 0.15);
    color: #fca5a5;
}

button.stop-button:hover {
    background-color: rgba(248, 113, 113, 0.26);
}

button.confirm-button {
    background-color: rgba(74, 222, 128, 0.15);
    color: #86efac;
}

button.confirm-button:hover {
    background-color: rgba(74, 222, 128, 0.26);
}

button.resume-button {
    background-color: rgba(251, 146, 60, 0.15);
    color: #fdba74;
}

button.resume-button:hover {
    background-color: rgba(251, 146, 60, 0.26);
}

/* ---------- Expanded Panel ---------- */

.panel-surface {
    background-color: #14171e;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 18px;
    padding: 14px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.40);
}

.panel-title {
    color: #edf2f8;
    font-size: 14px;
    font-weight: 700;
}

.panel-state-label {
    color: #9aa7b9;
    font-size: 11px;
    font-weight: 600;
    background-color: rgba(255, 255, 255, 0.06);
    border-radius: 10px;
    padding: 2px 8px;
}

.provider-label {
    color: #8b95a5;
    font-size: 11px;
}

.provider-label.available {
    color: #86efac;
}

.conversation-scroll {
    background-color: transparent;
    border: none;
}

.conversation-scroll undershoot,
.conversation-scroll overshoot {
    background: none;
}

.conversation-list {
    background-color: transparent;
}

.conversation-list row {
    background-color: transparent;
    padding: 0;
}

.empty-hint {
    color: #7f8a9b;
    font-size: 12px;
    padding: 18px 8px;
}

.message-bubble {
    padding: 7px 11px;
    border-radius: 12px;
    font-size: 13px;
    color: #e4ebf5;
}

.message-bubble.msg-user {
    background-color: #284a7d;
    color: #f1f6ff;
}

.message-bubble.msg-assistant {
    background-color: #232a36;
    color: #dfe7f2;
}

.message-bubble.msg-system {
    background-color: transparent;
    color: #8f9bad;
    font-size: 11px;
    padding: 3px 6px;
}

.task-box {
    background-color: rgba(255, 255, 255, 0.04);
    border-radius: 10px;
    padding: 8px 10px;
}

.task-caption {
    color: #7f8a9b;
    font-size: 10px;
    font-weight: 700;
}

.task-text {
    color: #cfd8e6;
    font-size: 12px;
}

.detail-banner {
    border-radius: 10px;
    padding: 9px 10px;
}

.detail-banner.error {
    background-color: rgba(248, 113, 113, 0.12);
    border: 1px solid rgba(248, 113, 113, 0.35);
}

.detail-banner.error .detail-text {
    color: #fecaca;
}

.detail-banner.confirm {
    background-color: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(245, 158, 11, 0.35);
}

.detail-banner.confirm .detail-text {
    color: #fde68a;
}

.detail-banner.info {
    background-color: rgba(125, 211, 252, 0.08);
    border: 1px solid rgba(125, 211, 252, 0.25);
}

.detail-banner.info .detail-text {
    color: #bae6fd;
}

.detail-text {
    font-size: 12px;
}

button.small-text-button {
    background: none;
    background-color: rgba(255, 255, 255, 0.08);
    border: none;
    box-shadow: none;
    border-radius: 9px;
    padding: 4px 10px;
    min-height: 26px;
    color: #e5ecf5;
    font-size: 12px;
    font-weight: 600;
}

button.small-text-button:hover {
    background-color: rgba(255, 255, 255, 0.15);
}

button.small-text-button.danger {
    background-color: rgba(248, 113, 113, 0.16);
    color: #fecaca;
}

button.small-text-button.danger:hover {
    background-color: rgba(248, 113, 113, 0.28);
}

button.small-text-button.accent {
    background-color: rgba(110, 168, 254, 0.18);
    color: #cfe3ff;
}

button.small-text-button.accent:hover {
    background-color: rgba(110, 168, 254, 0.30);
}

.input-box {
    background-color: #1c212b;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 22px;
    padding: 4px 5px 4px 13px;
}

entry.enam-entry {
    background: none;
    background-color: transparent;
    border: none;
    box-shadow: none;
    outline: none;
    color: #edf2f8;
    min-height: 32px;
    font-size: 13px;
}

entry.enam-entry:focus {
    box-shadow: none;
}

button.send-button {
    background-color: #2f5f9e;
    color: #f2f7ff;
}

button.send-button:hover {
    background-color: #3a72ba;
}

button.send-button:disabled {
    background-color: rgba(255, 255, 255, 0.06);
    color: #667181;
}

.separator-line {
    background-color: rgba(255, 255, 255, 0.07);
    min-height: 1px;
}

/* ---------- Screen annotations ---------- */

window.annotation-overlay {
    background-color: transparent;
    border: none;
    box-shadow: none;
}

.privacy-note {
    color: #8d98a8;
    font-size: 10px;
}
"#;

/// Install the ENAM stylesheet for the default display.
pub fn install_theme() {
    let provider = gtk::CssProvider::new();
    provider.load_from_data(CSS);
    if let Some(display) = gtk::gdk::Display::default() {
        gtk::style_context_add_provider_for_display(
            &display,
            &provider,
            gtk::STYLE_PROVIDER_PRIORITY_APPLICATION,
        );
    }
}
