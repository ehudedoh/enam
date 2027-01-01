//! Structured agent actions, plans, validation and model response parsing.
//!
//! Model output is always parsed into typed Rust structures and validated
//! before it can reach the central desktop executor. Raw model output is never
//! executed as a shell command.

use std::fmt;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::app::events::ScreenAnnotation;
use crate::control::action::{
    ClickCount, DesktopAction, Key, KeyChord, Modifiers, MouseButton, NamedKey,
};

pub const MAX_PLAN_STEPS: usize = 12;
pub const MAX_THOUGHT_CHARS: usize = 800;
pub const MAX_PLAN_STEP_CHARS: usize = 200;
pub const MAX_PROMPT_CHARS: usize = 500;
pub const MAX_SUMMARY_CHARS: usize = 500;
pub const MAX_SPEAK_CHARS: usize = 500;
pub const MAX_ANNOTATIONS: usize = 16;
pub const MAX_ANNOTATION_LABEL_CHARS: usize = 120;
pub const DEFAULT_ANNOTATION_MS: u64 = 4_000;
pub const MIN_ANNOTATION_MS: u64 = 500;
pub const MAX_ANNOTATION_MS: u64 = 30_000;

/// Typed action available to the agent. Every desktop action maps to a
/// validated [`DesktopAction`] and passes through the central executor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentAction {
    ObserveScreen,
    MoveMouse {
        x: i32,
        y: i32,
    },
    Click {
        x: i32,
        y: i32,
        button: MouseButton,
    },
    DoubleClick {
        x: i32,
        y: i32,
    },
    RightClick {
        x: i32,
        y: i32,
    },
    Scroll {
        delta_x: i32,
        delta_y: i32,
    },
    TypeText {
        text: String,
    },
    PressKey {
        key: Key,
        modifiers: Modifiers,
    },
    Wait {
        milliseconds: u64,
    },
    RequestConfirmation {
        prompt: String,
    },
    Annotate {
        annotations: Vec<ScreenAnnotation>,
        duration_ms: u64,
    },
    Speak {
        text: String,
    },
    CompleteTask {
        summary: String,
        evidence: String,
    },
}

impl AgentAction {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ObserveScreen => "observe_screen",
            Self::MoveMouse { .. } => "move_mouse",
            Self::Click { .. } => "click",
            Self::DoubleClick { .. } => "double_click",
            Self::RightClick { .. } => "right_click",
            Self::Scroll { .. } => "scroll",
            Self::TypeText { .. } => "type_text",
            Self::PressKey { .. } => "press_key",
            Self::Wait { .. } => "wait",
            Self::RequestConfirmation { .. } => "request_confirmation",
            Self::Annotate { .. } => "annotate",
            Self::Speak { .. } => "speak",
            Self::CompleteTask { .. } => "complete_task",
        }
    }

    /// Whether this action produces direct desktop input.
    pub fn is_desktop_action(&self) -> bool {
        self.desktop_action().is_some()
    }

    /// Convert to the central executor's validated desktop action.
    pub fn desktop_action(&self) -> Option<DesktopAction> {
        match self {
            Self::MoveMouse { x, y } => Some(DesktopAction::PointerMove { x: *x, y: *y }),
            Self::Click { x, y, button } => Some(DesktopAction::PointerClick {
                x: *x,
                y: *y,
                button: *button,
                count: ClickCount::Single,
            }),
            Self::DoubleClick { x, y } => Some(DesktopAction::PointerClick {
                x: *x,
                y: *y,
                button: MouseButton::Left,
                count: ClickCount::Double,
            }),
            Self::RightClick { x, y } => Some(DesktopAction::PointerClick {
                x: *x,
                y: *y,
                button: MouseButton::Right,
                count: ClickCount::Single,
            }),
            Self::Scroll { delta_x, delta_y } => Some(DesktopAction::Scroll {
                delta_x: *delta_x,
                delta_y: *delta_y,
            }),
            Self::TypeText { text } => Some(DesktopAction::TypeText { text: text.clone() }),
            Self::PressKey { key, modifiers } => Some(DesktopAction::KeyPress {
                chord: KeyChord::new(*modifiers, *key),
            }),
            Self::Wait { milliseconds } => Some(DesktopAction::Wait {
                milliseconds: *milliseconds,
            }),
            Self::ObserveScreen
            | Self::RequestConfirmation { .. }
            | Self::Annotate { .. }
            | Self::Speak { .. }
            | Self::CompleteTask { .. } => None,
        }
    }

    /// Validate intrinsic action constraints before execution.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::TypeText { text } => {
                if text.trim().is_empty() {
                    return Err("type_text requires non-empty text".to_string());
                }
            }
            Self::PressKey { key, .. } => {
                if !key.is_valid() {
                    return Err("press_key contains an invalid key".to_string());
                }
            }
            Self::Scroll { delta_x, delta_y } => {
                if *delta_x == 0 && *delta_y == 0 {
                    return Err("scroll requires a non-zero delta".to_string());
                }
            }
            Self::RequestConfirmation { prompt } => {
                if prompt.trim().is_empty() {
                    return Err("request_confirmation requires a prompt".to_string());
                }
            }
            Self::Speak { text } => {
                if text.trim().is_empty() {
                    return Err("speak requires non-empty text".to_string());
                }
            }
            Self::CompleteTask { summary, evidence } => {
                if summary.trim().is_empty() {
                    return Err("complete_task requires a summary".to_string());
                }
                if evidence.trim().is_empty() {
                    return Err("complete_task requires verification evidence".to_string());
                }
            }
            Self::Annotate {
                annotations,
                duration_ms,
            } => {
                if annotations.is_empty() {
                    return Err("annotate requires at least one annotation".to_string());
                }
                if annotations.len() > MAX_ANNOTATIONS {
                    return Err(format!(
                        "annotate accepts at most {MAX_ANNOTATIONS} annotations"
                    ));
                }
                if !(MIN_ANNOTATION_MS..=MAX_ANNOTATION_MS).contains(duration_ms) {
                    return Err(format!(
                        "annotate duration_ms must be between {MIN_ANNOTATION_MS} and {MAX_ANNOTATION_MS}"
                    ));
                }
                for annotation in annotations {
                    validate_annotation(annotation)?;
                }
            }
            Self::ObserveScreen
            | Self::MoveMouse { .. }
            | Self::Click { .. }
            | Self::DoubleClick { .. }
            | Self::RightClick { .. }
            | Self::Wait { .. } => {}
        }
        if let Some(action) = self.desktop_action() {
            action.validate().map_err(|err| err.to_string())?;
        }
        Ok(())
    }

    /// Deterministic policy for actions that require explicit user approval.
    /// The model cannot approve its own sensitive operation.
    pub fn sensitive_reason(&self) -> Option<String> {
        match self {
            Self::RequestConfirmation { .. } => {
                Some("explicit confirmation was requested".to_string())
            }
            Self::TypeText { text } => {
                let normalized = text.to_ascii_lowercase();
                for pattern in [
                    "rm -rf",
                    "rm -fr",
                    "rm -r",
                    "rm -f",
                    "sudo ",
                    "mkfs",
                    "dd if=",
                    "shred ",
                    "wipe",
                    "shutdown",
                    "reboot",
                    "poweroff",
                    "diskpart",
                    "format c:",
                    "del /f",
                    "remove-item -recurse",
                    "chmod ",
                    "chown ",
                    "userdel",
                    "apt remove",
                    "apt purge",
                    "drop database",
                    "delete from ",
                    "truncate table",
                    "permanently delete",
                    "factory reset",
                    "wire transfer",
                    "bank transfer",
                    "credit card",
                    "send email",
                    "send message",
                    "publish",
                ] {
                    if normalized.contains(pattern) {
                        return Some(format!(
                            "typed text contains irreversible or sensitive pattern `{pattern}`"
                        ));
                    }
                }
                None
            }
            Self::PressKey { key, modifiers } => {
                if modifiers.shift && matches!(key, Key::Named(NamedKey::Delete)) {
                    Some("Shift+Delete can permanently delete data".to_string())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Stable signature used for bounded retry accounting.
    pub fn signature(&self) -> String {
        format!("{self:?}")
    }
}

impl fmt::Display for AgentAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ObserveScreen => write!(f, "Observe screen"),
            Self::MoveMouse { x, y } => write!(f, "Move pointer to ({x}, {y})"),
            Self::Click { x, y, button } => {
                write!(f, "Click {} at ({x}, {y})", button.label())
            }
            Self::DoubleClick { x, y } => write!(f, "Double-click left at ({x}, {y})"),
            Self::RightClick { x, y } => write!(f, "Right-click at ({x}, {y})"),
            Self::Scroll { delta_x, delta_y } => {
                write!(f, "Scroll by ({delta_x}, {delta_y})")
            }
            Self::TypeText { text } => {
                let preview: String = text.chars().take(32).collect();
                if text.chars().count() > 32 {
                    write!(f, "Type \"{preview}…\"")
                } else {
                    write!(f, "Type \"{preview}\"")
                }
            }
            Self::PressKey { key, modifiers } => {
                write!(f, "{}", action_key_label(*modifiers, *key))
            }
            Self::Wait { milliseconds } => write!(f, "Wait {milliseconds} ms"),
            Self::RequestConfirmation { prompt } => write!(f, "Ask confirmation: {prompt}"),
            Self::Speak { text } => {
                let preview: String = text.chars().take(40).collect();
                write!(f, "Speak \"{preview}\"")
            }
            Self::CompleteTask { summary, .. } => write!(f, "Complete: {summary}"),
            Self::Annotate { annotations, .. } => {
                write!(f, "Annotate screen ({} item(s))", annotations.len())
            }
        }
    }
}

fn validate_annotation(annotation: &ScreenAnnotation) -> Result<(), String> {
    match annotation {
        ScreenAnnotation::Circle { radius, label, .. } => {
            if *radius == 0 || *radius > 10_000 {
                return Err("annotation circle radius must be between 1 and 10000".to_string());
            }
            validate_label(label.as_deref())?;
        }
        ScreenAnnotation::Arrow { label, .. } => validate_label(label.as_deref())?,
        ScreenAnnotation::Region {
            width,
            height,
            label,
            ..
        } => {
            if *width == 0 || *height == 0 || *width > 100_000 || *height > 100_000 {
                return Err(
                    "annotation region width and height must be between 1 and 100000".to_string(),
                );
            }
            validate_label(label.as_deref())?;
        }
        ScreenAnnotation::Label { text, .. } => {
            if text.trim().is_empty() {
                return Err("annotation label requires non-empty text".to_string());
            }
        }
        ScreenAnnotation::Click { label, .. } => validate_label(label.as_deref())?,
    }
    Ok(())
}

fn validate_label(label: Option<&str>) -> Result<(), String> {
    if label.is_some_and(|label| label.trim().is_empty()) {
        return Err("annotation labels must not be empty when provided".to_string());
    }
    Ok(())
}

fn action_key_label(modifiers: Modifiers, key: Key) -> String {
    let mut parts = Vec::new();
    if modifiers.ctrl {
        parts.push("Ctrl".to_string());
    }
    if modifiers.alt {
        parts.push("Alt".to_string());
    }
    if modifiers.shift {
        parts.push("Shift".to_string());
    }
    if modifiers.super_key {
        parts.push("Super".to_string());
    }
    match key {
        Key::Char(ch) => parts.push(ch.to_string()),
        Key::Named(named) => parts.push(named.label().to_string()),
    }
    format!("Press {}", parts.join("+"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedResponse {
    pub thought: String,
    pub plan: Vec<String>,
    pub action: AgentAction,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationResponse {
    pub verified: bool,
    pub summary: String,
    pub evidence: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    InvalidJson(String),
    InvalidAction(String),
    InvalidKey(String),
    InvalidVerification(String),
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(message) => write!(f, "model response is not valid JSON: {message}"),
            Self::InvalidAction(message) => write!(f, "model action is invalid: {message}"),
            Self::InvalidKey(message) => write!(f, "model key is invalid: {message}"),
            Self::InvalidVerification(message) => {
                write!(f, "model verification response is invalid: {message}")
            }
        }
    }
}

impl std::error::Error for PlanError {}

#[derive(Debug, Deserialize)]
struct RawPlannerResponse {
    #[serde(default)]
    thought: String,
    #[serde(default)]
    plan: Vec<String>,
    action: RawAction,
}

#[derive(Debug, Deserialize)]
struct RawAction {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    x: Option<i32>,
    #[serde(default)]
    y: Option<i32>,
    #[serde(default)]
    button: Option<String>,
    #[serde(default)]
    delta_x: Option<i32>,
    #[serde(default)]
    delta_y: Option<i32>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    key: Option<String>,
    #[serde(default)]
    modifiers: Option<Vec<String>>,
    #[serde(default)]
    milliseconds: Option<u64>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    summary: Option<String>,
    #[serde(default)]
    evidence: Option<String>,
    #[serde(default)]
    annotations: Option<Vec<RawAnnotation>>,
    #[serde(default)]
    duration_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct RawAnnotation {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    x: Option<i32>,
    #[serde(default)]
    y: Option<i32>,
    #[serde(default)]
    from_x: Option<i32>,
    #[serde(default)]
    from_y: Option<i32>,
    #[serde(default)]
    to_x: Option<i32>,
    #[serde(default)]
    to_y: Option<i32>,
    #[serde(default)]
    radius: Option<u32>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    label: Option<String>,
}

fn extract_json_object(text: &str) -> &str {
    let trimmed = text.trim();
    if trimmed.starts_with("```") {
        let without_open = trimmed
            .find('\n')
            .map(|index| &trimmed[index + 1..])
            .unwrap_or(trimmed);
        if let Some(end) = without_open.rfind("```") {
            let inner = without_open[..end].trim();
            if inner.starts_with('{') {
                return inner;
            }
        }
    }
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        return trimmed;
    }
    match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(start), Some(end)) if end > start => &trimmed[start..=end],
        _ => trimmed,
    }
}

fn truncate_chars(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max {
        trimmed.to_string()
    } else {
        let mut result: String = trimmed.chars().take(max.saturating_sub(1)).collect();
        result.push('…');
        result
    }
}

fn parse_mouse_button(value: Option<&str>) -> Result<MouseButton, PlanError> {
    match value.unwrap_or("left").trim().to_ascii_lowercase().as_str() {
        "left" | "" => Ok(MouseButton::Left),
        "middle" => Ok(MouseButton::Middle),
        "right" => Ok(MouseButton::Right),
        other => Err(PlanError::InvalidAction(format!(
            "unknown mouse button `{other}`"
        ))),
    }
}

fn parse_modifier(value: &str) -> Result<Modifiers, PlanError> {
    match value.trim().to_ascii_lowercase().as_str() {
        "ctrl" | "control" => Ok(Modifiers {
            ctrl: true,
            ..Modifiers::NONE
        }),
        "alt" => Ok(Modifiers {
            alt: true,
            ..Modifiers::NONE
        }),
        "shift" => Ok(Modifiers {
            shift: true,
            ..Modifiers::NONE
        }),
        "super" | "meta" | "win" | "windows" | "cmd" | "command" => Ok(Modifiers {
            super_key: true,
            ..Modifiers::NONE
        }),
        other => Err(PlanError::InvalidAction(format!(
            "unknown key modifier `{other}`"
        ))),
    }
}

fn merge_modifiers(target: &mut Modifiers, source: Modifiers) {
    target.ctrl |= source.ctrl;
    target.alt |= source.alt;
    target.shift |= source.shift;
    target.super_key |= source.super_key;
}

pub fn parse_key_name(name: &str) -> Result<Key, PlanError> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(PlanError::InvalidKey("key name is empty".to_string()));
    }
    let normalized: String = trimmed
        .chars()
        .filter(|ch| *ch != ' ' && *ch != '-' && *ch != '_')
        .flat_map(char::to_lowercase)
        .collect();
    let named = match normalized.as_str() {
        "enter" | "return" => Some(NamedKey::Enter),
        "tab" => Some(NamedKey::Tab),
        "escape" | "esc" => Some(NamedKey::Escape),
        "backspace" | "back" => Some(NamedKey::Backspace),
        "delete" | "del" => Some(NamedKey::Delete),
        "space" | "spacebar" => Some(NamedKey::Space),
        "arrowup" | "up" | "uparrow" => Some(NamedKey::ArrowUp),
        "arrowdown" | "down" | "downarrow" => Some(NamedKey::ArrowDown),
        "arrowleft" | "left" | "leftarrow" => Some(NamedKey::ArrowLeft),
        "arrowright" | "right" | "rightarrow" => Some(NamedKey::ArrowRight),
        "home" => Some(NamedKey::Home),
        "end" => Some(NamedKey::End),
        "pageup" | "pgup" => Some(NamedKey::PageUp),
        "pagedown" | "pgdn" => Some(NamedKey::PageDown),
        "f1" => Some(NamedKey::F1),
        "f2" => Some(NamedKey::F2),
        "f3" => Some(NamedKey::F3),
        "f4" => Some(NamedKey::F4),
        "f5" => Some(NamedKey::F5),
        "f6" => Some(NamedKey::F6),
        "f7" => Some(NamedKey::F7),
        "f8" => Some(NamedKey::F8),
        "f9" => Some(NamedKey::F9),
        "f10" => Some(NamedKey::F10),
        "f11" => Some(NamedKey::F11),
        "f12" => Some(NamedKey::F12),
        _ => None,
    };
    if let Some(key) = named {
        return Ok(Key::Named(key));
    }
    let mut chars = trimmed.chars();
    if let (Some(ch), None) = (chars.next(), chars.next()) {
        let key = Key::Char(ch);
        if key.is_valid() {
            return Ok(key);
        }
    }
    Err(PlanError::InvalidKey(format!(
        "unsupported key name `{trimmed}`"
    )))
}

fn parse_key_spec(
    key: Option<&str>,
    modifiers: Option<&[String]>,
) -> Result<(Key, Modifiers), PlanError> {
    let key = key
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .ok_or_else(|| PlanError::InvalidAction("press_key requires a key".to_string()))?;
    let mut combined = Modifiers::NONE;
    if let Some(list) = modifiers {
        for modifier in list {
            merge_modifiers(&mut combined, parse_modifier(modifier)?);
        }
    }
    // Accept combined chord strings such as "Ctrl+C" as a convenience.
    if combined == Modifiers::NONE && key.contains('+') {
        let parts: Vec<&str> = key.split('+').map(str::trim).collect();
        if parts.len() >= 2 {
            for modifier in &parts[..parts.len() - 1] {
                merge_modifiers(&mut combined, parse_modifier(modifier)?);
            }
            let key_name = parts[parts.len() - 1].to_ascii_lowercase();
            return Ok((parse_key_name(&key_name)?, combined));
        }
    }
    Ok((parse_key_name(key)?, combined))
}

fn required_coordinate(raw: &RawAction, name: &str, value: Option<i32>) -> Result<i32, PlanError> {
    value.ok_or_else(|| {
        PlanError::InvalidAction(format!("{} requires integer coordinate `{name}`", raw.kind))
    })
}

fn annotation_label(raw: &RawAnnotation) -> Option<String> {
    raw.label
        .as_deref()
        .map(|label| truncate_chars(label, MAX_ANNOTATION_LABEL_CHARS))
        .filter(|label| !label.is_empty())
}

fn parse_annotation(raw: RawAnnotation) -> Result<ScreenAnnotation, PlanError> {
    let kind = raw.kind.trim().to_ascii_lowercase();
    let annotation = match kind.as_str() {
        "circle" | "highlight_circle" => ScreenAnnotation::Circle {
            x: required_raw_coordinate(&kind, "x", raw.x)?,
            y: required_raw_coordinate(&kind, "y", raw.y)?,
            radius: raw.radius.ok_or_else(|| {
                PlanError::InvalidAction("circle annotation requires radius".to_string())
            })?,
            label: annotation_label(&raw),
        },
        "arrow" => ScreenAnnotation::Arrow {
            from_x: required_raw_coordinate(&kind, "from_x", raw.from_x)?,
            from_y: required_raw_coordinate(&kind, "from_y", raw.from_y)?,
            to_x: required_raw_coordinate(&kind, "to_x", raw.to_x)?,
            to_y: required_raw_coordinate(&kind, "to_y", raw.to_y)?,
            label: annotation_label(&raw),
        },
        "region" | "highlight" | "highlight_region" => ScreenAnnotation::Region {
            x: required_raw_coordinate(&kind, "x", raw.x)?,
            y: required_raw_coordinate(&kind, "y", raw.y)?,
            width: raw.width.ok_or_else(|| {
                PlanError::InvalidAction("region annotation requires width".to_string())
            })?,
            height: raw.height.ok_or_else(|| {
                PlanError::InvalidAction("region annotation requires height".to_string())
            })?,
            label: annotation_label(&raw),
        },
        "label" | "text" => ScreenAnnotation::Label {
            x: required_raw_coordinate(&kind, "x", raw.x)?,
            y: required_raw_coordinate(&kind, "y", raw.y)?,
            text: truncate_chars(
                raw.text
                    .as_deref()
                    .filter(|text| !text.trim().is_empty())
                    .ok_or_else(|| {
                        PlanError::InvalidAction("label annotation requires text".to_string())
                    })?,
                MAX_ANNOTATION_LABEL_CHARS,
            ),
        },
        "click" | "click_point" | "click_position" => ScreenAnnotation::Click {
            x: required_raw_coordinate(&kind, "x", raw.x)?,
            y: required_raw_coordinate(&kind, "y", raw.y)?,
            label: annotation_label(&raw),
        },
        other => {
            return Err(PlanError::InvalidAction(format!(
                "unknown annotation type `{other}`"
            )))
        }
    };
    validate_annotation(&annotation).map_err(PlanError::InvalidAction)?;
    Ok(annotation)
}

fn required_raw_coordinate(kind: &str, name: &str, value: Option<i32>) -> Result<i32, PlanError> {
    value.ok_or_else(|| {
        PlanError::InvalidAction(format!(
            "{kind} annotation requires integer coordinate `{name}`"
        ))
    })
}

fn parse_action(raw: RawAction) -> Result<AgentAction, PlanError> {
    let kind = raw.kind.trim().to_ascii_lowercase();
    let action = match kind.as_str() {
        "observe_screen" | "observe" => AgentAction::ObserveScreen,
        "move_mouse" | "move" => AgentAction::MoveMouse {
            x: required_coordinate(&raw, "x", raw.x)?,
            y: required_coordinate(&raw, "y", raw.y)?,
        },
        "click" => AgentAction::Click {
            x: required_coordinate(&raw, "x", raw.x)?,
            y: required_coordinate(&raw, "y", raw.y)?,
            button: parse_mouse_button(raw.button.as_deref())?,
        },
        "double_click" => AgentAction::DoubleClick {
            x: required_coordinate(&raw, "x", raw.x)?,
            y: required_coordinate(&raw, "y", raw.y)?,
        },
        "right_click" => AgentAction::RightClick {
            x: required_coordinate(&raw, "x", raw.x)?,
            y: required_coordinate(&raw, "y", raw.y)?,
        },
        "scroll" => {
            if raw.delta_x.is_none() && raw.delta_y.is_none() {
                return Err(PlanError::InvalidAction(
                    "scroll requires delta_x and/or delta_y".to_string(),
                ));
            }
            AgentAction::Scroll {
                delta_x: raw.delta_x.unwrap_or(0),
                delta_y: raw.delta_y.unwrap_or(0),
            }
        }
        "type_text" | "type" => AgentAction::TypeText {
            text: raw
                .text
                .filter(|text| !text.trim().is_empty())
                .ok_or_else(|| PlanError::InvalidAction("type_text requires text".to_string()))?,
        },
        "press_key" | "key" | "hotkey" => {
            let (key, modifiers) = parse_key_spec(raw.key.as_deref(), raw.modifiers.as_deref())?;
            AgentAction::PressKey { key, modifiers }
        }
        "wait" | "sleep" => AgentAction::Wait {
            milliseconds: raw.milliseconds.ok_or_else(|| {
                PlanError::InvalidAction("wait requires milliseconds".to_string())
            })?,
        },
        "request_confirmation" | "confirm" => AgentAction::RequestConfirmation {
            prompt: truncate_chars(
                &raw.prompt
                    .filter(|prompt| !prompt.trim().is_empty())
                    .ok_or_else(|| {
                        PlanError::InvalidAction(
                            "request_confirmation requires a prompt".to_string(),
                        )
                    })?,
                MAX_PROMPT_CHARS,
            ),
        },
        "speak" | "say" => AgentAction::Speak {
            text: truncate_chars(
                &raw.text
                    .filter(|text| !text.trim().is_empty())
                    .ok_or_else(|| PlanError::InvalidAction("speak requires text".to_string()))?,
                MAX_SPEAK_CHARS,
            ),
        },
        "annotate" | "annotate_screen" => {
            let annotations = raw
                .annotations
                .ok_or_else(|| {
                    PlanError::InvalidAction("annotate requires an annotations array".to_string())
                })?
                .into_iter()
                .map(parse_annotation)
                .collect::<Result<Vec<_>, _>>()?;
            AgentAction::Annotate {
                annotations,
                duration_ms: raw.duration_ms.unwrap_or(DEFAULT_ANNOTATION_MS),
            }
        }
        "complete_task" | "complete" | "finish" => AgentAction::CompleteTask {
            summary: truncate_chars(
                &raw.summary
                    .filter(|summary| !summary.trim().is_empty())
                    .ok_or_else(|| {
                        PlanError::InvalidAction("complete_task requires summary".to_string())
                    })?,
                MAX_SUMMARY_CHARS,
            ),
            evidence: truncate_chars(
                &raw.evidence
                    .filter(|evidence| !evidence.trim().is_empty())
                    .ok_or_else(|| {
                        PlanError::InvalidAction("complete_task requires evidence".to_string())
                    })?,
                MAX_SUMMARY_CHARS,
            ),
        },
        other => {
            return Err(PlanError::InvalidAction(format!(
                "unknown action type `{other}`"
            )))
        }
    };
    action.validate().map_err(PlanError::InvalidAction)?;
    Ok(action)
}

pub fn parse_planner_response(text: &str) -> Result<PlannedResponse, PlanError> {
    let json = extract_json_object(text);
    let raw: RawPlannerResponse =
        serde_json::from_str(json).map_err(|err| PlanError::InvalidJson(err.to_string()))?;
    let plan = raw
        .plan
        .into_iter()
        .map(|step| truncate_chars(&step, MAX_PLAN_STEP_CHARS))
        .filter(|step| !step.is_empty())
        .take(MAX_PLAN_STEPS)
        .collect();
    let action = parse_action(raw.action)?;
    Ok(PlannedResponse {
        thought: truncate_chars(&raw.thought, MAX_THOUGHT_CHARS),
        plan,
        action,
    })
}

#[derive(Debug, Deserialize)]
struct RawVerificationResponse {
    #[serde(default)]
    verified: bool,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    evidence: String,
}

pub fn parse_verification_response(text: &str) -> Result<VerificationResponse, PlanError> {
    let json = extract_json_object(text);
    let raw: RawVerificationResponse = serde_json::from_str(json)
        .map_err(|err| PlanError::InvalidVerification(err.to_string()))?;
    let summary = truncate_chars(&raw.summary, MAX_SUMMARY_CHARS);
    let evidence = truncate_chars(&raw.evidence, MAX_SUMMARY_CHARS);
    if raw.verified && (summary.is_empty() || evidence.is_empty()) {
        return Err(PlanError::InvalidVerification(
            "a verified result requires both a summary and visual evidence".to_string(),
        ));
    }
    Ok(VerificationResponse {
        verified: raw.verified,
        summary: if summary.is_empty() {
            "The task could not be verified from the current screen.".to_string()
        } else {
            summary
        },
        evidence,
    })
}

pub fn planner_response_schema() -> Value {
    let annotation = json!({
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": ["circle", "arrow", "region", "label", "click"]
            },
            "x": {"type": "integer"},
            "y": {"type": "integer"},
            "from_x": {"type": "integer"},
            "from_y": {"type": "integer"},
            "to_x": {"type": "integer"},
            "to_y": {"type": "integer"},
            "radius": {"type": "integer"},
            "width": {"type": "integer"},
            "height": {"type": "integer"},
            "text": {"type": "string"},
            "label": {"type": "string"}
        },
        "required": ["type"],
        "additionalProperties": false
    });
    json!({
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "plan": {"type": "array", "items": {"type": "string"}},
            "action": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "observe_screen",
                            "move_mouse",
                            "click",
                            "double_click",
                            "right_click",
                            "scroll",
                            "type_text",
                            "press_key",
                            "wait",
                            "request_confirmation",
                            "annotate",
                            "speak",
                            "complete_task"
                        ]
                    },
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "button": {"type": "string", "enum": ["left", "middle", "right"]},
                    "delta_x": {"type": "integer"},
                    "delta_y": {"type": "integer"},
                    "text": {"type": "string"},
                    "key": {"type": "string"},
                    "modifiers": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["ctrl", "alt", "shift", "super"]
                        }
                    },
                    "milliseconds": {"type": "integer"},
                    "prompt": {"type": "string"},
                    "summary": {"type": "string"},
                    "evidence": {"type": "string"},
                    "duration_ms": {"type": "integer"},
                    "annotations": {
                        "type": "array",
                        "maxItems": 16,
                        "items": annotation
                    }
                },
                "required": ["type"],
                "additionalProperties": false
            }
        },
        "required": ["thought", "plan", "action"],
        "additionalProperties": false
    })
}

pub fn verification_response_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "verified": {"type": "boolean"},
            "summary": {"type": "string"},
            "evidence": {"type": "string"}
        },
        "required": ["verified", "summary", "evidence"],
        "additionalProperties": false
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_supported_actions() {
        let cases = [
            (
                r#"{"thought":"look","plan":["inspect"],"action":{"type":"observe_screen"}}"#,
                AgentAction::ObserveScreen,
            ),
            (
                r#"{"thought":"go","plan":["move"],"action":{"type":"move_mouse","x":10,"y":20}}"#,
                AgentAction::MoveMouse { x: 10, y: 20 },
            ),
            (
                r#"{"thought":"click","plan":["click ok"],"action":{"type":"click","x":5,"y":6,"button":"right"}}"#,
                AgentAction::Click {
                    x: 5,
                    y: 6,
                    button: MouseButton::Right,
                },
            ),
            (
                r#"{"thought":"dbl","plan":["open"],"action":{"type":"double_click","x":7,"y":8}}"#,
                AgentAction::DoubleClick { x: 7, y: 8 },
            ),
            (
                r#"{"thought":"ctx","plan":["menu"],"action":{"type":"right_click","x":9,"y":10}}"#,
                AgentAction::RightClick { x: 9, y: 10 },
            ),
            (
                r#"{"thought":"scroll","plan":["down"],"action":{"type":"scroll","delta_y":-3}}"#,
                AgentAction::Scroll {
                    delta_x: 0,
                    delta_y: -3,
                },
            ),
            (
                r#"{"thought":"type","plan":["enter text"],"action":{"type":"type_text","text":"hello"}}"#,
                AgentAction::TypeText {
                    text: "hello".to_string(),
                },
            ),
            (
                r#"{"thought":"key","plan":["save"],"action":{"type":"press_key","key":"s","modifiers":["ctrl"]}}"#,
                AgentAction::PressKey {
                    key: Key::Char('s'),
                    modifiers: Modifiers::ctrl(),
                },
            ),
            (
                r#"{"thought":"wait","plan":["pause"],"action":{"type":"wait","milliseconds":250}}"#,
                AgentAction::Wait { milliseconds: 250 },
            ),
            (
                r#"{"thought":"ask","plan":["confirm"],"action":{"type":"request_confirmation","prompt":"Delete it?"}}"#,
                AgentAction::RequestConfirmation {
                    prompt: "Delete it?".to_string(),
                },
            ),
            (
                r#"{"thought":"say","plan":["speak"],"action":{"type":"speak","text":"Done"}}"#,
                AgentAction::Speak {
                    text: "Done".to_string(),
                },
            ),
            (
                r#"{"thought":"done","plan":["finish"],"action":{"type":"complete_task","summary":"Saved","evidence":"Visible on screen"}}"#,
                AgentAction::CompleteTask {
                    summary: "Saved".to_string(),
                    evidence: "Visible on screen".to_string(),
                },
            ),
        ];
        for (json, expected) in cases {
            let parsed = parse_planner_response(json).unwrap();
            assert_eq!(parsed.action, expected, "{json}");
        }
    }

    #[test]
    fn rejects_invalid_actions_and_missing_parameters() {
        for json in [
            r#"{"thought":"x","plan":[],"action":{"type":"launch_shell","text":"rm -rf /"}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"click","x":1}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"type_text","text":"   "}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"scroll","delta_x":0,"delta_y":0}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"wait","milliseconds":999999}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"complete_task","summary":"done"}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"press_key","key":"NotAKey"}}"#,
        ] {
            assert!(parse_planner_response(json).is_err(), "{json}");
        }
    }

    #[test]
    fn accepts_fenced_json_and_combined_key_chords() {
        let fenced = "```json\n{\"thought\":\"copy\",\"plan\":[\"copy\"],\"action\":{\"type\":\"press_key\",\"key\":\"Ctrl+C\"}}\n```";
        let parsed = parse_planner_response(fenced).unwrap();
        assert_eq!(
            parsed.action,
            AgentAction::PressKey {
                key: Key::Char('c'),
                modifiers: Modifiers::ctrl()
            }
        );
    }

    #[test]
    fn plan_steps_are_trimmed_and_bounded() {
        let long_step = "a".repeat(MAX_PLAN_STEP_CHARS + 50);
        let steps = std::iter::repeat_n("step", MAX_PLAN_STEPS + 5)
            .collect::<Vec<_>>()
            .join("\",\"");
        let json = format!(
            "{{\"thought\":\"t\",\"plan\":[\"  \",\"{long_step}\",\"{steps}\"],\"action\":{{\"type\":\"observe_screen\"}}}}"
        );
        let parsed = parse_planner_response(&json).unwrap();
        assert_eq!(parsed.plan.len(), MAX_PLAN_STEPS);
        assert!(parsed.plan[0].chars().count() <= MAX_PLAN_STEP_CHARS);
        assert!(!parsed.plan.iter().any(|step| step.is_empty()));
    }

    #[test]
    fn sensitive_policy_flags_irreversible_text_but_not_normal_text() {
        assert!(AgentAction::TypeText {
            text: "hello world".to_string()
        }
        .sensitive_reason()
        .is_none());
        assert!(AgentAction::TypeText {
            text: "sudo rm -rf /tmp/data".to_string()
        }
        .sensitive_reason()
        .is_some());
        assert!(AgentAction::RequestConfirmation {
            prompt: "Proceed?".to_string()
        }
        .sensitive_reason()
        .is_some());
        assert!(AgentAction::PressKey {
            key: Key::Named(NamedKey::Delete),
            modifiers: Modifiers::shift()
        }
        .sensitive_reason()
        .is_some());
        assert!(AgentAction::TypeText {
            text: "apt purge package".to_string()
        }
        .sensitive_reason()
        .is_some());
    }

    #[test]
    fn parses_visual_annotation_actions_and_enforces_bounds() {
        let json = r#"{
            "thought":"explain",
            "plan":["point out the save button"],
            "action":{
                "type":"annotate",
                "duration_ms":3000,
                "annotations":[
                    {"type":"circle","x":120,"y":80,"radius":30,"label":"Save"},
                    {"type":"arrow","from_x":10,"from_y":10,"to_x":100,"to_y":100},
                    {"type":"region","x":80,"y":60,"width":120,"height":40},
                    {"type":"label","x":20,"y":30,"text":"Menu"},
                    {"type":"click","x":200,"y":150,"label":"Click target"}
                ]
            }
        }"#;
        let parsed = parse_planner_response(json).unwrap();
        let AgentAction::Annotate {
            annotations,
            duration_ms,
        } = parsed.action
        else {
            panic!("expected annotate action");
        };
        assert_eq!(duration_ms, 3000);
        assert_eq!(annotations.len(), 5);
        assert!(matches!(
            &annotations[0],
            ScreenAnnotation::Circle { radius: 30, .. }
        ));
        assert!(matches!(
            &annotations[4],
            ScreenAnnotation::Click { x: 200, y: 150, .. }
        ));

        for invalid in [
            r#"{"thought":"x","plan":[],"action":{"type":"annotate","annotations":[]}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"annotate","annotations":[{"type":"circle","x":1,"y":2}]}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"annotate","annotations":[{"type":"region","x":1,"y":2,"width":0,"height":5}]}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"annotate","annotations":[{"type":"bogus","x":1,"y":2}]}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"annotate","annotations":[{"type":"click","x":1,"y":2}],"duration_ms":999999}}"#,
            r#"{"thought":"x","plan":[],"action":{"type":"annotate","annotations":[{"type":"label","x":1,"y":2,"text":"  "}]}}"#,
        ] {
            assert!(parse_planner_response(invalid).is_err(), "{invalid}");
        }
        let schema = planner_response_schema();
        assert!(schema["properties"]["action"]["properties"]["type"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .any(|value| value == "annotate"));
    }

    #[test]
    fn verification_requires_evidence_when_verified() {
        let verified = parse_verification_response(
            r#"{"verified":true,"summary":"File created","evidence":"README.md is visible"}"#,
        )
        .unwrap();
        assert!(verified.verified);
        assert!(parse_verification_response(
            r#"{"verified":true,"summary":"File created","evidence":""}"#
        )
        .is_err());
        let rejected = parse_verification_response(
            r#"{"verified":false,"summary":"File is missing","evidence":"No icon"}"#,
        )
        .unwrap();
        assert!(!rejected.verified);
    }

    #[test]
    fn desktop_actions_are_validated_before_execution() {
        let action = AgentAction::TypeText {
            text: "\u{0007}".to_string(),
        };
        assert!(action.validate().is_err());
        let action = AgentAction::Scroll {
            delta_x: 0,
            delta_y: 500,
        };
        assert!(action.validate().is_err());
        assert_eq!(
            AgentAction::DoubleClick { x: 1, y: 2 }.desktop_action(),
            Some(DesktopAction::PointerClick {
                x: 1,
                y: 2,
                button: MouseButton::Left,
                count: ClickCount::Double
            })
        );
    }
}
