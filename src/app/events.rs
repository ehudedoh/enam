//! Typed events exchanged between the GTK interface and the application engine.

use crate::app::state::Snapshot;
use crate::vision::runtime::VisionStatus;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: Role,
    pub text: String,
}

impl ChatMessage {
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            text: text.into(),
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            text: text.into(),
        }
    }

    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            text: text.into(),
        }
    }
}

/// A temporary visual annotation expressed in absolute desktop coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScreenAnnotation {
    Circle {
        x: i32,
        y: i32,
        radius: u32,
        label: Option<String>,
    },
    Arrow {
        from_x: i32,
        from_y: i32,
        to_x: i32,
        to_y: i32,
        label: Option<String>,
    },
    Region {
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        label: Option<String>,
    },
    Label {
        x: i32,
        y: i32,
        text: String,
    },
    Click {
        x: i32,
        y: i32,
        label: Option<String>,
    },
}

impl ScreenAnnotation {
    pub fn label(&self) -> Option<&str> {
        match self {
            Self::Circle { label, .. }
            | Self::Arrow { label, .. }
            | Self::Region { label, .. }
            | Self::Click { label, .. } => label.as_deref(),
            Self::Label { text, .. } => Some(text),
        }
    }
}

/// User actions emitted by the pill and expanded panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiCommand {
    /// Start a real microphone capture session.
    StartListening,
    /// Stop capture and return to Idle.
    StopListening,
    /// Submit a typed request to the conversation engine.
    SubmitText(String),
    /// Emergency stop / interrupt current work.
    Stop,
    /// Pause automated actions for manual takeover.
    TakeOver,
    /// Resume an interrupted task from the current desktop state.
    Resume,
    /// Cancel an interrupted task.
    Cancel,
    /// Approve a pending sensitive action or clarification.
    Confirm,
    /// Decline a pending sensitive action or clarification.
    Reject,
    /// Dismiss an error or completed result.
    Dismiss,
    /// Update the desktop-control permissions used for validation.
    SetPermissions {
        pointer: bool,
        keyboard: bool,
        text_entry: bool,
    },
    /// Allow or deny transmitting captured screenshots to a cloud provider.
    SetCloudVision(bool),
    /// Ask the engine thread to stop cleanly.
    Shutdown,
}

/// Status of the configured AI provider, shown in the expanded panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderStatus {
    pub available: bool,
    pub label: String,
}

impl ProviderStatus {
    pub fn not_configured() -> Self {
        Self {
            available: false,
            label: "No AI provider configured".to_string(),
        }
    }
}

/// Events sent from the engine to the GTK main thread.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineUpdate {
    Snapshot(Snapshot),
    Message(ChatMessage),
    Provider(ProviderStatus),
    Vision(VisionStatus),
    Annotations {
        annotations: Vec<ScreenAnnotation>,
        duration_ms: u64,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_constructors_set_roles() {
        assert_eq!(ChatMessage::user("hello").role, Role::User);
        assert_eq!(ChatMessage::assistant("hi").role, Role::Assistant);
        assert_eq!(ChatMessage::system("note").role, Role::System);
    }

    #[test]
    fn provider_not_configured_is_unavailable() {
        let status = ProviderStatus::not_configured();
        assert!(!status.available);
        assert!(status.label.contains("No AI provider"));
    }
}
