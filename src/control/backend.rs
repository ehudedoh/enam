//! Platform input backend abstraction consumed by the central executor.

use std::fmt;

use super::action::DesktopAction;
use super::cancellation::{CancellationToken, Cancelled};

/// What a live input backend can actually do on this desktop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputCapabilities {
    pub pointer: bool,
    /// Pointer actions can target absolute desktop coordinates. Relative
    /// movement, buttons and wheel scrolling do not require this.
    pub pointer_absolute: bool,
    pub keyboard: bool,
    pub text_entry: bool,
    pub horizontal_scroll: bool,
    /// Human-readable explanation shown in diagnostics.
    pub description: String,
}

impl InputCapabilities {
    pub fn none(description: impl Into<String>) -> Self {
        Self {
            pointer: false,
            pointer_absolute: false,
            keyboard: false,
            text_entry: false,
            horizontal_scroll: false,
            description: description.into(),
        }
    }

    pub fn supports(&self, action: &DesktopAction) -> bool {
        match action {
            DesktopAction::Wait { .. } => true,
            DesktopAction::PointerMove { .. } | DesktopAction::PointerClick { .. } => {
                self.pointer && self.pointer_absolute
            }
            DesktopAction::PointerMoveRelative { .. }
            | DesktopAction::PointerDown { .. }
            | DesktopAction::PointerUp { .. } => self.pointer,
            DesktopAction::Scroll { delta_x, .. } => {
                self.pointer && (*delta_x == 0 || self.horizontal_scroll)
            }
            DesktopAction::TypeText { .. } => self.keyboard && self.text_entry,
            DesktopAction::KeyPress { .. }
            | DesktopAction::KeyDown { .. }
            | DesktopAction::KeyUp { .. } => self.keyboard,
        }
    }
}

/// Failure reported by an input backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputError {
    /// No usable display connection or input extension is available.
    Unavailable(String),
    /// The action is valid, but this backend does not implement it.
    Unsupported {
        action: &'static str,
        reason: String,
    },
    /// Cancellation was observed before or during input generation.
    Cancelled,
    /// The backend attempted the action but generating input failed.
    Failure(String),
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(reason) => write!(f, "input backend unavailable: {reason}"),
            Self::Unsupported { action, reason } => {
                write!(f, "input action {action} is not supported: {reason}")
            }
            Self::Cancelled => write!(f, "input action was cancelled"),
            Self::Failure(reason) => write!(f, "input backend failed: {reason}"),
        }
    }
}

impl std::error::Error for InputError {}

impl From<Cancelled> for InputError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// A real desktop input backend.
///
/// Implementations hold their own platform handles and perform actions only
/// after the central executor has validated them.
pub trait InputBackend: Send {
    fn capabilities(&self) -> InputCapabilities;
    fn perform(
        &mut self,
        action: &DesktopAction,
        cancel: &CancellationToken,
    ) -> Result<(), InputError>;
}
