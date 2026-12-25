//! Permission categories and granted sets for desktop control.
//!
//! The executor checks these permissions before any backend sees an action.
//! A denied action is rejected without generating input events.

use std::fmt;

use super::action::DesktopAction;

/// A category of desktop control that must be granted by policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Permission {
    /// Moving the pointer, clicking, pressing mouse buttons and scrolling.
    Pointer,
    /// Pressing, holding and releasing keyboard keys or shortcuts.
    Keyboard,
    /// Typing text into the focused application.
    TextEntry,
}

impl Permission {
    pub fn label(self) -> &'static str {
        match self {
            Self::Pointer => "pointer control",
            Self::Keyboard => "keyboard control",
            Self::TextEntry => "text entry",
        }
    }
}

/// Error returned when policy does not grant the permission an action needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PermissionDenied {
    pub permission: Permission,
}

impl fmt::Display for PermissionDenied {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "permission denied: {} is not granted",
            self.permission.label()
        )
    }
}

impl std::error::Error for PermissionDenied {}

/// Granted desktop-control permissions. `none()` denies everything;
/// `all()` grants pointer, keyboard and text entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PermissionSet {
    pointer: bool,
    keyboard: bool,
    text_entry: bool,
}

impl PermissionSet {
    pub const fn none() -> Self {
        Self {
            pointer: false,
            keyboard: false,
            text_entry: false,
        }
    }

    pub const fn all() -> Self {
        Self {
            pointer: true,
            keyboard: true,
            text_entry: true,
        }
    }

    pub const fn pointer(mut self, granted: bool) -> Self {
        self.pointer = granted;
        self
    }

    pub const fn keyboard(mut self, granted: bool) -> Self {
        self.keyboard = granted;
        self
    }

    pub const fn text_entry(mut self, granted: bool) -> Self {
        self.text_entry = granted;
        self
    }

    pub const fn grants(self, permission: Permission) -> bool {
        match permission {
            Permission::Pointer => self.pointer,
            Permission::Keyboard => self.keyboard,
            Permission::TextEntry => self.text_entry,
        }
    }

    /// Permission required by `action`, if any. `Wait` needs no permission.
    pub fn required_for(action: &DesktopAction) -> Option<Permission> {
        match action {
            DesktopAction::PointerMove { .. }
            | DesktopAction::PointerMoveRelative { .. }
            | DesktopAction::PointerClick { .. }
            | DesktopAction::PointerDown { .. }
            | DesktopAction::PointerUp { .. }
            | DesktopAction::Scroll { .. } => Some(Permission::Pointer),
            DesktopAction::TypeText { .. } => Some(Permission::TextEntry),
            DesktopAction::KeyPress { .. }
            | DesktopAction::KeyDown { .. }
            | DesktopAction::KeyUp { .. } => Some(Permission::Keyboard),
            DesktopAction::Wait { .. } => None,
        }
    }

    pub fn check(self, action: &DesktopAction) -> Result<(), PermissionDenied> {
        match Self::required_for(action) {
            Some(permission) if !self.grants(permission) => Err(PermissionDenied { permission }),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::action::{ClickCount, Key, KeyChord, MouseButton};

    #[test]
    fn none_denies_every_control_action_but_allows_wait() {
        let set = PermissionSet::none();
        let click = DesktopAction::PointerClick {
            x: 1,
            y: 2,
            button: MouseButton::Left,
            count: ClickCount::Single,
        };
        assert_eq!(
            set.check(&click),
            Err(PermissionDenied {
                permission: Permission::Pointer
            })
        );
        let key = DesktopAction::KeyPress {
            chord: KeyChord::key(Key::Char('a')),
        };
        assert_eq!(
            set.check(&key),
            Err(PermissionDenied {
                permission: Permission::Keyboard
            })
        );
        let text = DesktopAction::TypeText {
            text: "hello".to_string(),
        };
        assert_eq!(
            set.check(&text),
            Err(PermissionDenied {
                permission: Permission::TextEntry
            })
        );
        assert_eq!(set.check(&DesktopAction::Wait { milliseconds: 10 }), Ok(()));
    }

    #[test]
    fn individual_permissions_are_independent() {
        let pointer_only = PermissionSet::none().pointer(true);
        assert_eq!(
            pointer_only.check(&DesktopAction::PointerMove { x: 0, y: 0 }),
            Ok(())
        );
        assert_eq!(
            pointer_only.check(&DesktopAction::Scroll {
                delta_x: 0,
                delta_y: 1
            }),
            Ok(())
        );
        assert!(pointer_only
            .check(&DesktopAction::KeyDown {
                chord: KeyChord::key(Key::Char('x'))
            })
            .is_err());
        assert!(pointer_only
            .check(&DesktopAction::TypeText {
                text: "x".to_string()
            })
            .is_err());

        let text_only = PermissionSet::none().text_entry(true);
        assert_eq!(
            text_only.check(&DesktopAction::TypeText {
                text: "x".to_string()
            }),
            Ok(())
        );
        assert!(text_only
            .check(&DesktopAction::KeyPress {
                chord: KeyChord::key(Key::Char('x'))
            })
            .is_err());
    }

    #[test]
    fn all_grants_every_action() {
        let set = PermissionSet::all();
        assert_eq!(
            set.check(&DesktopAction::PointerUp {
                button: MouseButton::Right
            }),
            Ok(())
        );
        assert_eq!(
            set.check(&DesktopAction::KeyUp {
                chord: KeyChord::key(Key::Char('x'))
            }),
            Ok(())
        );
        assert_eq!(
            set.check(&DesktopAction::TypeText {
                text: "x".to_string()
            }),
            Ok(())
        );
    }
}
