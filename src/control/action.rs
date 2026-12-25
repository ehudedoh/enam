//! Validated, structured desktop actions.
//!
//! Desktop control never accepts raw shell commands or unparsed key strings.
//! Callers build typed [`DesktopAction`] values, which are validated before a
//! backend is allowed to execute them.

use std::fmt;

/// Maximum number of characters accepted in one `TypeText` action.
pub const MAX_TYPE_TEXT_CHARS: usize = 4096;
/// Upper bound for a single wait step, keeping every action responsive to
/// cancellation within a bounded time.
pub const MAX_WAIT_MS: u64 = 60_000;
/// Maximum wheel steps per axis in a single scroll action.
pub const MAX_SCROLL_STEPS: i32 = 100;
/// Maximum relative pointer movement per axis.
pub const MAX_RELATIVE_DELTA: i32 = 10_000;

/// Physical mouse button.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Middle,
    Right,
}

impl MouseButton {
    pub fn label(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Middle => "middle",
            Self::Right => "right",
        }
    }
}

/// Whether a click is sent once or as a double click.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClickCount {
    Single,
    Double,
}

/// Non-character keys with stable, layout-independent meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NamedKey {
    Enter,
    Tab,
    Escape,
    Backspace,
    Delete,
    Space,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    Home,
    End,
    PageUp,
    PageDown,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
}

impl NamedKey {
    pub fn label(self) -> &'static str {
        match self {
            Self::Enter => "Enter",
            Self::Tab => "Tab",
            Self::Escape => "Escape",
            Self::Backspace => "Backspace",
            Self::Delete => "Delete",
            Self::Space => "Space",
            Self::ArrowUp => "ArrowUp",
            Self::ArrowDown => "ArrowDown",
            Self::ArrowLeft => "ArrowLeft",
            Self::ArrowRight => "ArrowRight",
            Self::Home => "Home",
            Self::End => "End",
            Self::PageUp => "PageUp",
            Self::PageDown => "PageDown",
            Self::F1 => "F1",
            Self::F2 => "F2",
            Self::F3 => "F3",
            Self::F4 => "F4",
            Self::F5 => "F5",
            Self::F6 => "F6",
            Self::F7 => "F7",
            Self::F8 => "F8",
            Self::F9 => "F9",
            Self::F10 => "F10",
            Self::F11 => "F11",
            Self::F12 => "F12",
        }
    }
}

/// A single logical key: either a printable character or a named key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Char(char),
    Named(NamedKey),
}

impl Key {
    pub fn is_valid(self) -> bool {
        match self {
            Self::Char(ch) => !ch.is_control(),
            Self::Named(_) => true,
        }
    }
}

/// Modifier keys held during a keyboard chord.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Modifiers {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub super_key: bool,
}

impl Modifiers {
    pub const NONE: Self = Self {
        ctrl: false,
        alt: false,
        shift: false,
        super_key: false,
    };

    pub fn ctrl() -> Self {
        Self {
            ctrl: true,
            ..Self::NONE
        }
    }

    pub fn alt() -> Self {
        Self {
            alt: true,
            ..Self::NONE
        }
    }

    pub fn shift() -> Self {
        Self {
            shift: true,
            ..Self::NONE
        }
    }

    pub fn super_key() -> Self {
        Self {
            super_key: true,
            ..Self::NONE
        }
    }

    pub fn any(self) -> bool {
        self != Self::NONE
    }
}

/// A key together with optional modifiers, for example Ctrl+C.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyChord {
    pub modifiers: Modifiers,
    pub key: Key,
}

impl KeyChord {
    pub fn key(key: Key) -> Self {
        Self {
            modifiers: Modifiers::NONE,
            key,
        }
    }

    pub fn new(modifiers: Modifiers, key: Key) -> Self {
        Self { modifiers, key }
    }
}

/// Every desktop action the assistant may request.
///
/// Coordinates are desktop pixels in the screen coordinate space validated by
/// [`crate::control::geometry::ScreenGeometry`]. Scroll deltas are wheel steps:
/// positive `delta_y` scrolls up, positive `delta_x` scrolls right.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DesktopAction {
    PointerMove {
        x: i32,
        y: i32,
    },
    PointerMoveRelative {
        dx: i32,
        dy: i32,
    },
    PointerClick {
        x: i32,
        y: i32,
        button: MouseButton,
        count: ClickCount,
    },
    PointerDown {
        button: MouseButton,
    },
    PointerUp {
        button: MouseButton,
    },
    Scroll {
        delta_x: i32,
        delta_y: i32,
    },
    TypeText {
        text: String,
    },
    KeyPress {
        chord: KeyChord,
    },
    KeyDown {
        chord: KeyChord,
    },
    KeyUp {
        chord: KeyChord,
    },
    Wait {
        milliseconds: u64,
    },
}

/// Validation failure for an action before any input is generated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionError {
    EmptyText,
    TextTooLong {
        length: usize,
        max: usize,
    },
    InvalidTextCharacter(char),
    InvalidKeyCharacter(char),
    WaitTooLong {
        milliseconds: u64,
        max: u64,
    },
    ScrollTooLarge {
        delta_x: i32,
        delta_y: i32,
        max: i32,
    },
    RelativeMoveTooLarge {
        dx: i32,
        dy: i32,
        max: i32,
    },
}

impl fmt::Display for ActionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyText => write!(f, "text to type must not be empty"),
            Self::TextTooLong { length, max } => {
                write!(f, "text has {length} characters, maximum is {max}")
            }
            Self::InvalidTextCharacter(ch) => {
                write!(
                    f,
                    "text contains unsupported control character U+{:04X}",
                    *ch as u32
                )
            }
            Self::InvalidKeyCharacter(ch) => {
                write!(
                    f,
                    "key character U+{:04X} is a control character",
                    *ch as u32
                )
            }
            Self::WaitTooLong { milliseconds, max } => {
                write!(f, "wait of {milliseconds} ms exceeds the {max} ms limit")
            }
            Self::ScrollTooLarge {
                delta_x,
                delta_y,
                max,
            } => write!(
                f,
                "scroll ({delta_x}, {delta_y}) exceeds the {max}-step per-axis limit"
            ),
            Self::RelativeMoveTooLarge { dx, dy, max } => write!(
                f,
                "relative movement ({dx}, {dy}) exceeds the {max} px per-axis limit"
            ),
        }
    }
}

impl std::error::Error for ActionError {}

fn is_valid_key(key: Key) -> bool {
    key.is_valid()
}

impl DesktopAction {
    /// Short action name used in diagnostics and error messages.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::PointerMove { .. } => "pointer_move",
            Self::PointerMoveRelative { .. } => "pointer_move_relative",
            Self::PointerClick { .. } => "pointer_click",
            Self::PointerDown { .. } => "pointer_down",
            Self::PointerUp { .. } => "pointer_up",
            Self::Scroll { .. } => "scroll",
            Self::TypeText { .. } => "type_text",
            Self::KeyPress { .. } => "key_press",
            Self::KeyDown { .. } => "key_down",
            Self::KeyUp { .. } => "key_up",
            Self::Wait { .. } => "wait",
        }
    }

    /// Validate intrinsic constraints; coordinates are validated separately
    /// against the live [`crate::control::geometry::ScreenGeometry`].
    pub fn validate(&self) -> Result<(), ActionError> {
        match self {
            Self::PointerMove { .. }
            | Self::PointerClick { .. }
            | Self::PointerDown { .. }
            | Self::PointerUp { .. } => Ok(()),
            Self::PointerMoveRelative { dx, dy } => {
                if dx.unsigned_abs() > MAX_RELATIVE_DELTA as u32
                    || dy.unsigned_abs() > MAX_RELATIVE_DELTA as u32
                {
                    return Err(ActionError::RelativeMoveTooLarge {
                        dx: *dx,
                        dy: *dy,
                        max: MAX_RELATIVE_DELTA,
                    });
                }
                Ok(())
            }
            Self::Scroll { delta_x, delta_y } => {
                if delta_x.unsigned_abs() > MAX_SCROLL_STEPS as u32
                    || delta_y.unsigned_abs() > MAX_SCROLL_STEPS as u32
                {
                    return Err(ActionError::ScrollTooLarge {
                        delta_x: *delta_x,
                        delta_y: *delta_y,
                        max: MAX_SCROLL_STEPS,
                    });
                }
                Ok(())
            }
            Self::TypeText { text } => {
                if text.is_empty() {
                    return Err(ActionError::EmptyText);
                }
                let length = text.chars().count();
                if length > MAX_TYPE_TEXT_CHARS {
                    return Err(ActionError::TextTooLong {
                        length,
                        max: MAX_TYPE_TEXT_CHARS,
                    });
                }
                for ch in text.chars() {
                    if ch.is_control() && !matches!(ch, '\n' | '\r' | '\t') {
                        return Err(ActionError::InvalidTextCharacter(ch));
                    }
                }
                Ok(())
            }
            Self::KeyPress { chord } | Self::KeyDown { chord } | Self::KeyUp { chord } => {
                if let Key::Char(ch) = chord.key {
                    if !is_valid_key(chord.key) {
                        return Err(ActionError::InvalidKeyCharacter(ch));
                    }
                }
                Ok(())
            }
            Self::Wait { milliseconds } => {
                if *milliseconds > MAX_WAIT_MS {
                    return Err(ActionError::WaitTooLong {
                        milliseconds: *milliseconds,
                        max: MAX_WAIT_MS,
                    });
                }
                Ok(())
            }
        }
    }
}

impl fmt::Display for DesktopAction {
    /// Human-readable summary suitable for the pill's current-action line.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PointerMove { x, y } => write!(f, "Move pointer to ({x}, {y})"),
            Self::PointerMoveRelative { dx, dy } => {
                write!(f, "Move pointer by ({dx}, {dy})")
            }
            Self::PointerClick {
                x,
                y,
                button,
                count,
            } => {
                let click = match count {
                    ClickCount::Single => "Click",
                    ClickCount::Double => "Double-click",
                };
                write!(f, "{click} {} at ({x}, {y})", button.label())
            }
            Self::PointerDown { button } => write!(f, "Press {} button", button.label()),
            Self::PointerUp { button } => write!(f, "Release {} button", button.label()),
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
            Self::KeyPress { chord } => write!(f, "Press {}", chord_label(*chord)),
            Self::KeyDown { chord } => write!(f, "Hold {}", chord_label(*chord)),
            Self::KeyUp { chord } => write!(f, "Release {}", chord_label(*chord)),
            Self::Wait { milliseconds } => write!(f, "Wait {milliseconds} ms"),
        }
    }
}

fn chord_label(chord: KeyChord) -> String {
    let mut parts = Vec::new();
    if chord.modifiers.ctrl {
        parts.push("Ctrl".to_string());
    }
    if chord.modifiers.alt {
        parts.push("Alt".to_string());
    }
    if chord.modifiers.shift {
        parts.push("Shift".to_string());
    }
    if chord.modifiers.super_key {
        parts.push("Super".to_string());
    }
    match chord.key {
        Key::Char(ch) => parts.push(ch.to_string()),
        Key::Named(key) => parts.push(key.label().to_string()),
    }
    parts.join("+")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chord(modifiers: Modifiers, key: Key) -> KeyChord {
        KeyChord::new(modifiers, key)
    }

    #[test]
    fn valid_actions_pass_validation() {
        let actions = [
            DesktopAction::PointerMove { x: 10, y: 20 },
            DesktopAction::PointerMoveRelative { dx: -100, dy: 50 },
            DesktopAction::PointerClick {
                x: 5,
                y: 6,
                button: MouseButton::Left,
                count: ClickCount::Double,
            },
            DesktopAction::PointerDown {
                button: MouseButton::Right,
            },
            DesktopAction::PointerUp {
                button: MouseButton::Middle,
            },
            DesktopAction::Scroll {
                delta_x: 3,
                delta_y: -5,
            },
            DesktopAction::TypeText {
                text: "Hello, world!\n".to_string(),
            },
            DesktopAction::KeyPress {
                chord: chord(Modifiers::ctrl(), Key::Char('c')),
            },
            DesktopAction::KeyDown {
                chord: KeyChord::key(Key::Named(NamedKey::Enter)),
            },
            DesktopAction::KeyUp {
                chord: KeyChord::key(Key::Named(NamedKey::F12)),
            },
            DesktopAction::Wait { milliseconds: 250 },
        ];
        for action in actions {
            assert_eq!(action.validate(), Ok(()), "action: {action:?}");
        }
    }

    #[test]
    fn empty_and_oversized_text_are_rejected() {
        assert_eq!(
            DesktopAction::TypeText {
                text: String::new()
            }
            .validate(),
            Err(ActionError::EmptyText)
        );
        let too_long = "a".repeat(MAX_TYPE_TEXT_CHARS + 1);
        assert_eq!(
            DesktopAction::TypeText { text: too_long }.validate(),
            Err(ActionError::TextTooLong {
                length: MAX_TYPE_TEXT_CHARS + 1,
                max: MAX_TYPE_TEXT_CHARS
            })
        );
        let max = "a".repeat(MAX_TYPE_TEXT_CHARS);
        assert_eq!(DesktopAction::TypeText { text: max }.validate(), Ok(()));
    }

    #[test]
    fn text_control_characters_are_rejected_except_whitespace() {
        assert_eq!(
            DesktopAction::TypeText {
                text: "bad\u{0007}".to_string()
            }
            .validate(),
            Err(ActionError::InvalidTextCharacter('\u{0007}'))
        );
        for text in ["line\n", "tab\t", "carriage\r"] {
            assert_eq!(
                DesktopAction::TypeText {
                    text: text.to_string()
                }
                .validate(),
                Ok(())
            );
        }
    }

    #[test]
    fn key_character_validation_rejects_control_characters() {
        let action = DesktopAction::KeyPress {
            chord: KeyChord::key(Key::Char('\n')),
        };
        assert_eq!(
            action.validate(),
            Err(ActionError::InvalidKeyCharacter('\n'))
        );
        let action = DesktopAction::KeyDown {
            chord: chord(Modifiers::alt(), Key::Named(NamedKey::Tab)),
        };
        assert_eq!(action.validate(), Ok(()));
    }

    #[test]
    fn wait_limit_is_enforced() {
        assert_eq!(
            DesktopAction::Wait {
                milliseconds: MAX_WAIT_MS + 1
            }
            .validate(),
            Err(ActionError::WaitTooLong {
                milliseconds: MAX_WAIT_MS + 1,
                max: MAX_WAIT_MS
            })
        );
    }

    #[test]
    fn scroll_and_relative_move_limits_are_enforced() {
        assert_eq!(
            DesktopAction::Scroll {
                delta_x: 0,
                delta_y: MAX_SCROLL_STEPS + 1
            }
            .validate(),
            Err(ActionError::ScrollTooLarge {
                delta_x: 0,
                delta_y: MAX_SCROLL_STEPS + 1,
                max: MAX_SCROLL_STEPS
            })
        );
        assert_eq!(
            DesktopAction::PointerMoveRelative {
                dx: -MAX_RELATIVE_DELTA - 1,
                dy: 0
            }
            .validate(),
            Err(ActionError::RelativeMoveTooLarge {
                dx: -MAX_RELATIVE_DELTA - 1,
                dy: 0,
                max: MAX_RELATIVE_DELTA
            })
        );
    }

    #[test]
    fn action_summaries_are_descriptive() {
        let shortcut = DesktopAction::KeyPress {
            chord: KeyChord::new(Modifiers::ctrl(), Key::Char('c')),
        };
        assert_eq!(shortcut.to_string(), "Press Ctrl+c");
        let click = DesktopAction::PointerClick {
            x: 100,
            y: 200,
            button: MouseButton::Left,
            count: ClickCount::Double,
        };
        assert_eq!(click.to_string(), "Double-click left at (100, 200)");
        let text = DesktopAction::TypeText {
            text: "hello".to_string(),
        };
        assert_eq!(text.to_string(), "Type \"hello\"");
    }
}
