//! X11 XTEST input backend.
//!
//! Real pointer and keyboard input through the XTest extension. The XTest
//! library is loaded dynamically so a system without `libXtst.so.6` still
//! launches; in that case the backend simply reports itself unavailable.
//! On a Wayland session (via XWayland) this backend controls X11 applications
//! only and says so in its capability description.

use std::ffi::{c_char, c_int, c_uchar, c_uint, c_ulong, c_void};
use std::time::Duration;

use xkeysym::{key, Keysym};

use crate::control::action::{
    ClickCount, DesktopAction, Key, KeyChord, Modifiers, MouseButton, NamedKey,
};
use crate::control::backend::{InputBackend, InputCapabilities, InputError};
use crate::control::cancellation::CancellationToken;

type XDisplay = c_void;
type XKeySym = c_ulong;
type XKeyCode = c_uchar;

// libX11 is already linked by `platform::x11`, so these symbols are available
// throughout the crate without a second link attribute.
unsafe extern "C" {
    fn XOpenDisplay(name: *const c_char) -> *mut XDisplay;
    fn XCloseDisplay(display: *mut XDisplay) -> c_int;
    fn XDefaultScreen(display: *mut XDisplay) -> c_int;
    fn XSync(display: *mut XDisplay, discard: c_int) -> c_int;
    fn XKeysymToKeycode(display: *mut XDisplay, keysym: XKeySym) -> XKeyCode;
    fn XkbKeycodeToKeysym(
        display: *mut XDisplay,
        keycode: XKeyCode,
        group: c_int,
        level: c_int,
    ) -> XKeySym;
    fn XDisplayKeycodes(display: *mut XDisplay, min: *mut c_int, max: *mut c_int) -> c_int;
    fn XGetKeyboardMapping(
        display: *mut XDisplay,
        first: XKeyCode,
        count: c_int,
        keysyms_per: *mut c_int,
    ) -> *mut XKeySym;
    fn XChangeKeyboardMapping(
        display: *mut XDisplay,
        first: XKeyCode,
        keysyms_per: c_int,
        keysyms: *const XKeySym,
        num_codes: c_int,
    ) -> c_int;
    fn XFree(ptr: *mut c_void) -> c_int;
}

type QueryExtensionFn =
    unsafe extern "C" fn(*mut XDisplay, *mut c_int, *mut c_int, *mut c_int, *mut c_int) -> c_int;
type FakeMotionFn = unsafe extern "C" fn(*mut XDisplay, c_int, c_int, c_int, c_ulong) -> c_int;
type FakeRelativeMotionFn = unsafe extern "C" fn(*mut XDisplay, c_int, c_int, c_ulong) -> c_int;
type FakeButtonFn = unsafe extern "C" fn(*mut XDisplay, c_uint, c_int, c_ulong) -> c_int;
type FakeKeyFn = unsafe extern "C" fn(*mut XDisplay, c_uint, c_int, c_ulong) -> c_int;

struct XTestLib {
    _library: libloading::Library,
    query_extension: QueryExtensionFn,
    fake_motion: FakeMotionFn,
    fake_relative_motion: FakeRelativeMotionFn,
    fake_button: FakeButtonFn,
    fake_key: FakeKeyFn,
}

unsafe fn load_xtest() -> Result<XTestLib, InputError> {
    let library = unsafe { libloading::Library::new("libXtst.so.6") }
        .map_err(|err| InputError::Unavailable(format!("cannot load libXtst.so.6: {err}")))?;
    unsafe {
        let query_extension = *library
            .get::<QueryExtensionFn>(b"XTestQueryExtension\0")
            .map_err(|err| InputError::Unavailable(format!("XTestQueryExtension: {err}")))?;
        let fake_motion = *library
            .get::<FakeMotionFn>(b"XTestFakeMotionEvent\0")
            .map_err(|err| InputError::Unavailable(format!("XTestFakeMotionEvent: {err}")))?;
        let fake_relative_motion = *library
            .get::<FakeRelativeMotionFn>(b"XTestFakeRelativeMotionEvent\0")
            .map_err(|err| {
                InputError::Unavailable(format!("XTestFakeRelativeMotionEvent: {err}"))
            })?;
        let fake_button = *library
            .get::<FakeButtonFn>(b"XTestFakeButtonEvent\0")
            .map_err(|err| InputError::Unavailable(format!("XTestFakeButtonEvent: {err}")))?;
        let fake_key = *library
            .get::<FakeKeyFn>(b"XTestFakeKeyEvent\0")
            .map_err(|err| InputError::Unavailable(format!("XTestFakeKeyEvent: {err}")))?;
        Ok(XTestLib {
            _library: library,
            query_extension,
            fake_motion,
            fake_relative_motion,
            fake_button,
            fake_key,
        })
    }
}

/// Owns a dedicated X display connection and drives the XTest extension.
pub struct X11Input {
    display: *mut XDisplay,
    screen: c_int,
    xtst: XTestLib,
    capabilities: InputCapabilities,
}

// A `X11Input` owns its X display connection and is used behind `&mut self`
// from a single worker thread at a time, so moving it across threads is safe.
unsafe impl Send for X11Input {}

impl Drop for X11Input {
    fn drop(&mut self) {
        if !self.display.is_null() {
            unsafe {
                XCloseDisplay(self.display);
            }
        }
    }
}

impl X11Input {
    /// Open the display and verify the XTest extension is available.
    pub fn connect() -> Result<Self, InputError> {
        let xtst = unsafe { load_xtest() }?;
        let display = unsafe { XOpenDisplay(std::ptr::null()) };
        if display.is_null() {
            return Err(InputError::Unavailable(
                "cannot open an X11 display".to_string(),
            ));
        }
        let screen = unsafe { XDefaultScreen(display) };
        let (mut event_base, mut error_base, mut major, mut minor) = (0, 0, 0, 0);
        let available = unsafe {
            (xtst.query_extension)(
                display,
                &mut event_base,
                &mut error_base,
                &mut major,
                &mut minor,
            )
        };
        if available == 0 {
            unsafe {
                XCloseDisplay(display);
            }
            return Err(InputError::Unavailable(
                "XTest extension is not available".to_string(),
            ));
        }
        Ok(Self {
            display,
            screen,
            xtst,
            capabilities: InputCapabilities {
                pointer: true,
                pointer_absolute: true,
                keyboard: true,
                text_entry: true,
                horizontal_scroll: true,
                description: Self::description(),
            },
        })
    }

    fn description() -> String {
        if crate::platform::is_wayland_session() {
            "X11 XTEST (XWayland: controls X11 applications only)".to_string()
        } else {
            "X11 XTEST".to_string()
        }
    }

    fn sync(&self) {
        unsafe {
            XSync(self.display, 0);
        }
    }

    fn move_pointer(&self, x: i32, y: i32) {
        unsafe {
            (self.xtst.fake_motion)(self.display, self.screen, x, y, 0);
        }
        self.sync();
    }

    fn move_pointer_relative(&self, dx: i32, dy: i32) {
        unsafe {
            (self.xtst.fake_relative_motion)(self.display, dx, dy, 0);
        }
        self.sync();
    }

    fn button(&self, button: u32, pressed: bool) {
        unsafe {
            (self.xtst.fake_button)(self.display, button, pressed as c_int, 0);
        }
    }

    fn key(&self, keycode: u32, pressed: bool) {
        unsafe {
            (self.xtst.fake_key)(self.display, keycode, pressed as c_int, 0);
        }
    }

    fn button_number(button: MouseButton) -> u32 {
        match button {
            MouseButton::Left => 1,
            MouseButton::Middle => 2,
            MouseButton::Right => 3,
        }
    }

    fn click_button(&self, button: MouseButton) {
        let number = Self::button_number(button);
        self.button(number, true);
        self.button(number, false);
        self.sync();
    }

    fn scroll(
        &self,
        delta_x: i32,
        delta_y: i32,
        cancel: &CancellationToken,
    ) -> Result<(), InputError> {
        // X11 wheel buttons: 4 = up, 5 = down, 6 = left, 7 = right.
        let mut clicks: Vec<(u32, i32)> = Vec::new();
        if delta_y > 0 {
            clicks.push((4, delta_y));
        } else if delta_y < 0 {
            clicks.push((5, -delta_y));
        }
        if delta_x > 0 {
            clicks.push((7, delta_x));
        } else if delta_x < 0 {
            clicks.push((6, -delta_x));
        }
        for (button, steps) in clicks {
            for _ in 0..steps {
                cancel.check()?;
                self.button(button, true);
                self.button(button, false);
            }
        }
        self.sync();
        Ok(())
    }

    /// Resolve a key to its current keycode and any implicit modifiers, or
    /// `None` when the keysym is not present in the current layout.
    fn keycode_for_keysym(&self, keysym: XKeySym) -> Option<(u32, bool, bool)> {
        let keycode = unsafe { XKeysymToKeycode(self.display, keysym) };
        if keycode == 0 {
            return None;
        }
        for level in 0..4 {
            let candidate = unsafe { XkbKeycodeToKeysym(self.display, keycode, 0, level) };
            if candidate == keysym {
                let shift = matches!(level, 1 | 3);
                let alt_gr = matches!(level, 2 | 3);
                return Some((keycode as u32, shift, alt_gr));
            }
        }
        Some((keycode as u32, false, false))
    }

    /// Temporarily bind an unmapped keysym to a spare keycode so it can be
    /// typed, restoring the original mapping when the returned guard drops.
    fn temporary_mapping(&self, keysym: XKeySym) -> Result<TemporaryMapping, InputError> {
        let (mut min, mut max) = (0i32, 0i32);
        unsafe {
            XDisplayKeycodes(self.display, &mut min, &mut max);
        }
        let count = max - min + 1;
        if count <= 0 {
            return Err(InputError::Failure("no keycodes are available".to_string()));
        }
        let mut per = 0i32;
        let mapping =
            unsafe { XGetKeyboardMapping(self.display, min as XKeyCode, count, &mut per) };
        if mapping.is_null() || per <= 0 {
            return Err(InputError::Failure(
                "cannot read the keyboard mapping".to_string(),
            ));
        }

        let chosen = (0..count as usize).find(|&index| {
            (0..per as usize)
                .all(|level| unsafe { *mapping.add(index * per as usize + level) } == 0)
        });

        let Some(index) = chosen else {
            unsafe {
                XFree(mapping as *mut c_void);
            }
            return Err(InputError::Unsupported {
                action: "type_text",
                reason: "no spare keycode is available for this character".to_string(),
            });
        };

        let keycode = (min + index as i32) as u32;
        let original = unsafe {
            std::slice::from_raw_parts(mapping.add(index * per as usize), per as usize).to_vec()
        };
        unsafe {
            XFree(mapping as *mut c_void);
        }

        let changed =
            unsafe { XChangeKeyboardMapping(self.display, keycode as XKeyCode, 1, &keysym, 1) };
        if changed == 0 {
            return Err(InputError::Failure(
                "cannot rebind a spare keycode".to_string(),
            ));
        }
        self.sync();
        Ok(TemporaryMapping {
            display: self.display,
            keycode,
            keysyms_per: per,
            original,
        })
    }

    fn direct_resolution(&self, key: Key) -> Option<(u32, bool, bool)> {
        self.keycode_for_keysym(key_keysym(key)?)
    }

    fn key_plan(&self, key: Key) -> Result<KeyPlan, InputError> {
        let keysym =
            key_keysym(key).ok_or_else(|| InputError::Failure(format!("no keysym for {key:?}")))?;
        if let Some((keycode, shift, alt_gr)) = self.keycode_for_keysym(keysym) {
            return Ok(KeyPlan {
                keycode,
                shift,
                alt_gr,
                _temporary: None,
            });
        }
        let temporary = self.temporary_mapping(keysym)?;
        let keycode = temporary.keycode;
        Ok(KeyPlan {
            keycode,
            shift: false,
            alt_gr: false,
            _temporary: Some(temporary),
        })
    }

    fn press_modifiers(
        &self,
        chord: Modifiers,
        shift: bool,
        alt_gr: bool,
    ) -> Result<(), InputError> {
        for keysym in modifier_sequence(chord, shift, alt_gr) {
            let keycode = self
                .keycode_for_keysym(keysym)
                .map(|(keycode, _, _)| keycode)
                .ok_or_else(|| {
                    InputError::Failure(format!("cannot map modifier keysym {keysym:#x}"))
                })?;
            self.key(keycode, true);
        }
        Ok(())
    }

    fn release_modifiers(
        &self,
        chord: Modifiers,
        shift: bool,
        alt_gr: bool,
    ) -> Result<(), InputError> {
        for keysym in modifier_sequence(chord, shift, alt_gr).into_iter().rev() {
            let keycode = self
                .keycode_for_keysym(keysym)
                .map(|(keycode, _, _)| keycode)
                .ok_or_else(|| {
                    InputError::Failure(format!("cannot map modifier keysym {keysym:#x}"))
                })?;
            self.key(keycode, false);
        }
        Ok(())
    }

    fn tap_chord(&self, chord: KeyChord) -> Result<(), InputError> {
        let plan = self.key_plan(chord.key)?;
        let shift = chord.modifiers.shift || plan.shift;
        let alt_gr = plan.alt_gr;
        self.press_modifiers(chord.modifiers, shift, alt_gr)?;
        self.key(plan.keycode, true);
        self.key(plan.keycode, false);
        self.release_modifiers(chord.modifiers, shift, alt_gr)?;
        self.sync();
        Ok(())
    }

    fn hold_chord(&self, chord: KeyChord, press: bool) -> Result<(), InputError> {
        let (keycode, implicit_shift, alt_gr) =
            self.direct_resolution(chord.key)
                .ok_or_else(|| InputError::Unsupported {
                    action: if press { "key_down" } else { "key_up" },
                    reason: "key is not present in the current keyboard layout".to_string(),
                })?;
        let shift = chord.modifiers.shift || implicit_shift;
        if press {
            self.press_modifiers(chord.modifiers, shift, alt_gr)?;
            self.key(keycode, true);
        } else {
            self.key(keycode, false);
            self.release_modifiers(chord.modifiers, shift, alt_gr)?;
        }
        self.sync();
        Ok(())
    }

    fn type_text(&self, text: &str, cancel: &CancellationToken) -> Result<(), InputError> {
        for ch in text.chars() {
            cancel.check()?;
            match ch {
                '\n' | '\r' => {
                    self.tap_chord(KeyChord::key(Key::Named(NamedKey::Enter)))?;
                }
                '\t' => {
                    self.tap_chord(KeyChord::key(Key::Named(NamedKey::Tab)))?;
                }
                _ => {
                    let plan = self.key_plan(Key::Char(ch))?;
                    self.press_modifiers(Modifiers::NONE, plan.shift, plan.alt_gr)?;
                    self.key(plan.keycode, true);
                    self.key(plan.keycode, false);
                    self.release_modifiers(Modifiers::NONE, plan.shift, plan.alt_gr)?;
                    self.sync();
                }
            }
        }
        Ok(())
    }
}

impl InputBackend for X11Input {
    fn capabilities(&self) -> InputCapabilities {
        self.capabilities.clone()
    }

    fn perform(
        &mut self,
        action: &DesktopAction,
        cancel: &CancellationToken,
    ) -> Result<(), InputError> {
        match action {
            DesktopAction::PointerMove { x, y } => {
                cancel.check()?;
                self.move_pointer(*x, *y);
            }
            DesktopAction::PointerMoveRelative { dx, dy } => {
                cancel.check()?;
                self.move_pointer_relative(*dx, *dy);
            }
            DesktopAction::PointerClick {
                x,
                y,
                button,
                count,
            } => {
                cancel.check()?;
                self.move_pointer(*x, *y);
                let presses = match count {
                    ClickCount::Single => 1,
                    ClickCount::Double => 2,
                };
                for press in 0..presses {
                    cancel.check()?;
                    self.click_button(*button);
                    if press + 1 < presses {
                        std::thread::sleep(Duration::from_millis(30));
                    }
                }
            }
            DesktopAction::PointerDown { button } => {
                cancel.check()?;
                let number = Self::button_number(*button);
                self.button(number, true);
                self.sync();
            }
            DesktopAction::PointerUp { button } => {
                cancel.check()?;
                let number = Self::button_number(*button);
                self.button(number, false);
                self.sync();
            }
            DesktopAction::Scroll { delta_x, delta_y } => {
                self.scroll(*delta_x, *delta_y, cancel)?;
            }
            DesktopAction::TypeText { text } => {
                self.type_text(text, cancel)?;
            }
            DesktopAction::KeyPress { chord } => {
                cancel.check()?;
                self.tap_chord(*chord)?;
            }
            DesktopAction::KeyDown { chord } => {
                cancel.check()?;
                self.hold_chord(*chord, true)?;
            }
            DesktopAction::KeyUp { chord } => {
                cancel.check()?;
                self.hold_chord(*chord, false)?;
            }
            DesktopAction::Wait { .. } => {}
        }
        Ok(())
    }
}

struct KeyPlan {
    keycode: u32,
    shift: bool,
    alt_gr: bool,
    _temporary: Option<TemporaryMapping>,
}

/// Restores a keyboard mapping that was temporarily rebound for a character.
struct TemporaryMapping {
    display: *mut XDisplay,
    keycode: u32,
    keysyms_per: c_int,
    original: Vec<XKeySym>,
}

impl Drop for TemporaryMapping {
    fn drop(&mut self) {
        if !self.display.is_null()
            && self.keysyms_per > 0
            && self.original.len() == self.keysyms_per as usize
        {
            unsafe {
                XChangeKeyboardMapping(
                    self.display,
                    self.keycode as XKeyCode,
                    self.keysyms_per,
                    self.original.as_ptr(),
                    1,
                );
                XSync(self.display, 0);
            }
        }
    }
}

fn key_keysym(key: Key) -> Option<XKeySym> {
    match key {
        Key::Named(named) => Some(named_keysym(named)),
        Key::Char(ch) if !ch.is_control() => {
            let keysym = Keysym::from_char(ch).raw();
            if keysym == 0 {
                None
            } else {
                Some(keysym as XKeySym)
            }
        }
        Key::Char(_) => None,
    }
}

fn named_keysym(key: NamedKey) -> XKeySym {
    let raw: u32 = match key {
        NamedKey::Enter => key::Return,
        NamedKey::Tab => key::Tab,
        NamedKey::Escape => key::Escape,
        NamedKey::Backspace => key::BackSpace,
        NamedKey::Delete => key::Delete,
        NamedKey::Space => key::space,
        NamedKey::ArrowUp => key::Up,
        NamedKey::ArrowDown => key::Down,
        NamedKey::ArrowLeft => key::Left,
        NamedKey::ArrowRight => key::Right,
        NamedKey::Home => key::Home,
        NamedKey::End => key::End,
        NamedKey::PageUp => key::Page_Up,
        NamedKey::PageDown => key::Page_Down,
        NamedKey::F1 => key::F1,
        NamedKey::F2 => key::F2,
        NamedKey::F3 => key::F3,
        NamedKey::F4 => key::F4,
        NamedKey::F5 => key::F5,
        NamedKey::F6 => key::F6,
        NamedKey::F7 => key::F7,
        NamedKey::F8 => key::F8,
        NamedKey::F9 => key::F9,
        NamedKey::F10 => key::F10,
        NamedKey::F11 => key::F11,
        NamedKey::F12 => key::F12,
    };
    raw as XKeySym
}

fn modifier_sequence(chord: Modifiers, shift: bool, alt_gr: bool) -> Vec<XKeySym> {
    let mut sequence = Vec::new();
    if chord.ctrl {
        sequence.push(key::Control_L as XKeySym);
    }
    if chord.alt {
        sequence.push(key::Alt_L as XKeySym);
    }
    if shift {
        sequence.push(key::Shift_L as XKeySym);
    }
    if chord.super_key {
        sequence.push(key::Super_L as XKeySym);
    }
    if alt_gr {
        sequence.push(key::ISO_Level3_Shift as XKeySym);
    }
    sequence
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_keysyms_are_stable() {
        assert_eq!(named_keysym(NamedKey::Enter), key::Return as XKeySym);
        assert_eq!(named_keysym(NamedKey::Tab), key::Tab as XKeySym);
        assert_eq!(named_keysym(NamedKey::Escape), key::Escape as XKeySym);
        assert_eq!(named_keysym(NamedKey::Space), key::space as XKeySym);
        assert_eq!(named_keysym(NamedKey::F12), key::F12 as XKeySym);
    }

    #[test]
    fn ascii_characters_map_to_their_keysym() {
        assert_eq!(key_keysym(Key::Char('a')), Some(0x61));
        assert_eq!(key_keysym(Key::Char('Z')), Some(0x5a));
        assert_eq!(key_keysym(Key::Char(' ')), Some(0x20));
    }

    #[test]
    fn control_characters_have_no_keysym() {
        assert_eq!(key_keysym(Key::Char('\n')), None);
        assert_eq!(key_keysym(Key::Char('\0')), None);
    }

    #[test]
    fn modifier_sequence_order_is_deterministic() {
        let modifiers = Modifiers {
            ctrl: true,
            alt: true,
            shift: true,
            super_key: true,
        };
        let sequence = modifier_sequence(modifiers, true, true);
        assert_eq!(
            sequence,
            vec![
                key::Control_L as XKeySym,
                key::Alt_L as XKeySym,
                key::Shift_L as XKeySym,
                key::Super_L as XKeySym,
                key::ISO_Level3_Shift as XKeySym,
            ]
        );
    }
}
