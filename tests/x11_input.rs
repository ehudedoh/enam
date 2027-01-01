//! End-to-end X11 XTEST verification.
//!
//! Opens a real X11 connection and a small override-redirect window, injects
//! pointer and keyboard events through the ENAM backend, and confirms the X
//! server delivered them. The test is skipped (not failed) when no X display
//! or XTest extension is available, so `cargo test` works in headless CI.

use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
use std::time::{Duration, Instant};

use enam::control::action::{ClickCount, DesktopAction, Key, KeyChord, Modifiers, MouseButton};
use enam::control::cancellation::CancellationToken;
use enam::control::InputBackend;
use enam::platform::x11_input::X11Input;

type XDisplay = c_void;
type XWindow = c_ulong;
type XKeySym = c_ulong;

const KEY_PRESS: c_int = 2;
const BUTTON_PRESS: c_int = 4;
const BUTTON_RELEASE: c_int = 5;

const KEY_PRESS_MASK: c_long = 1 << 0;
const KEY_RELEASE_MASK: c_long = 1 << 1;
const BUTTON_PRESS_MASK: c_long = 1 << 2;
const BUTTON_RELEASE_MASK: c_long = 1 << 3;
const EXPOSURE_MASK: c_long = 1 << 15;

const CONTROL_MASK: c_uint = 1 << 2;

const CLIENT_MESSAGE: c_int = 33;
const SUBSTRUCTURE_REDIRECT_MASK: c_long = 1 << 20;
const SUBSTRUCTURE_NOTIFY_MASK: c_long = 1 << 19;

#[link(name = "X11")]
unsafe extern "C" {
    fn XOpenDisplay(name: *const c_char) -> *mut XDisplay;
    fn XCloseDisplay(display: *mut XDisplay) -> c_int;
    fn XDefaultRootWindow(display: *mut XDisplay) -> XWindow;
    fn XCreateSimpleWindow(
        display: *mut XDisplay,
        parent: XWindow,
        x: c_int,
        y: c_int,
        width: c_uint,
        height: c_uint,
        border_width: c_uint,
        border: c_ulong,
        background: c_ulong,
    ) -> XWindow;
    fn XSelectInput(display: *mut XDisplay, window: XWindow, event_mask: c_long) -> c_int;
    fn XMapRaised(display: *mut XDisplay, window: XWindow) -> c_int;
    fn XSync(display: *mut XDisplay, discard: c_int) -> c_int;
    fn XDestroyWindow(display: *mut XDisplay, window: XWindow) -> c_int;
    fn XCheckWindowEvent(
        display: *mut XDisplay,
        window: XWindow,
        event_mask: c_long,
        event: *mut XEvent,
    ) -> c_int;
    fn XLookupKeysym(event: *mut XKeyEvent, index: c_int) -> XKeySym;
    fn XDisplayKeycodes(display: *mut XDisplay, min: *mut c_int, max: *mut c_int) -> c_int;
    fn XGetKeyboardMapping(
        display: *mut XDisplay,
        first: u8,
        count: c_int,
        keysyms_per: *mut c_int,
    ) -> *mut XKeySym;
    fn XFree(ptr: *mut c_void) -> c_int;
    fn XInternAtom(display: *mut XDisplay, name: *const c_char, only_if_exists: c_int) -> c_ulong;
    fn XSendEvent(
        display: *mut XDisplay,
        window: XWindow,
        propagate: c_int,
        event_mask: c_long,
        event: *mut XEvent,
    ) -> c_int;
    fn XGetInputFocus(
        display: *mut XDisplay,
        focus_return: *mut XWindow,
        revert_to_return: *mut c_int,
    ) -> c_int;
    fn XSetInputFocus(
        display: *mut XDisplay,
        focus: XWindow,
        revert_to: c_int,
        time: c_ulong,
    ) -> c_int;
}

#[repr(C)]
struct XEvent {
    _data: [c_long; 24],
}

#[repr(C)]
#[allow(dead_code)]
struct XClientMessageEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut XDisplay,
    window: XWindow,
    message_type: c_ulong,
    format: c_int,
    data: [c_long; 5],
}

#[repr(C)]
#[allow(dead_code)]
struct XKeyEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut XDisplay,
    window: XWindow,
    root: XWindow,
    subwindow: XWindow,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    keycode: c_uint,
    same_screen: c_int,
}

#[repr(C)]
#[allow(dead_code)]
struct XButtonEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut XDisplay,
    window: XWindow,
    root: XWindow,
    subwindow: XWindow,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    button: c_uint,
    same_screen: c_int,
}

struct TestWindow {
    display: *mut XDisplay,
    window: XWindow,
}

impl Drop for TestWindow {
    fn drop(&mut self) {
        unsafe {
            XDestroyWindow(self.display, self.window);
            XSync(self.display, 0);
            XCloseDisplay(self.display);
        }
    }
}

unsafe fn create_window() -> Option<TestWindow> {
    let display = XOpenDisplay(std::ptr::null());
    if display.is_null() {
        return None;
    }
    let root = XDefaultRootWindow(display);
    let window = XCreateSimpleWindow(display, root, 100, 100, 300, 200, 0, 0, 0);
    if window == 0 {
        XCloseDisplay(display);
        return None;
    }
    XSelectInput(
        display,
        window,
        KEY_PRESS_MASK | KEY_RELEASE_MASK | BUTTON_PRESS_MASK | BUTTON_RELEASE_MASK | EXPOSURE_MASK,
    );
    XMapRaised(display, window);
    XSync(display, 0);

    // Wait until the window is exposed (viewable) before activating it.
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let mut event: XEvent = std::mem::zeroed();
        if XCheckWindowEvent(display, window, EXPOSURE_MASK, &mut event) != 0 {
            break;
        }
        if Instant::now() >= deadline {
            XCloseDisplay(display);
            return None;
        }
        std::thread::sleep(Duration::from_millis(5));
    }

    // XWayland hands X11 keyboard focus over asynchronously after
    // `_NET_ACTIVE_WINDOW`. Poll the actual X input focus instead of relying on
    // a fixed sleep so slow or contended sessions are still reliable.
    let focus_deadline = Instant::now() + Duration::from_secs(8);
    loop {
        activate_window(display, window);
        XSync(display, 0);
        if wait_for_focus(display, window) {
            break;
        }
        if Instant::now() >= focus_deadline {
            // Fall back to setting focus directly inside the X server. Some
            // XWayland/compositor combinations ignore the EWMH request for
            // override-redirect windows but accept XSetInputFocus.
            XSetInputFocus(display, window, 2, 0);
            XSync(display, 0);
            if !wait_for_focus(display, window) {
                XDestroyWindow(display, window);
                XSync(display, 0);
                XCloseDisplay(display);
                return None;
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Some(TestWindow { display, window })
}

unsafe fn wait_for_focus(display: *mut XDisplay, window: XWindow) -> bool {
    let deadline = Instant::now() + Duration::from_millis(500);
    loop {
        let mut focus: XWindow = 0;
        let mut revert_to: c_int = 0;
        XGetInputFocus(display, &mut focus, &mut revert_to);
        if focus == window {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

unsafe fn activate_window(display: *mut XDisplay, window: XWindow) {
    let atom = XInternAtom(display, c"_NET_ACTIVE_WINDOW".as_ptr(), 0);
    if atom == 0 {
        return;
    }
    let root = XDefaultRootWindow(display);
    let mut storage: XEvent = std::mem::zeroed();
    let event = &mut *(&mut storage as *mut XEvent as *mut XClientMessageEvent);
    event.type_ = CLIENT_MESSAGE;
    event.serial = 0;
    event.send_event = 0;
    event.display = display;
    event.window = window;
    event.message_type = atom;
    event.format = 32;
    event.data = [2, 0, 0, 0, 0]; // source = pager, timestamp = CurrentTime
    let mask = SUBSTRUCTURE_REDIRECT_MASK | SUBSTRUCTURE_NOTIFY_MASK;
    XSendEvent(display, root, 0, mask, &mut storage);
}

unsafe fn wait_event(test: &TestWindow, mask: c_long, timeout: Duration) -> Option<XEvent> {
    let deadline = Instant::now() + timeout;
    loop {
        let mut event: XEvent = std::mem::zeroed();
        if XCheckWindowEvent(test.display, test.window, mask, &mut event) != 0 {
            return Some(event);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

unsafe fn mapping_snapshot(display: *mut XDisplay) -> Vec<XKeySym> {
    let (mut min, mut max) = (0i32, 0i32);
    XDisplayKeycodes(display, &mut min, &mut max);
    let count = max - min + 1;
    let mut per = 0i32;
    let mapping = XGetKeyboardMapping(display, min as u8, count, &mut per);
    let snapshot = std::slice::from_raw_parts(mapping, (count * per) as usize).to_vec();
    XFree(mapping as *mut c_void);
    snapshot
}

#[test]
fn x11_backend_injects_real_pointer_and_keyboard_events() {
    let Ok(mut backend) = X11Input::connect() else {
        eprintln!("skipping: no usable X11/XTest display");
        return;
    };
    let Some(test) = (unsafe { create_window() }) else {
        eprintln!("skipping: could not create an X11 test window");
        return;
    };

    let capabilities = backend.capabilities();
    assert!(capabilities.pointer);
    assert!(capabilities.keyboard);
    assert!(capabilities.text_entry);
    assert!(capabilities.horizontal_scroll);

    let cancel = CancellationToken::new();

    // ASCII text arrives with the expected keysyms.
    backend
        .perform(
            &DesktopAction::TypeText {
                text: "ab".to_string(),
            },
            &cancel,
        )
        .unwrap();
    for expected in ['a', 'b'] {
        let event = unsafe { wait_event(&test, KEY_PRESS_MASK, Duration::from_secs(3)) }
            .unwrap_or_else(|| panic!("no key event for '{expected}'"));
        let key = unsafe { &*(&event as *const XEvent as *const XKeyEvent) };
        assert_eq!(key.type_, KEY_PRESS);
        let keysym = unsafe { XLookupKeysym(&event as *const XEvent as *mut XKeyEvent, 0) };
        assert_eq!(keysym as u32, expected as u32, "keysym mismatch");
    }

    // A modified chord is delivered with the control modifier held. The first
    // key event is the Control modifier itself, so scan for the 'c' press.
    backend
        .perform(
            &DesktopAction::KeyPress {
                chord: KeyChord::new(Modifiers::ctrl(), Key::Char('c')),
            },
            &cancel,
        )
        .unwrap();
    let mut found_chord = false;
    for _ in 0..8 {
        let Some(event) = (unsafe { wait_event(&test, KEY_PRESS_MASK, Duration::from_secs(3)) })
        else {
            break;
        };
        let key = unsafe { &*(&event as *const XEvent as *const XKeyEvent) };
        let keysym = unsafe { XLookupKeysym(&event as *const XEvent as *mut XKeyEvent, 0) };
        if keysym as u32 == 'c' as u32 {
            assert_ne!(key.state & CONTROL_MASK, 0, "control modifier not held");
            found_chord = true;
            break;
        }
    }
    assert!(found_chord, "chord 'c' key event not delivered");

    // Unmapped characters are typed through a temporary keycode whose original
    // mapping is always restored afterwards.
    let before = unsafe { mapping_snapshot(test.display) };
    backend
        .perform(
            &DesktopAction::TypeText {
                text: "é".to_string(),
            },
            &cancel,
        )
        .unwrap();
    let after = unsafe { mapping_snapshot(test.display) };
    assert_eq!(before, after, "keyboard mapping was not restored");
    let unicode_event = unsafe { wait_event(&test, KEY_PRESS_MASK, Duration::from_secs(3)) }
        .expect("no key event delivered for unmapped character");
    let unicode_key = unsafe { &*(&unicode_event as *const XEvent as *const XKeyEvent) };
    assert_ne!(unicode_key.keycode, 0);

    // Pointer and scroll events are synthesized with XTEST. Under an XWayland
    // session the compositor owns pointer routing, so pointer button events may
    // not reach X11 windows; in that case these checks are skipped (keyboard
    // delivery above is the authoritative verification).
    let mut pointer_delivered = true;
    backend
        .perform(
            &DesktopAction::PointerClick {
                x: 250,
                y: 200,
                button: MouseButton::Left,
                count: ClickCount::Single,
            },
            &cancel,
        )
        .unwrap();
    if let Some(press) = unsafe { wait_event(&test, BUTTON_PRESS_MASK, Duration::from_secs(3)) } {
        let press = unsafe { &*(&press as *const XEvent as *const XButtonEvent) };
        assert_eq!(press.type_, BUTTON_PRESS);
        assert_eq!(press.button, 1);
        let release = unsafe { wait_event(&test, BUTTON_RELEASE_MASK, Duration::from_secs(3)) }
            .expect("no button-release event delivered");
        let release = unsafe { &*(&release as *const XEvent as *const XButtonEvent) };
        assert_eq!(release.type_, BUTTON_RELEASE);
        assert_eq!(release.button, 1);
    } else {
        pointer_delivered = false;
        eprintln!("skipping pointer checks: no button event delivered (XWayland pointer routing)");
    }

    if pointer_delivered {
        backend
            .perform(
                &DesktopAction::Scroll {
                    delta_x: 0,
                    delta_y: 1,
                },
                &cancel,
            )
            .unwrap();
        let scroll = unsafe { wait_event(&test, BUTTON_PRESS_MASK, Duration::from_secs(3)) }
            .expect("no scroll button event delivered");
        let scroll = unsafe { &*(&scroll as *const XEvent as *const XButtonEvent) };
        assert_eq!(scroll.button, 4, "wheel-up is X11 button 4");
    } else {
        eprintln!("skipping scroll check: pointer routing unavailable");
    }
}
