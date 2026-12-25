//! Minimal X11/XWayland integration through Xlib.
//!
//! GDK4 no longer exposes toplevel positioning or always-on-top setters, so
//! the X11 backend applies the standard EWMH properties directly to the GDK
//! surface's XID. All functions are no-ops when the display is not X11.

use std::ffi::{c_char, c_int, c_long, c_uchar, c_ulong, c_void, CString};

use glib::translate::ToGlibPtr;
use gtk4::prelude::*;
use gtk4::Window;

type XDisplay = c_void;
type XWindow = c_ulong;
type XAtom = c_ulong;

const PROP_MODE_REPLACE: c_int = 0;
const EWMH_STATE_REMOVE: c_long = 0;
const EWMH_STATE_ADD: c_long = 1;
const ATOM_FORMAT_32: c_int = 32;
const CLIENT_MESSAGE: c_int = 33;
const SUBSTRUCTURE_NOTIFY_MASK: c_long = 1 << 19;
const SUBSTRUCTURE_REDIRECT_MASK: c_long = 1 << 20;

/// Xlib's `XEvent` union is sized for its largest member (24 longs). We only
/// build `XClientMessageEvent` values, but Xlib expects a full union-sized
/// buffer when sending, so keep the storage large enough and overlay the
/// client-message layout on it.
#[repr(C)]
struct XEvent {
    _data: [c_long; 24],
}

#[repr(C)]
#[allow(dead_code)]
struct XClientMessageEvent {
    event_type: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut XDisplay,
    window: XWindow,
    message_type: XAtom,
    format: c_int,
    data: [c_long; 5],
}

#[link(name = "X11")]
extern "C" {
    fn XMoveWindow(display: *mut XDisplay, window: XWindow, x: c_int, y: c_int) -> c_int;
    fn XFlush(display: *mut XDisplay) -> c_int;
    fn XTranslateCoordinates(
        display: *mut XDisplay,
        source: XWindow,
        destination: XWindow,
        source_x: c_int,
        source_y: c_int,
        dest_x: *mut c_int,
        dest_y: *mut c_int,
        child: *mut XWindow,
    ) -> c_int;
    fn XDefaultRootWindow(display: *mut XDisplay) -> XWindow;
    fn XInternAtom(
        display: *mut XDisplay,
        atom_name: *const c_char,
        only_if_exists: c_int,
    ) -> XAtom;
    fn XChangeProperty(
        display: *mut XDisplay,
        window: XWindow,
        property: XAtom,
        property_type: XAtom,
        format: c_int,
        mode: c_int,
        data: *const c_uchar,
        element_count: c_int,
    ) -> c_int;
    fn XSendEvent(
        display: *mut XDisplay,
        window: XWindow,
        propagate: c_int,
        event_mask: c_long,
        event: *mut XEvent,
    ) -> c_int;
}

// Exported by GDK's X11 backend, which is built into libgtk-4 on Linux.
extern "C" {
    fn gdk_x11_surface_get_xid(surface: *mut c_void) -> XWindow;
    fn gdk_x11_display_get_xdisplay(display: *mut c_void) -> *mut XDisplay;
}

fn x11_handles<W: IsA<Window>>(window: &W) -> Option<(*mut XDisplay, XWindow)> {
    let window = window.upcast_ref::<Window>();
    if !window.is_realized() {
        return None;
    }
    let surface = window.surface();
    let display = surface.display();
    if !display.backend().is_x11() {
        return None;
    }

    let display_native: *mut gtk4::gdk::ffi::GdkDisplay = display.to_glib_none().0;
    let surface_native: *mut gtk4::gdk::ffi::GdkSurface = surface.to_glib_none().0;
    let display_ptr = unsafe { gdk_x11_display_get_xdisplay(display_native.cast::<c_void>()) };
    let window_id = unsafe { gdk_x11_surface_get_xid(surface_native.cast::<c_void>()) };
    if display_ptr.is_null() || window_id == 0 {
        return None;
    }
    Some((display_ptr, window_id))
}

unsafe fn intern_atom(display: *mut XDisplay, name: &str) -> Option<XAtom> {
    let name = CString::new(name).ok()?;
    let atom = XInternAtom(display, name.as_ptr(), 0);
    if atom == 0 {
        None
    } else {
        Some(atom)
    }
}

unsafe fn set_atom_list(
    display: *mut XDisplay,
    window: XWindow,
    property_name: &str,
    values: &[XAtom],
) -> bool {
    let Some(property) = intern_atom(display, property_name) else {
        return false;
    };
    let Some(atom_type) = intern_atom(display, "ATOM") else {
        return false;
    };
    XChangeProperty(
        display,
        window,
        property,
        atom_type,
        ATOM_FORMAT_32,
        PROP_MODE_REPLACE,
        values.as_ptr() as *const c_uchar,
        values.len() as c_int,
    );
    true
}

/// Send an EWMH `_NET_WM_STATE` client message to the root window.
///
/// Some window managers ignore `_NET_WM_STATE` property changes made around
/// map time, so always-on-top is communicated with the standard client
/// message once the surface is mapped.
unsafe fn send_state_message(
    display: *mut XDisplay,
    window: XWindow,
    add: bool,
    first: XAtom,
    second: XAtom,
) -> bool {
    let root = XDefaultRootWindow(display);
    let Some(state_atom) = intern_atom(display, "_NET_WM_STATE") else {
        return false;
    };
    let mut storage: XEvent = std::mem::zeroed();
    let event = &mut *(&mut storage as *mut XEvent as *mut XClientMessageEvent);
    event.event_type = CLIENT_MESSAGE;
    event.serial = 0;
    event.send_event = 1;
    event.display = display;
    event.window = window;
    event.message_type = state_atom;
    event.format = 32;
    event.data = [
        if add {
            EWMH_STATE_ADD
        } else {
            EWMH_STATE_REMOVE
        },
        first as c_long,
        second as c_long,
        1, // source indication: normal application
        0,
    ];
    let mask = SUBSTRUCTURE_REDIRECT_MASK | SUBSTRUCTURE_NOTIFY_MASK;
    let ok = XSendEvent(display, root, 0, mask, &mut storage);
    XFlush(display);
    ok != 0
}

/// Apply EWMH window-type and state properties:
/// - utility window (floating tool, not a regular document window)
/// - skip taskbar and pager so the pill does not clutter the desktop chrome
/// - optionally always-on-top and sticky across workspaces
///
/// Call once the surface is realized, before the window manager maps it.
pub fn apply_window_hints<W: IsA<Window>>(window: &W, always_on_top: bool) -> bool {
    let Some((display, window_id)) = x11_handles(window) else {
        return false;
    };
    unsafe {
        let mut applied = false;
        if let Some(utility) = intern_atom(display, "_NET_WM_WINDOW_TYPE_UTILITY") {
            applied |= set_atom_list(display, window_id, "_NET_WM_WINDOW_TYPE", &[utility]);
        }
        let mut states = Vec::with_capacity(4);
        if let Some(atom) = intern_atom(display, "_NET_WM_STATE_SKIP_TASKBAR") {
            states.push(atom);
        }
        if let Some(atom) = intern_atom(display, "_NET_WM_STATE_SKIP_PAGER") {
            states.push(atom);
        }
        if always_on_top {
            if let Some(atom) = intern_atom(display, "_NET_WM_STATE_ABOVE") {
                states.push(atom);
            }
            if let Some(atom) = intern_atom(display, "_NET_WM_STATE_STICKY") {
                states.push(atom);
            }
        }
        if !states.is_empty() {
            applied |= set_atom_list(display, window_id, "_NET_WM_STATE", &states);
        }
        XFlush(display);
        applied
    }
}

/// Ask the X11 window manager to keep the window above others and visible on
/// all workspaces (EWMH `_NET_WM_STATE_ABOVE` + `_NET_WM_STATE_STICKY`).
///
/// Requires a realized, mapped surface; returns false when X11 is unavailable
/// or the required atoms/request could not be sent.
pub fn set_always_on_top<W: IsA<Window>>(window: &W, enabled: bool) -> bool {
    let Some((display, window_id)) = x11_handles(window) else {
        return false;
    };
    unsafe {
        let Some(above) = intern_atom(display, "_NET_WM_STATE_ABOVE") else {
            return false;
        };
        let sticky = intern_atom(display, "_NET_WM_STATE_STICKY").unwrap_or(0);
        send_state_message(display, window_id, enabled, above, sticky)
    }
}

/// Move a realized X11 window to absolute root coordinates.
pub fn move_window<W: IsA<Window>>(window: &W, x: i32, y: i32) -> bool {
    let Some((display, window_id)) = x11_handles(window) else {
        return false;
    };
    unsafe {
        XMoveWindow(display, window_id, x, y);
        XFlush(display);
    }
    true
}

/// Read the current absolute root coordinates of a realized X11 window.
pub fn window_position<W: IsA<Window>>(window: &W) -> Option<(i32, i32)> {
    let (display, window_id) = x11_handles(window)?;
    unsafe {
        let root = XDefaultRootWindow(display);
        let mut dest_x: c_int = 0;
        let mut dest_y: c_int = 0;
        let mut child: XWindow = 0;
        let ok = XTranslateCoordinates(
            display,
            window_id,
            root,
            0,
            0,
            &mut dest_x,
            &mut dest_y,
            &mut child,
        );
        if ok != 0 {
            Some((dest_x, dest_y))
        } else {
            None
        }
    }
}
