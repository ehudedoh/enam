//! Native X11 screen capture using `XGetImage` and XRandR monitor geometry.
//!
//! The capture connection is private to this backend and is closed when the
//! observation session stops. Monitor rectangles come from `XRRGetMonitors`
//! so captured dimensions and desktop offsets match the X server layout.
//!
//! On an XWayland server `XGetImage` against the root or compositor windows
//! fails with `BadMatch`; this backend reports that as a real capture failure
//! and never pretends a frame was captured. The Wayland ScreenCast backend is
//! used for native Wayland sessions.

use std::cell::Cell;
use std::ffi::{c_char, c_int, c_uchar, c_uint, c_ulong, c_void, CStr};
use std::ptr;
use std::sync::OnceLock;
use std::time::Duration;

use crate::control::geometry::Rect;
use crate::platform::is_wayland_session;
use crate::vision::capture::{
    CaptureError, CaptureTarget, CapturedFrame, FramePoll, FrameSource, MonitorInfo,
};
use crate::vision::frame::CaptureBackendKind;

type XDisplay = c_void;
type XWindow = c_ulong;

const Z_PIXMAP: c_int = 2;
const LSB_FIRST: c_int = 0;

#[repr(C)]
struct XImage {
    width: c_int,
    height: c_int,
    xoffset: c_int,
    format: c_int,
    data: *mut c_char,
    byte_order: c_int,
    bitmap_unit: c_int,
    bitmap_bit_order: c_int,
    bitmap_pad: c_int,
    depth: c_int,
    bytes_per_line: c_int,
    bits_per_pixel: c_int,
    red_mask: c_ulong,
    green_mask: c_ulong,
    blue_mask: c_ulong,
    obdata: *mut c_void,
    f: XImageFuncs,
}

#[repr(C)]
struct XImageFuncs {
    create_image: Option<unsafe extern "C" fn()>,
    destroy_image: Option<unsafe extern "C" fn(*mut XImage) -> c_int>,
    get_pixel: Option<unsafe extern "C" fn()>,
    put_pixel: Option<unsafe extern "C" fn()>,
    sub_image: Option<unsafe extern "C" fn()>,
    add_pixel: Option<unsafe extern "C" fn()>,
}

/// Partial layout of `XErrorEvent` (Xlib.h): fields up to `minor_code`.
#[repr(C)]
struct XErrorEvent {
    event_type: c_int,
    display: *mut XDisplay,
    resourceid: c_ulong,
    serial: c_ulong,
    error_code: c_uchar,
    request_code: c_uchar,
    minor_code: c_uchar,
}

type XErrorHandler = Option<unsafe extern "C" fn(*mut XDisplay, *mut XErrorEvent) -> c_int>;

// libX11 is linked by `platform::x11`; XRandR is loaded dynamically so the
// binary still starts when only X11 (without libXrandr) is installed.
unsafe extern "C" {
    fn XOpenDisplay(name: *const c_char) -> *mut XDisplay;
    fn XCloseDisplay(display: *mut XDisplay) -> c_int;
    fn XDefaultRootWindow(display: *mut XDisplay) -> XWindow;
    fn XGetGeometry(
        display: *mut XDisplay,
        drawable: XWindow,
        root_return: *mut XWindow,
        x_return: *mut c_int,
        y_return: *mut c_int,
        width_return: *mut c_uint,
        height_return: *mut c_uint,
        border_width_return: *mut c_uint,
        depth_return: *mut c_uint,
    ) -> c_int;
    fn XGetImage(
        display: *mut XDisplay,
        drawable: XWindow,
        x: c_int,
        y: c_int,
        width: c_uint,
        height: c_uint,
        plane_mask: c_ulong,
        format: c_int,
    ) -> *mut XImage;
    fn XSync(display: *mut XDisplay, discard: c_int) -> c_int;
    fn XSetErrorHandler(handler: XErrorHandler) -> XErrorHandler;
    fn XGetAtomName(display: *mut XDisplay, atom: c_ulong) -> *mut c_char;
    fn XFree(pointer: *mut c_void) -> c_int;
}

#[repr(C)]
struct XrrMonitorInfo {
    name: c_ulong,
    primary: c_int,
    automatic: c_int,
    noutput: c_int,
    x: c_int,
    y: c_int,
    width: c_int,
    height: c_int,
    mwidth: c_int,
    mheight: c_int,
    outputs: *mut c_ulong,
}

#[derive(Clone, Copy)]
struct XrandrApi {
    get_monitors:
        unsafe extern "C" fn(*mut XDisplay, XWindow, c_int, *mut c_int) -> *mut XrrMonitorInfo,
    free_monitors: unsafe extern "C" fn(*mut XrrMonitorInfo),
}

fn xrandr_api() -> Option<XrandrApi> {
    static API: OnceLock<Option<XrandrApi>> = OnceLock::new();
    *API.get_or_init(|| unsafe {
        let library = libloading::Library::new("libXrandr.so.2")
            .or_else(|_| libloading::Library::new("libXrandr.so"))
            .ok()?;
        let get_monitors =
            *library
                .get::<unsafe extern "C" fn(
                    *mut XDisplay,
                    XWindow,
                    c_int,
                    *mut c_int,
                ) -> *mut XrrMonitorInfo>(b"XRRGetMonitors\0")
                .ok()?;
        let free_monitors = *library
            .get::<unsafe extern "C" fn(*mut XrrMonitorInfo)>(b"XRRFreeMonitors\0")
            .ok()?;
        // Keep the shared library loaded for the lifetime of the process.
        std::mem::forget(library);
        Some(XrandrApi {
            get_monitors,
            free_monitors,
        })
    })
}

thread_local! {
    static LAST_X_ERROR: Cell<Option<(u8, u8)>> = const { Cell::new(None) };
}

unsafe extern "C" fn capture_error_handler(
    _display: *mut XDisplay,
    event: *mut XErrorEvent,
) -> c_int {
    if !event.is_null() {
        let event = unsafe { &*event };
        LAST_X_ERROR.with(|slot| slot.set(Some((event.error_code, event.request_code))));
    }
    // Swallow the error instead of invoking Xlib's default handler, which
    // would terminate the whole application.
    0
}

/// Real X11 capture backend.
pub struct X11Capture {
    display: *mut XDisplay,
    root: XWindow,
    monitors: Vec<MonitorInfo>,
    capture_rect: Rect,
    target_monitor_index: Option<usize>,
    stopped: bool,
}

// The display connection is only touched behind `&mut self`; the raw pointer
// is moved to the engine worker thread when the observation session starts.
unsafe impl Send for X11Capture {}

impl Drop for X11Capture {
    fn drop(&mut self) {
        self.stop();
    }
}

impl X11Capture {
    /// Open the X display, read monitor geometry and prepare the target
    /// region. This does not capture pixels until `poll_frame` is called.
    pub fn connect(target: CaptureTarget) -> Result<Self, CaptureError> {
        unsafe {
            let display = XOpenDisplay(ptr::null());
            if display.is_null() {
                return Err(CaptureError::Unavailable(
                    "cannot open an X11 display (DISPLAY is not set or unreachable)".to_string(),
                ));
            }
            let root = XDefaultRootWindow(display);
            let monitors = match xrandr_monitors(display, root) {
                Some(monitors) => monitors,
                None => vec![root_screen_monitor(display, root)?],
            };
            let (capture_rect, target_monitor_index) = match resolve_target(&monitors, target) {
                Ok(resolved) => resolved,
                Err(err) => {
                    XCloseDisplay(display);
                    return Err(err);
                }
            };
            Ok(Self {
                display,
                root,
                monitors,
                capture_rect,
                target_monitor_index,
                stopped: false,
            })
        }
    }

    pub fn capture_rect(&self) -> Rect {
        self.capture_rect
    }

    pub fn target_monitor_index(&self) -> Option<usize> {
        self.target_monitor_index
    }
}

impl FrameSource for X11Capture {
    fn backend(&self) -> CaptureBackendKind {
        CaptureBackendKind::X11
    }

    fn monitors(&self) -> Vec<MonitorInfo> {
        self.monitors.clone()
    }

    fn poll_frame(&mut self, _timeout: Duration) -> Result<FramePoll, CaptureError> {
        if self.stopped || self.display.is_null() {
            return Err(CaptureError::Stopped);
        }
        let width = self.capture_rect.width;
        let height = self.capture_rect.height;
        if width <= 0 || height <= 0 {
            return Err(CaptureError::Failed(
                "resolved capture rectangle has non-positive dimensions".to_string(),
            ));
        }

        LAST_X_ERROR.with(|slot| slot.set(None));
        let previous = unsafe { XSetErrorHandler(Some(capture_error_handler)) };
        let image = unsafe {
            XGetImage(
                self.display,
                self.root,
                self.capture_rect.x,
                self.capture_rect.y,
                width as c_uint,
                height as c_uint,
                c_ulong::MAX,
                Z_PIXMAP,
            )
        };
        unsafe {
            XSync(self.display, 0);
        }
        let error = LAST_X_ERROR.with(|slot| slot.replace(None));
        unsafe {
            XSetErrorHandler(previous);
        }

        if image.is_null() {
            return Err(describe_x_error(error, "XGetImage"));
        }
        if let Some(error) = error {
            unsafe {
                destroy_ximage(image);
            }
            return Err(describe_x_error(Some(error), "XGetImage"));
        }

        let converted = unsafe { convert_ximage(image, width as u32, height as u32) };
        unsafe {
            destroy_ximage(image);
        }
        let pixels = converted.map_err(CaptureError::Failed)?;
        Ok(FramePoll::Frame(CapturedFrame {
            width: width as u32,
            height: height as u32,
            pixels,
            desktop_rect: self.capture_rect,
            monitor_index: self.target_monitor_index,
        }))
    }

    fn stop(&mut self) {
        if !self.stopped && !self.display.is_null() {
            unsafe {
                XCloseDisplay(self.display);
            }
            self.display = ptr::null_mut();
        }
        self.stopped = true;
    }
}

/// Probe X11 capture capability without reading pixels. Used by diagnostics to
/// report the native X11 monitor layout and detect an absent display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct X11CaptureProbe {
    pub monitors: Vec<MonitorInfo>,
    pub default_rect: Rect,
    pub real_x11_session: bool,
}

pub fn probe_x11_capture() -> Result<X11CaptureProbe, CaptureError> {
    let capture = X11Capture::connect(CaptureTarget::PrimaryMonitor)?;
    Ok(X11CaptureProbe {
        monitors: capture.monitors(),
        default_rect: capture.capture_rect(),
        real_x11_session: !is_wayland_session(),
    })
}

unsafe fn destroy_ximage(image: *mut XImage) {
    if image.is_null() {
        return;
    }
    let destroy = unsafe { (*image).f.destroy_image };
    if let Some(destroy) = destroy {
        unsafe {
            destroy(image);
        }
    }
}

unsafe fn xrandr_monitors(display: *mut XDisplay, root: XWindow) -> Option<Vec<MonitorInfo>> {
    let api = xrandr_api()?;
    let mut count: c_int = 0;
    let pointer = unsafe { (api.get_monitors)(display, root, 1, &mut count) };
    if pointer.is_null() {
        return None;
    }
    let mut monitors = Vec::new();
    if count > 0 {
        let slice = unsafe { std::slice::from_raw_parts(pointer, count as usize) };
        for (index, monitor) in slice.iter().enumerate() {
            if monitor.width <= 0 || monitor.height <= 0 || monitor.x < 0 || monitor.y < 0 {
                continue;
            }
            let name =
                atom_name(display, monitor.name).unwrap_or_else(|| format!("Monitor {index}"));
            monitors.push(MonitorInfo::new(
                monitors.len(),
                name,
                Rect {
                    x: monitor.x,
                    y: monitor.y,
                    width: monitor.width,
                    height: monitor.height,
                },
                monitor.primary != 0,
            ));
        }
    }
    unsafe {
        (api.free_monitors)(pointer);
    }
    if monitors.is_empty() {
        None
    } else {
        Some(monitors)
    }
}

unsafe fn atom_name(display: *mut XDisplay, atom: c_ulong) -> Option<String> {
    if atom == 0 {
        return None;
    }
    let name = unsafe { XGetAtomName(display, atom) };
    if name.is_null() {
        return None;
    }
    let text = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    unsafe {
        XFree(name.cast());
    }
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

unsafe fn root_screen_monitor(
    display: *mut XDisplay,
    root: XWindow,
) -> Result<MonitorInfo, CaptureError> {
    let mut root_return: XWindow = 0;
    let mut x: c_int = 0;
    let mut y: c_int = 0;
    let mut width: c_uint = 0;
    let mut height: c_uint = 0;
    let mut border: c_uint = 0;
    let mut depth: c_uint = 0;
    let status = unsafe {
        XGetGeometry(
            display,
            root,
            &mut root_return,
            &mut x,
            &mut y,
            &mut width,
            &mut height,
            &mut border,
            &mut depth,
        )
    };
    if status == 0 || width == 0 || height == 0 {
        return Err(CaptureError::Failed(
            "cannot read X11 root window geometry".to_string(),
        ));
    }
    Ok(MonitorInfo::new(
        0,
        "X11 screen",
        Rect {
            x: x.max(0),
            y: y.max(0),
            width: width.min(i32::MAX as u32) as i32,
            height: height.min(i32::MAX as u32) as i32,
        },
        true,
    ))
}

fn resolve_target(
    monitors: &[MonitorInfo],
    target: CaptureTarget,
) -> Result<(Rect, Option<usize>), CaptureError> {
    if monitors.is_empty() {
        return Err(CaptureError::Failed(
            "X11 capture reported no monitors".to_string(),
        ));
    }
    match target {
        CaptureTarget::PrimaryMonitor => {
            let index = monitors
                .iter()
                .position(|monitor| monitor.primary)
                .unwrap_or(0);
            Ok((monitors[index].rect, Some(monitors[index].index)))
        }
        CaptureTarget::Monitor(index) => {
            let monitor = monitors.get(index).ok_or_else(|| {
                CaptureError::Failed(format!(
                    "monitor index {index} is out of range ({} monitors available)",
                    monitors.len()
                ))
            })?;
            Ok((monitor.rect, Some(monitor.index)))
        }
        CaptureTarget::AllMonitors => {
            let min_x = monitors
                .iter()
                .map(|monitor| monitor.rect.x)
                .min()
                .unwrap_or(0);
            let min_y = monitors
                .iter()
                .map(|monitor| monitor.rect.y)
                .min()
                .unwrap_or(0);
            let max_right = monitors
                .iter()
                .map(|monitor| i64::from(monitor.rect.x) + i64::from(monitor.rect.width))
                .max()
                .unwrap_or(0);
            let max_bottom = monitors
                .iter()
                .map(|monitor| i64::from(monitor.rect.y) + i64::from(monitor.rect.height))
                .max()
                .unwrap_or(0);
            let width = (max_right - i64::from(min_x)).max(1);
            let height = (max_bottom - i64::from(min_y)).max(1);
            if width > i64::from(i32::MAX) || height > i64::from(i32::MAX) {
                return Err(CaptureError::Failed(
                    "combined monitor bounds are too large".to_string(),
                ));
            }
            Ok((
                Rect {
                    x: min_x,
                    y: min_y,
                    width: width as i32,
                    height: height as i32,
                },
                None,
            ))
        }
    }
}

unsafe fn convert_ximage(
    image: *mut XImage,
    expected_width: u32,
    expected_height: u32,
) -> Result<Vec<u8>, String> {
    let image = unsafe { &*image };
    if image.width != expected_width as i32 || image.height != expected_height as i32 {
        return Err(format!(
            "XImage returned {}x{} instead of expected {}x{}",
            image.width, image.height, expected_width, expected_height
        ));
    }
    if image.data.is_null() {
        return Err("XImage contains no pixel data".to_string());
    }
    if image.format != Z_PIXMAP {
        return Err(format!("XImage format {} is not ZPixmap", image.format));
    }
    let bytes_per_line = image.bytes_per_line as usize;
    let bits_per_pixel = image.bits_per_pixel as u32;
    let bytes_per_pixel = (bits_per_pixel / 8) as usize;
    if bytes_per_line < expected_width as usize * bytes_per_pixel {
        return Err("XImage bytes_per_line is smaller than one row".to_string());
    }
    let data_len = bytes_per_line
        .checked_mul(expected_height as usize)
        .ok_or_else(|| "XImage buffer size overflow".to_string())?;
    let data = unsafe { std::slice::from_raw_parts(image.data as *const u8, data_len) };
    convert_pixels(
        data,
        expected_width,
        expected_height,
        bytes_per_line,
        bits_per_pixel,
        image.byte_order == LSB_FIRST,
        image.red_mask,
        image.green_mask,
        image.blue_mask,
    )
}

/// Convert a ZPixmap XImage buffer with arbitrary colour masks into packed
/// RGBA8. Supports the 16, 24 and 32 bits-per-pixel layouts produced by X
/// servers, in either byte order.
#[allow(clippy::too_many_arguments)]
fn convert_pixels(
    data: &[u8],
    width: u32,
    height: u32,
    bytes_per_line: usize,
    bits_per_pixel: u32,
    lsb_first: bool,
    red_mask: c_ulong,
    green_mask: c_ulong,
    blue_mask: c_ulong,
) -> Result<Vec<u8>, String> {
    let bytes_per_pixel = match bits_per_pixel {
        16 => 2usize,
        24 => 3,
        32 => 4,
        other => return Err(format!("unsupported XImage bits-per-pixel {other}")),
    };
    let row_bytes = width as usize * bytes_per_pixel;
    if bytes_per_line < row_bytes {
        return Err("XImage stride is smaller than the row pixel data".to_string());
    }
    if data.len() < bytes_per_line.saturating_mul(height as usize) {
        return Err("XImage buffer is shorter than its declared rows".to_string());
    }
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for row_index in 0..height as usize {
        let row = &data[row_index * bytes_per_line..row_index * bytes_per_line + row_bytes];
        for pixel in row.chunks_exact(bytes_per_pixel) {
            let value: u64 = match (bytes_per_pixel, lsb_first) {
                (2, true) => u64::from(u16::from_le_bytes([pixel[0], pixel[1]])),
                (2, false) => u64::from(u16::from_be_bytes([pixel[0], pixel[1]])),
                (3, true) => {
                    u64::from(pixel[0]) | (u64::from(pixel[1]) << 8) | (u64::from(pixel[2]) << 16)
                }
                (3, false) => {
                    (u64::from(pixel[0]) << 16) | (u64::from(pixel[1]) << 8) | u64::from(pixel[2])
                }
                (4, true) => {
                    u64::from(u32::from_le_bytes([pixel[0], pixel[1], pixel[2], pixel[3]]))
                }
                (4, false) => {
                    u64::from(u32::from_be_bytes([pixel[0], pixel[1], pixel[2], pixel[3]]))
                }
                _ => unreachable!(),
            };
            rgba.push(channel_from_mask(value, red_mask));
            rgba.push(channel_from_mask(value, green_mask));
            rgba.push(channel_from_mask(value, blue_mask));
            rgba.push(255);
        }
    }
    Ok(rgba)
}

fn channel_from_mask(value: u64, mask: c_ulong) -> u8 {
    if mask == 0 {
        return 0;
    }
    let shift = mask.trailing_zeros();
    let bits = mask.count_ones();
    if bits == 0 || bits >= 64 {
        return 0;
    }
    let max = (1u128 << bits) - 1;
    let channel = (u128::from(value) & u128::from(mask)) >> shift;
    ((channel * 255 + max / 2) / max).min(255) as u8
}

fn describe_x_error(error: Option<(u8, u8)>, operation: &str) -> CaptureError {
    let Some((code, request)) = error else {
        return CaptureError::Failed(format!("{operation} failed without an X error code"));
    };
    let name = match code {
        1 => "BadRequest",
        2 => "BadValue",
        3 => "BadWindow",
        4 => "BadPixmap",
        5 => "BadAtom",
        6 => "BadCursor",
        7 => "BadFont",
        8 => "BadMatch",
        9 => "BadDrawable",
        10 => "BadAccess",
        11 => "BadAlloc",
        12 => "BadColor",
        13 => "BadGC",
        14 => "BadIDChoice",
        15 => "BadName",
        16 => "BadLength",
        17 => "BadImplementation",
        _ => "UnknownXError",
    };
    let request_name = if request == 73 { " (X_GetImage)" } else { "" };
    let hint = if code == 8 && request == 73 && is_wayland_session() {
        "; XWayland does not support native X11 root capture, use the Wayland ScreenCast backend"
    } else {
        ""
    };
    CaptureError::Failed(format!(
        "{operation} failed with X error {name} (code {code}, request {request}{request_name}){hint}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_32bpp_lsb_bgrx_to_rgba() {
        // Two pixels: BGRx red and BGRx blue.
        let data = [0x00, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0x00, 0x00];
        let rgba = convert_pixels(
            &data,
            2,
            1,
            8,
            32,
            true,
            0x00FF_0000,
            0x0000_FF00,
            0x0000_00FF,
        )
        .unwrap();
        assert_eq!(rgba, vec![255, 0, 0, 255, 0, 0, 255, 255]);
    }

    #[test]
    fn converts_24bpp_and_respects_stride_padding() {
        // Row 0: red then green in 3-byte LSB-first BGR layout, plus 2 padding bytes.
        // Row 1: blue repeated twice.
        let data = [
            0x00, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xAA, 0xBB, 0xFF, 0x00, 0x00, 0xFF, 0x00, 0x00,
            0xCC, 0xDD,
        ];
        let rgba = convert_pixels(
            &data,
            2,
            2,
            8,
            24,
            true,
            0x00FF_0000,
            0x0000_FF00,
            0x0000_00FF,
        )
        .unwrap();
        assert_eq!(
            rgba,
            vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255]
        );
    }

    #[test]
    fn converts_16bpp_rgb565_and_big_endian_32bpp() {
        // RGB565 red = 0xF800, green = 0x07E0, little-endian bytes.
        let data_16 = [0x00, 0xF8, 0xE0, 0x07];
        let rgba = convert_pixels(&data_16, 2, 1, 4, 16, true, 0xF800, 0x07E0, 0x001F).unwrap();
        assert_eq!(rgba, vec![255, 0, 0, 255, 0, 255, 0, 255]);

        // Big-endian 32bpp RGBX blue pixel: the blue mask is 0x000000FF, so
        // the big-endian byte order is 0x00 0x00 0x00 0xFF.
        let data_32 = [0x00, 0x00, 0x00, 0xFF];
        let rgba = convert_pixels(
            &data_32,
            1,
            1,
            4,
            32,
            false,
            0x00FF_0000,
            0x0000_FF00,
            0x0000_00FF,
        )
        .unwrap();
        assert_eq!(rgba, vec![0, 0, 255, 255]);
    }

    #[test]
    fn rejects_unsupported_or_truncated_buffers() {
        assert!(convert_pixels(&[0; 8], 1, 1, 8, 8, true, 0xF, 0xF0, 0xFF).is_err());
        assert!(convert_pixels(&[0; 2], 2, 1, 4, 32, true, 0xFF, 0xFF, 0xFF).is_err());
    }

    #[test]
    fn primary_target_falls_back_to_first_monitor() {
        let monitors = vec![
            MonitorInfo::new(
                0,
                "left",
                Rect {
                    x: 0,
                    y: 0,
                    width: 1920,
                    height: 1080,
                },
                false,
            ),
            MonitorInfo::new(
                1,
                "right",
                Rect {
                    x: 1920,
                    y: 0,
                    width: 2560,
                    height: 1440,
                },
                true,
            ),
        ];
        let (rect, index) = resolve_target(&monitors, CaptureTarget::PrimaryMonitor).unwrap();
        assert_eq!(index, Some(1));
        assert_eq!((rect.width, rect.height), (2560, 1440));
        assert_eq!(rect.x, 1920);

        let (rect, index) = resolve_target(&monitors, CaptureTarget::Monitor(0)).unwrap();
        assert_eq!(index, Some(0));
        assert_eq!((rect.x, rect.width), (0, 1920));
        assert!(resolve_target(&monitors, CaptureTarget::Monitor(2)).is_err());

        let (rect, index) = resolve_target(&monitors, CaptureTarget::AllMonitors).unwrap();
        assert_eq!(index, None);
        assert_eq!((rect.x, rect.y), (0, 0));
        assert_eq!((rect.width, rect.height), (4480, 1440));

        let no_primary = vec![MonitorInfo::new(
            0,
            "only",
            Rect {
                x: 0,
                y: 0,
                width: 800,
                height: 600,
            },
            false,
        )];
        let (_, index) = resolve_target(&no_primary, CaptureTarget::PrimaryMonitor).unwrap();
        assert_eq!(index, Some(0));
    }
}
