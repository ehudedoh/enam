//! Wayland screen capture through the XDG ScreenCast portal and PipeWire.
//!
//! The ScreenCast portal lets the user pick a monitor in the compositor's
//! permission dialog. The portal returns a PipeWire remote file descriptor and
//! a node id; a PipeWire stream then delivers real raw video frames which are
//! converted to packed RGBA8 with desktop coordinates from the stream
//! properties. PipeWire and its SPA POD shim are optional at build and runtime:
//! when unavailable this backend reports a concrete reason instead of
//! pretending frames were captured.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::future::Future;
use std::os::unix::io::IntoRawFd;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_io::Timer;
use futures_lite::{future, StreamExt};
use zbus::zvariant::{DynamicType, OwnedFd, OwnedObjectPath, OwnedValue, Value};
use zbus::{Connection, Proxy};

use crate::control::cancellation::CancellationToken;
use crate::control::geometry::Rect;
use crate::platform::portal_permissions::{
    apply_persistence_options, default_store, restore_token_from_results, PortalPermissionStore,
};
use crate::vision::capture::{
    CaptureError, CaptureTarget, CapturedFrame, FramePoll, FrameSource, MonitorInfo,
};
use crate::vision::frame::{CaptureBackendKind, MAX_FRAME_PIXELS};

pub const SCREENCAST_PORTAL_BUS_NAME: &str = "org.freedesktop.portal.Desktop";
pub const SCREENCAST_PORTAL_OBJECT_PATH: &str = "/org/freedesktop/portal/desktop";
pub const SCREENCAST_INTERFACE: &str = "org.freedesktop.portal.ScreenCast";
const REQUEST_INTERFACE: &str = "org.freedesktop.portal.Request";
const SESSION_INTERFACE: &str = "org.freedesktop.portal.Session";
const REQUEST_PATH_PREFIX: &str = "/org/freedesktop/portal/desktop/request";

/// ScreenCast source type bits from the portal specification.
pub const SOURCE_TYPE_MONITOR: u32 = 1;
pub const SOURCE_TYPE_WINDOW: u32 = 2;
pub const SOURCE_TYPE_VIRTUAL: u32 = 4;

/// ScreenCast cursor mode values from the portal specification.
pub const CURSOR_MODE_HIDDEN: u32 = 0;
pub const CURSOR_MODE_EMBEDDED: u32 = 1;
pub const CURSOR_MODE_METADATA: u32 = 2;

const PORTAL_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const PORTAL_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Default wait for the ScreenCast portal selection/permission dialog.
pub const PORTAL_START_TIMEOUT: Duration = Duration::from_secs(120);
const PORTAL_CLOSE_TIMEOUT: Duration = Duration::from_secs(1);
const PORTAL_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const PORTAL_CANCEL_POLL: Duration = Duration::from_millis(25);

const PW_STREAM_STATE_ERROR: c_int = -1;
const PW_DIRECTION_INPUT: c_int = 0;
const PW_STREAM_FLAG_AUTOCONNECT: c_int = 1 << 0;
const PW_STREAM_FLAG_MAP_BUFFERS: c_int = 1 << 2;
const PW_STREAM_FLAGS: c_int = PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS;

const SPA_PARAM_FORMAT: u32 = 4;
const SPA_CHUNK_FLAG_CORRUPTED: i32 = 1 << 0;
const SPA_CHUNK_FLAG_EMPTY: i32 = 1 << 1;

const SPA_VIDEO_FORMAT_RGBX: u32 = 7;
const SPA_VIDEO_FORMAT_BGRX: u32 = 8;
const SPA_VIDEO_FORMAT_XRGB: u32 = 9;
const SPA_VIDEO_FORMAT_XBGR: u32 = 10;
const SPA_VIDEO_FORMAT_RGBA: u32 = 11;
const SPA_VIDEO_FORMAT_BGRA: u32 = 12;
const SPA_VIDEO_FORMAT_ARGB: u32 = 13;
const SPA_VIDEO_FORMAT_ABGR: u32 = 14;

const REQUESTED_FORMATS: [u32; 8] = [
    SPA_VIDEO_FORMAT_RGBX,
    SPA_VIDEO_FORMAT_BGRX,
    SPA_VIDEO_FORMAT_XRGB,
    SPA_VIDEO_FORMAT_XBGR,
    SPA_VIDEO_FORMAT_RGBA,
    SPA_VIDEO_FORMAT_BGRA,
    SPA_VIDEO_FORMAT_ARGB,
    SPA_VIDEO_FORMAT_ABGR,
];

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(0);

/// ScreenCast capability details read without opening a capture session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaylandScreenCastProbe {
    pub portal_version: u32,
    pub available_source_types: u32,
    pub available_cursor_modes: u32,
    pub pipewire_available: bool,
    pub pipewire_detail: String,
    pub spa_shim_available: bool,
}

/// Human-readable monitor/window/virtual source bits.
pub fn describe_screencast_source_types(mask: u32) -> String {
    let mut names = Vec::new();
    if mask & SOURCE_TYPE_MONITOR != 0 {
        names.push("monitor");
    }
    if mask & SOURCE_TYPE_WINDOW != 0 {
        names.push("window");
    }
    if mask & SOURCE_TYPE_VIRTUAL != 0 {
        names.push("virtual");
    }
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(", ")
    }
}

/// Human-readable ScreenCast cursor modes.
pub fn describe_cursor_modes(mask: u32) -> String {
    let mut names = Vec::new();
    if mask & (1 << CURSOR_MODE_HIDDEN) != 0 {
        names.push("hidden");
    }
    if mask & (1 << CURSOR_MODE_EMBEDDED) != 0 {
        names.push("embedded");
    }
    if mask & (1 << CURSOR_MODE_METADATA) != 0 {
        names.push("metadata");
    }
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(", ")
    }
}

/// Query ScreenCast portal properties and runtime availability without
/// creating a session or triggering a permission dialog.
pub fn probe_wayland_screencast() -> Result<WaylandScreenCastProbe, CaptureError> {
    let (pipewire_available, pipewire_detail) = match pipewire_api() {
        Ok(_) => (true, "libpipewire-0.3 loaded and initialized".to_string()),
        Err(err) => (false, err.to_string()),
    };
    future::block_on(async {
        let connection = dbus_call(
            "connect to the D-Bus session bus",
            PORTAL_PROBE_TIMEOUT,
            Connection::session(),
        )
        .await
        .map_err(portal_unavailable)?;
        let screencast = Proxy::new(
            &connection,
            SCREENCAST_PORTAL_BUS_NAME,
            SCREENCAST_PORTAL_OBJECT_PATH,
            SCREENCAST_INTERFACE,
        )
        .await
        .map_err(|err| {
            CaptureError::Unavailable(format!("cannot create ScreenCast proxy: {err}"))
        })?;
        let portal_version: u32 = dbus_call(
            "read ScreenCast portal version",
            PORTAL_PROBE_TIMEOUT,
            screencast.get_property("version"),
        )
        .await
        .map_err(portal_unavailable)?;
        let available_source_types: u32 = dbus_call(
            "read ScreenCast AvailableSourceTypes",
            PORTAL_PROBE_TIMEOUT,
            screencast.get_property("AvailableSourceTypes"),
        )
        .await
        .unwrap_or(0);
        let available_cursor_modes: u32 = dbus_call(
            "read ScreenCast AvailableCursorModes",
            PORTAL_PROBE_TIMEOUT,
            screencast.get_property("AvailableCursorModes"),
        )
        .await
        .unwrap_or(0);
        Ok(WaylandScreenCastProbe {
            portal_version,
            available_source_types,
            available_cursor_modes,
            pipewire_available,
            pipewire_detail,
            spa_shim_available: shim::available(),
        })
    })
}

fn portal_unavailable(err: CaptureError) -> CaptureError {
    match err {
        CaptureError::Failed(reason) => CaptureError::Unavailable(reason),
        other => other,
    }
}

/// Real Wayland ScreenCast capture source backed by an active PipeWire stream.
pub struct WaylandScreenCastCapture {
    pipewire: Option<PipeWireStream>,
    session: Option<PortalSession>,
    monitors: Vec<MonitorInfo>,
    stream_position: (i32, i32),
    stream_size: Option<(i32, i32)>,
    stopped: bool,
}

// PipeWire calls operate on the backend's private connection and raw pointers;
// the engine moves the whole source to its observation worker thread.
unsafe impl Send for WaylandScreenCastCapture {}

struct PortalSession {
    connection: Connection,
    path: OwnedObjectPath,
}

impl PortalSession {
    async fn close(&self) {
        let _ = future::or(
            async {
                let Ok(proxy) = Proxy::new(
                    &self.connection,
                    SCREENCAST_PORTAL_BUS_NAME,
                    self.path.as_str(),
                    SESSION_INTERFACE,
                )
                .await
                else {
                    return;
                };
                let _ = proxy.call_method("Close", &()).await;
            },
            async {
                Timer::after(PORTAL_CLOSE_TIMEOUT).await;
            },
        )
        .await;
    }
}

impl WaylandScreenCastCapture {
    /// Connect to the ScreenCast portal and start receiving frames from the
    /// monitor the user shares. Only the primary portal-selected monitor (or
    /// monitor index 0) is representable because the portal chooses the source.
    /// Remembered portal restore tokens prevent repeated permission dialogs
    /// until the desktop permission is revoked.
    pub fn connect(target: CaptureTarget) -> Result<Self, CaptureError> {
        Self::connect_cancellable_with_store(
            target,
            PORTAL_START_TIMEOUT,
            CancellationToken::new(),
            default_store(),
        )
    }

    /// Like [`Self::connect`], with an explicit wait for the portal selection
    /// dialog.
    pub fn connect_with_timeout(
        target: CaptureTarget,
        start_timeout: Duration,
    ) -> Result<Self, CaptureError> {
        Self::connect_cancellable_with_store(
            target,
            start_timeout,
            CancellationToken::new(),
            default_store(),
        )
    }

    /// Connect with a cancellation token that aborts a pending portal request
    /// and releases an already-created portal session promptly.
    pub fn connect_cancellable(
        target: CaptureTarget,
        start_timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<Self, CaptureError> {
        Self::connect_cancellable_with_store(target, start_timeout, cancel, default_store())
    }

    /// Connect with an explicit restore-token store so the observation worker
    /// shares persistent portal grants with the input backend.
    pub fn connect_cancellable_with_store(
        target: CaptureTarget,
        start_timeout: Duration,
        cancel: CancellationToken,
        store: PortalPermissionStore,
    ) -> Result<Self, CaptureError> {
        future::block_on(Self::connect_async(target, start_timeout, cancel, store))
    }

    async fn connect_async(
        target: CaptureTarget,
        start_timeout: Duration,
        cancel: CancellationToken,
        store: PortalPermissionStore,
    ) -> Result<Self, CaptureError> {
        match target {
            CaptureTarget::PrimaryMonitor | CaptureTarget::Monitor(0) => {}
            CaptureTarget::Monitor(index) => {
                return Err(CaptureError::Failed(format!(
                    "Wayland ScreenCast portal chooses the shared monitor in its dialog; \
                     monitor index {index} cannot be selected by index"
                )));
            }
            CaptureTarget::AllMonitors => {
                return Err(CaptureError::Failed(
                    "Wayland ScreenCast portal captures one monitor per session; combined \
                     all-monitor capture is not supported by this backend"
                        .to_string(),
                ));
            }
        }
        if cancel.is_cancelled() {
            return Err(CaptureError::Stopped);
        }
        if !shim::available() {
            return Err(CaptureError::Unavailable(
                "SPA video POD shim was not compiled (SPA headers missing at build time)"
                    .to_string(),
            ));
        }
        let api = pipewire_api()?;

        let connection = dbus_call(
            "connect to the D-Bus session bus",
            PORTAL_CONNECT_TIMEOUT,
            Connection::session(),
        )
        .await
        .map_err(portal_unavailable)?;
        let screencast = Proxy::new(
            &connection,
            SCREENCAST_PORTAL_BUS_NAME,
            SCREENCAST_PORTAL_OBJECT_PATH,
            SCREENCAST_INTERFACE,
        )
        .await
        .map_err(|err| {
            CaptureError::Unavailable(format!("cannot create ScreenCast proxy: {err}"))
        })?;
        let portal_version: u32 = dbus_call(
            "read ScreenCast portal version",
            PORTAL_CONNECT_TIMEOUT,
            screencast.get_property("version"),
        )
        .await
        .map_err(portal_unavailable)?;
        if portal_version < 4 {
            return Err(CaptureError::Unavailable(format!(
                "ScreenCast portal version {portal_version} lacks OpenPipeWireRemote (needs >= 4)"
            )));
        }
        let available_sources: Option<u32> = dbus_call(
            "read ScreenCast AvailableSourceTypes",
            PORTAL_CONNECT_TIMEOUT,
            screencast.get_property("AvailableSourceTypes"),
        )
        .await
        .ok();
        if let Some(mask) = available_sources {
            if mask & SOURCE_TYPE_MONITOR == 0 {
                return Err(CaptureError::Unavailable(format!(
                    "ScreenCast portal does not offer monitor sources (available: {})",
                    describe_screencast_source_types(mask)
                )));
            }
        }

        if cancel.is_cancelled() {
            return Err(CaptureError::Stopped);
        }
        let create_token = fresh_token("create");
        let session_token = fresh_token("session");
        let mut create_options: HashMap<&str, Value<'_>> = HashMap::new();
        create_options.insert("handle_token", Value::from(create_token.as_str()));
        create_options.insert("session_handle_token", Value::from(session_token.as_str()));
        let create_results = portal_request(
            &connection,
            &screencast,
            "CreateSession",
            &(create_options,),
            &create_token,
            PORTAL_REQUEST_TIMEOUT,
            &cancel,
        )
        .await?;
        let session = match session_handle_from_results(&create_results) {
            Ok(session) => session,
            Err(err) => return Err(err),
        };
        if cancel.is_cancelled() {
            close_session(&connection, &session).await;
            return Err(CaptureError::Stopped);
        }

        let restore_token = store.screen_cast_token();
        let select_token = fresh_token("select");
        let mut select_options = request_options(&select_token);
        select_options.insert("types", Value::from(SOURCE_TYPE_MONITOR));
        select_options.insert("multiple", Value::from(false));
        select_options.insert("cursor_mode", Value::from(CURSOR_MODE_EMBEDDED));
        apply_persistence_options(&mut select_options, restore_token.as_deref());
        if let Err(err) = portal_request(
            &connection,
            &screencast,
            "SelectSources",
            &(session.clone(), select_options),
            &select_token,
            PORTAL_REQUEST_TIMEOUT,
            &cancel,
        )
        .await
        {
            close_session(&connection, &session).await;
            return Err(err);
        }
        if cancel.is_cancelled() {
            close_session(&connection, &session).await;
            return Err(CaptureError::Stopped);
        }

        let start_token = fresh_token("start");
        let start_options = request_options(&start_token);
        let start_results = match portal_request(
            &connection,
            &screencast,
            "Start",
            &(session.clone(), "", start_options),
            &start_token,
            start_timeout,
            &cancel,
        )
        .await
        {
            Ok(results) => results,
            Err(err) => {
                close_session(&connection, &session).await;
                return Err(err);
            }
        };
        // Start consumes the previous single-use token and returns the next
        // one. Persist it even if a later step of this connection fails.
        match restore_token_from_results(&start_results) {
            Ok(token) => {
                if let Err(err) = store.set_screen_cast_token(token) {
                    eprintln!("ENAM: could not save ScreenCast restore token: {err}");
                }
            }
            Err(message) => {
                eprintln!("ENAM: {message}");
                if let Err(err) = store.set_screen_cast_token(None) {
                    eprintln!("ENAM: could not clear ScreenCast restore token: {err}");
                }
            }
        }
        if cancel.is_cancelled() {
            close_session(&connection, &session).await;
            return Err(CaptureError::Stopped);
        }
        let streams = match parse_streams(&start_results) {
            Ok(streams) => streams,
            Err(err) => {
                close_session(&connection, &session).await;
                return Err(err);
            }
        };
        let Some(portal_stream) = streams.into_iter().next() else {
            close_session(&connection, &session).await;
            return Err(CaptureError::Failed(
                "ScreenCast portal returned no streams".to_string(),
            ));
        };

        if cancel.is_cancelled() {
            close_session(&connection, &session).await;
            return Err(CaptureError::Stopped);
        }
        let open_reply = match dbus_call(
            "portal OpenPipeWireRemote",
            PORTAL_REQUEST_TIMEOUT,
            screencast.call_method("OpenPipeWireRemote", &(session.clone(), empty_options())),
        )
        .await
        {
            Ok(reply) => reply,
            Err(err) => {
                close_session(&connection, &session).await;
                return Err(err);
            }
        };
        if cancel.is_cancelled() {
            close_session(&connection, &session).await;
            return Err(CaptureError::Stopped);
        }
        let fd = match open_reply.body::<OwnedFd>() {
            Ok(fd) => fd,
            Err(err) => {
                close_session(&connection, &session).await;
                return Err(CaptureError::Failed(format!(
                    "portal OpenPipeWireRemote returned no PipeWire fd: {err}"
                )));
            }
        };

        let request_size = portal_stream
            .size
            .map(|(width, height)| (width.max(0) as u32, height.max(0) as u32));
        let stream = match PipeWireStream::connect(
            api,
            fd,
            portal_stream.node_id,
            request_size.unwrap_or((0, 0)),
        ) {
            Ok(stream) => stream,
            Err(err) => {
                close_session(&connection, &session).await;
                return Err(err);
            }
        };

        let position = portal_stream.position.unwrap_or((0, 0));
        let monitors = monitors_for_stream(position, portal_stream.size);
        Ok(Self {
            pipewire: Some(stream),
            session: Some(PortalSession {
                connection,
                path: session,
            }),
            monitors,
            stream_position: position,
            stream_size: portal_stream.size,
            stopped: false,
        })
    }

    fn captured_frame(&self, raw: RawFrame) -> CapturedFrame {
        let desktop_rect = match self.stream_size {
            Some((width, height)) => Rect {
                x: self.stream_position.0,
                y: self.stream_position.1,
                width,
                height,
            },
            None => Rect {
                x: self.stream_position.0,
                y: self.stream_position.1,
                width: raw.width.min(i32::MAX as u32) as i32,
                height: raw.height.min(i32::MAX as u32) as i32,
            },
        };
        CapturedFrame {
            width: raw.width,
            height: raw.height,
            pixels: raw.pixels,
            desktop_rect,
            monitor_index: Some(0),
        }
    }

    fn shutdown(&mut self) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        if let Some(mut stream) = self.pipewire.take() {
            stream.shutdown();
        }
        if let Some(session) = self.session.take() {
            future::block_on(session.close());
        }
    }
}

impl Drop for WaylandScreenCastCapture {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl FrameSource for WaylandScreenCastCapture {
    fn backend(&self) -> CaptureBackendKind {
        CaptureBackendKind::WaylandPortal
    }

    fn monitors(&self) -> Vec<MonitorInfo> {
        self.monitors.clone()
    }

    fn poll_frame(&mut self, timeout: Duration) -> Result<FramePoll, CaptureError> {
        if self.stopped {
            return Err(CaptureError::Stopped);
        }
        let Some(stream) = self.pipewire.as_mut() else {
            return Err(CaptureError::Stopped);
        };
        match stream.poll_raw(timeout)? {
            Some(raw) => Ok(FramePoll::Frame(self.captured_frame(raw))),
            None => Ok(FramePoll::NoNewFrame),
        }
    }

    fn stop(&mut self) {
        self.shutdown();
    }
}

fn monitors_for_stream(position: (i32, i32), size: Option<(i32, i32)>) -> Vec<MonitorInfo> {
    let rect = match size {
        Some((width, height)) if width > 0 && height > 0 => Rect {
            x: position.0,
            y: position.1,
            width,
            height,
        },
        _ => Rect {
            x: position.0,
            y: position.1,
            width: 0,
            height: 0,
        },
    };
    vec![MonitorInfo::new(0, "ScreenCast monitor", rect, true)]
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PortalStream {
    node_id: u32,
    position: Option<(i32, i32)>,
    size: Option<(i32, i32)>,
}

fn parse_streams(results: &HashMap<String, OwnedValue>) -> Result<Vec<PortalStream>, CaptureError> {
    let value = results.get("streams").ok_or_else(|| {
        CaptureError::Failed("ScreenCast portal Start response omitted streams".to_string())
    })?;
    let entries: Vec<(u32, HashMap<String, OwnedValue>)> =
        value.clone().try_into().map_err(|err| {
            CaptureError::Failed(format!(
                "ScreenCast portal returned an invalid streams list: {err}"
            ))
        })?;
    let mut streams = Vec::with_capacity(entries.len());
    for (node_id, props) in entries {
        let position = props
            .get("position")
            .and_then(|value| <(i32, i32)>::try_from(value.clone()).ok());
        let size = props
            .get("size")
            .and_then(|value| <(i32, i32)>::try_from(value.clone()).ok())
            .filter(|(width, height)| *width > 0 && *height > 0);
        streams.push(PortalStream {
            node_id,
            position,
            size,
        });
    }
    Ok(streams)
}

fn fresh_token(prefix: &str) -> String {
    let sequence = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    format!(
        "enam_sc_{prefix}_{:x}_{nanos:x}_{sequence:x}",
        std::process::id()
    )
}

fn request_path(unique_name: &str, handle_token: &str) -> String {
    let sender = unique_name.trim_start_matches(':').replace('.', "_");
    format!("{REQUEST_PATH_PREFIX}/{sender}/{handle_token}")
}

fn request_options(handle_token: &str) -> HashMap<&'static str, Value<'_>> {
    let mut options = HashMap::new();
    options.insert("handle_token", Value::from(handle_token));
    options
}

fn empty_options() -> HashMap<&'static str, Value<'static>> {
    HashMap::new()
}

fn session_handle_from_results(
    results: &HashMap<String, OwnedValue>,
) -> Result<OwnedObjectPath, CaptureError> {
    let value = results.get("session_handle").ok_or_else(|| {
        CaptureError::Failed("portal CreateSession response omitted session_handle".to_string())
    })?;
    if let Ok(path) = OwnedObjectPath::try_from(value.clone()) {
        return Ok(path);
    }
    let text = String::try_from(value.clone()).map_err(|err| {
        CaptureError::Failed(format!(
            "portal CreateSession returned an invalid session_handle: {err}"
        ))
    })?;
    OwnedObjectPath::try_from(text.as_str()).map_err(|err| {
        CaptureError::Failed(format!(
            "portal CreateSession returned an invalid session_handle path: {err}"
        ))
    })
}

async fn dbus_call<T, F>(
    operation: &'static str,
    timeout: Duration,
    call: F,
) -> Result<T, CaptureError>
where
    F: Future<Output = Result<T, zbus::Error>>,
{
    let call = async {
        call.await
            .map_err(|err| CaptureError::Failed(format!("{operation} failed: {err}")))
    };
    let timeout_future = async {
        Timer::after(timeout).await;
        Err(CaptureError::Timeout { operation, timeout })
    };
    future::or(call, timeout_future).await
}

async fn portal_request<B>(
    connection: &Connection,
    screencast: &Proxy<'_>,
    method: &'static str,
    body: &B,
    handle_token: &str,
    timeout: Duration,
    cancel: &CancellationToken,
) -> Result<HashMap<String, OwnedValue>, CaptureError>
where
    B: serde::Serialize + DynamicType,
{
    let unique_name = connection
        .unique_name()
        .map(|name| name.as_str())
        .ok_or_else(|| {
            CaptureError::Failed("D-Bus session connection has no unique name".to_string())
        })?;
    let predicted = request_path(unique_name, handle_token);
    let request_proxy = Proxy::new(
        connection,
        SCREENCAST_PORTAL_BUS_NAME,
        predicted.as_str(),
        REQUEST_INTERFACE,
    )
    .await
    .map_err(|err| {
        CaptureError::Failed(format!(
            "ScreenCast portal {method}: cannot watch request object: {err}"
        ))
    })?;
    let mut responses = request_proxy
        .receive_signal("Response")
        .await
        .map_err(|err| {
            CaptureError::Failed(format!(
                "ScreenCast portal {method}: cannot subscribe to Request.Response: {err}"
            ))
        })?;
    let reply = screencast.call_method(method, body).await.map_err(|err| {
        CaptureError::Failed(format!("ScreenCast portal {method} call failed: {err}"))
    })?;
    let returned_handle: OwnedObjectPath = reply.body().map_err(|err| {
        CaptureError::Failed(format!(
            "ScreenCast portal {method}: invalid request handle reply: {err}"
        ))
    })?;
    if returned_handle.as_str() != predicted {
        drop(responses);
        close_request(&request_proxy).await;
        return Err(CaptureError::Failed(format!(
            "ScreenCast portal {method} returned request handle {returned_handle} instead of \
             predicted {predicted}"
        )));
    }

    let deadline = Instant::now() + timeout;
    let message = loop {
        if cancel.is_cancelled() {
            drop(responses);
            close_request(&request_proxy).await;
            return Err(CaptureError::Stopped);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            drop(responses);
            close_request(&request_proxy).await;
            return Err(CaptureError::Timeout {
                operation: method,
                timeout,
            });
        }
        let slice = remaining.min(PORTAL_CANCEL_POLL);
        let outcome = future::or(async { Some(responses.next().await) }, async {
            Timer::after(slice).await;
            None
        })
        .await;
        if let Some(message) = outcome {
            break message;
        }
    };
    let Some(message) = message else {
        return Err(CaptureError::Failed(format!(
            "ScreenCast portal {method}: response stream ended early"
        )));
    };
    let (code, results): (u32, HashMap<String, OwnedValue>) = message.body().map_err(|err| {
        CaptureError::Failed(format!(
            "ScreenCast portal {method}: invalid Request.Response body: {err}"
        ))
    })?;
    match code {
        0 => Ok(results),
        1 => Err(CaptureError::PermissionDenied(format!(
            "ScreenCast portal {method} request was cancelled by the user"
        ))),
        2 => Err(CaptureError::Failed(format!(
            "ScreenCast portal {method} request failed (response code 2)"
        ))),
        other => Err(CaptureError::Failed(format!(
            "ScreenCast portal {method} returned unknown response code {other}"
        ))),
    }
}

async fn close_request(proxy: &Proxy<'_>) {
    let _ = future::or(
        async {
            let _ = proxy.call_method("Close", &()).await;
        },
        async {
            Timer::after(PORTAL_CLOSE_TIMEOUT).await;
        },
    )
    .await;
}

async fn close_session(connection: &Connection, session: &OwnedObjectPath) {
    let Ok(proxy) = Proxy::new(
        connection,
        SCREENCAST_PORTAL_BUS_NAME,
        session.as_str(),
        SESSION_INTERFACE,
    )
    .await
    else {
        return;
    };
    let _ = future::or(
        async {
            let _ = proxy.call_method("Close", &()).await;
        },
        async {
            Timer::after(PORTAL_CLOSE_TIMEOUT).await;
        },
    )
    .await;
}

// ---------------------------------------------------------------------------
// SPA POD shim
// ---------------------------------------------------------------------------

mod shim {
    use std::ffi::{c_int, c_void};

    pub fn available() -> bool {
        cfg!(enam_have_spa_shim)
    }

    #[cfg(enam_have_spa_shim)]
    extern "C" {
        fn enam_shim_build_video_pod(
            buffer: *mut c_void,
            capacity: usize,
            format: u32,
            width: u32,
            height: u32,
        ) -> usize;
        fn enam_shim_parse_video_pod(
            pod: *const c_void,
            size: usize,
            format: *mut u32,
            width: *mut u32,
            height: *mut u32,
        ) -> c_int;
        #[cfg(test)]
        fn enam_shim_spa_hook_size() -> usize;
        #[cfg(test)]
        fn enam_shim_spa_buffer_size() -> usize;
        #[cfg(test)]
        fn enam_shim_spa_data_size() -> usize;
        #[cfg(test)]
        fn enam_shim_spa_chunk_size() -> usize;
        #[cfg(test)]
        fn enam_shim_offsetof_spa_data_data() -> usize;
        #[cfg(test)]
        fn enam_shim_offsetof_spa_data_chunk() -> usize;
    }

    #[cfg(enam_have_spa_shim)]
    pub fn build_video_pod(buffer: &mut [u8], format: u32, width: u32, height: u32) -> usize {
        unsafe {
            enam_shim_build_video_pod(
                buffer.as_mut_ptr().cast(),
                buffer.len(),
                format,
                width,
                height,
            )
        }
    }

    #[cfg(not(enam_have_spa_shim))]
    pub fn build_video_pod(_buffer: &mut [u8], _format: u32, _width: u32, _height: u32) -> usize {
        0
    }

    #[cfg(enam_have_spa_shim)]
    pub fn parse_video_pod(pod: *const c_void) -> Result<(u32, u32, u32), c_int> {
        let mut format = 0u32;
        let mut width = 0u32;
        let mut height = 0u32;
        let rc = unsafe {
            enam_shim_parse_video_pod(pod, usize::MAX, &mut format, &mut width, &mut height)
        };
        if rc == 0 {
            Ok((format, width, height))
        } else {
            Err(rc)
        }
    }

    #[cfg(not(enam_have_spa_shim))]
    pub fn parse_video_pod(_pod: *const c_void) -> Result<(u32, u32, u32), c_int> {
        Err(-1)
    }

    #[cfg(all(test, enam_have_spa_shim))]
    pub fn abi_sizes() -> AbiSizes {
        AbiSizes {
            hook: unsafe { enam_shim_spa_hook_size() },
            buffer: unsafe { enam_shim_spa_buffer_size() },
            data: unsafe { enam_shim_spa_data_size() },
            chunk: unsafe { enam_shim_spa_chunk_size() },
            data_data_offset: unsafe { enam_shim_offsetof_spa_data_data() },
            data_chunk_offset: unsafe { enam_shim_offsetof_spa_data_chunk() },
        }
    }

    #[cfg(all(test, enam_have_spa_shim))]
    #[derive(Debug, PartialEq, Eq)]
    pub struct AbiSizes {
        pub hook: usize,
        pub buffer: usize,
        pub data: usize,
        pub chunk: usize,
        pub data_data_offset: usize,
        pub data_chunk_offset: usize,
    }
}

// ---------------------------------------------------------------------------
// PipeWire dynamic FFI
// ---------------------------------------------------------------------------

struct PwThreadLoop {
    _private: [u8; 0],
}
struct PwContext {
    _private: [u8; 0],
}
struct PwCore {
    _private: [u8; 0],
}
struct PwStream {
    _private: [u8; 0],
}
struct PwProperties {
    _private: [u8; 0],
}

#[repr(C)]
struct SpaBuffer {
    n_metas: u32,
    n_datas: u32,
    metas: *mut c_void,
    datas: *mut SpaData,
}

#[repr(C)]
struct SpaData {
    data_type: u32,
    flags: u32,
    fd: i64,
    mapoffset: u32,
    maxsize: u32,
    data: *mut c_void,
    chunk: *mut SpaChunk,
}

#[repr(C)]
struct SpaChunk {
    offset: u32,
    size: u32,
    stride: i32,
    flags: i32,
}

#[repr(C)]
struct PwBuffer {
    buffer: *mut SpaBuffer,
}

#[repr(C, align(8))]
#[derive(Default)]
struct SpaHookStorage([u64; 8]);

#[repr(C)]
struct PwStreamEvents {
    version: u32,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    state_changed: Option<unsafe extern "C" fn(*mut c_void, c_int, c_int, *const c_char)>,
    control_info: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
    io_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *mut c_void, u32)>,
    param_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
    add_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    remove_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    process: Option<unsafe extern "C" fn(*mut c_void)>,
    drained: Option<unsafe extern "C" fn(*mut c_void)>,
    command: Option<unsafe extern "C" fn(*mut c_void, *const c_void)>,
    trigger_done: Option<unsafe extern "C" fn(*mut c_void)>,
}

type PwPropertiesNew = unsafe extern "C" fn(*const c_char, ...) -> *mut PwProperties;

struct PipeWireApi {
    pw_init: unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char),
    thread_loop_new: unsafe extern "C" fn(*const c_char, *const c_void) -> *mut PwThreadLoop,
    thread_loop_get_loop: unsafe extern "C" fn(*mut PwThreadLoop) -> *mut c_void,
    thread_loop_start: unsafe extern "C" fn(*mut PwThreadLoop) -> c_int,
    thread_loop_stop: unsafe extern "C" fn(*mut PwThreadLoop),
    thread_loop_lock: unsafe extern "C" fn(*mut PwThreadLoop),
    thread_loop_unlock: unsafe extern "C" fn(*mut PwThreadLoop),
    thread_loop_destroy: unsafe extern "C" fn(*mut PwThreadLoop),
    context_new: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> *mut PwContext,
    context_destroy: unsafe extern "C" fn(*mut PwContext),
    context_connect_fd:
        unsafe extern "C" fn(*mut PwContext, c_int, *mut c_void, usize) -> *mut PwCore,
    core_disconnect: unsafe extern "C" fn(*mut PwCore) -> c_int,
    properties_new: PwPropertiesNew,
    stream_new:
        unsafe extern "C" fn(*mut PwCore, *const c_char, *mut PwProperties) -> *mut PwStream,
    stream_add_listener: unsafe extern "C" fn(
        *mut PwStream,
        *mut SpaHookStorage,
        *const PwStreamEvents,
        *mut c_void,
    ),
    stream_connect:
        unsafe extern "C" fn(*mut PwStream, c_int, u32, c_int, *const *const c_void, u32) -> c_int,
    stream_disconnect: unsafe extern "C" fn(*mut PwStream) -> c_int,
    stream_destroy: unsafe extern "C" fn(*mut PwStream),
    stream_dequeue_buffer: unsafe extern "C" fn(*mut PwStream) -> *mut PwBuffer,
    stream_queue_buffer: unsafe extern "C" fn(*mut PwStream, *mut PwBuffer) -> c_int,
    _library: libloading::Library,
}

fn load_symbol<T: Copy>(library: &libloading::Library, name: &[u8]) -> Result<T, String> {
    let symbol = unsafe { library.get::<T>(name) }
        .map(|symbol| *symbol)
        .map_err(|err| {
            let printable = String::from_utf8_lossy(&name[..name.len().saturating_sub(1)]);
            format!("missing PipeWire symbol {printable}: {err}")
        })?;
    Ok(symbol)
}

impl PipeWireApi {
    fn load() -> Result<Self, String> {
        let library = unsafe { libloading::Library::new("libpipewire-0.3.so.0") }
            .or_else(|_| unsafe { libloading::Library::new("libpipewire-0.3.so") })
            .map_err(|err| format!("cannot load libpipewire-0.3: {err}"))?;
        let api = Self {
            pw_init: load_symbol(&library, b"pw_init\0")?,
            thread_loop_new: load_symbol(&library, b"pw_thread_loop_new\0")?,
            thread_loop_get_loop: load_symbol(&library, b"pw_thread_loop_get_loop\0")?,
            thread_loop_start: load_symbol(&library, b"pw_thread_loop_start\0")?,
            thread_loop_stop: load_symbol(&library, b"pw_thread_loop_stop\0")?,
            thread_loop_lock: load_symbol(&library, b"pw_thread_loop_lock\0")?,
            thread_loop_unlock: load_symbol(&library, b"pw_thread_loop_unlock\0")?,
            thread_loop_destroy: load_symbol(&library, b"pw_thread_loop_destroy\0")?,
            context_new: load_symbol(&library, b"pw_context_new\0")?,
            context_destroy: load_symbol(&library, b"pw_context_destroy\0")?,
            context_connect_fd: load_symbol(&library, b"pw_context_connect_fd\0")?,
            core_disconnect: load_symbol(&library, b"pw_core_disconnect\0")?,
            properties_new: load_symbol(&library, b"pw_properties_new\0")?,
            stream_new: load_symbol(&library, b"pw_stream_new\0")?,
            stream_add_listener: load_symbol(&library, b"pw_stream_add_listener\0")?,
            stream_connect: load_symbol(&library, b"pw_stream_connect\0")?,
            stream_disconnect: load_symbol(&library, b"pw_stream_disconnect\0")?,
            stream_destroy: load_symbol(&library, b"pw_stream_destroy\0")?,
            stream_dequeue_buffer: load_symbol(&library, b"pw_stream_dequeue_buffer\0")?,
            stream_queue_buffer: load_symbol(&library, b"pw_stream_queue_buffer\0")?,
            _library: library,
        };
        Ok(api)
    }
}

fn pipewire_api() -> Result<&'static PipeWireApi, CaptureError> {
    static API: OnceLock<Result<PipeWireApi, String>> = OnceLock::new();
    match API.get_or_init(|| {
        let api = PipeWireApi::load()?;
        unsafe {
            (api.pw_init)(ptr::null_mut(), ptr::null_mut());
        }
        Ok(api)
    }) {
        Ok(api) => Ok(api),
        Err(err) => Err(CaptureError::Unavailable(format!(
            "PipeWire runtime unavailable: {err}"
        ))),
    }
}

struct RawFrame {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

#[derive(Clone, Copy)]
struct NegotiatedFormat {
    format: u32,
    width: u32,
    height: u32,
}

struct StreamState {
    format: Option<NegotiatedFormat>,
    pending: Option<RawFrame>,
    stream_state: c_int,
    error: Option<String>,
}

struct StreamShared {
    state: Mutex<StreamState>,
    condvar: Condvar,
}

struct StreamInner {
    stream: *mut PwStream,
    shared: Arc<StreamShared>,
    dequeue: unsafe extern "C" fn(*mut PwStream) -> *mut PwBuffer,
    queue: unsafe extern "C" fn(*mut PwStream, *mut PwBuffer) -> c_int,
    _hook: Box<SpaHookStorage>,
}

unsafe impl Send for StreamInner {}

static STREAM_EVENTS: PwStreamEvents = PwStreamEvents {
    version: 2,
    destroy: None,
    state_changed: Some(on_state_changed),
    control_info: None,
    io_changed: None,
    param_changed: Some(on_param_changed),
    add_buffer: None,
    remove_buffer: None,
    process: Some(on_process),
    drained: None,
    command: None,
    trigger_done: None,
};

struct PipeWireStream {
    thread_loop: *mut PwThreadLoop,
    thread_loop_started: bool,
    context: *mut PwContext,
    core: *mut PwCore,
    stream: *mut PwStream,
    _inner: Box<StreamInner>,
    shared: Arc<StreamShared>,
    stopped: bool,
}

type StreamSetup = (
    *mut PwCore,
    *mut PwStream,
    Box<StreamInner>,
    Arc<StreamShared>,
);

// The stream is only driven while owned by the observation worker thread; no
// PipeWire objects are shared across threads except through StreamShared.
unsafe impl Send for PipeWireStream {}

impl PipeWireStream {
    fn connect(
        api: &'static PipeWireApi,
        fd: OwnedFd,
        node_id: u32,
        request_size: (u32, u32),
    ) -> Result<Self, CaptureError> {
        let thread_loop = unsafe { (api.thread_loop_new)(c"enam-capture".as_ptr(), ptr::null()) };
        if thread_loop.is_null() {
            return Err(CaptureError::Failed(
                "cannot create PipeWire thread loop".to_string(),
            ));
        }
        let loop_ptr = unsafe { (api.thread_loop_get_loop)(thread_loop) };
        if loop_ptr.is_null() {
            unsafe { (api.thread_loop_destroy)(thread_loop) };
            return Err(CaptureError::Failed(
                "cannot get PipeWire loop from thread loop".to_string(),
            ));
        }
        let context = unsafe { (api.context_new)(loop_ptr, ptr::null_mut(), 0) };
        if context.is_null() {
            unsafe { (api.thread_loop_destroy)(thread_loop) };
            return Err(CaptureError::Failed(
                "cannot create PipeWire context".to_string(),
            ));
        }

        unsafe { (api.thread_loop_lock)(thread_loop) };
        let setup = Self::setup_locked(api, context, fd, node_id, request_size);
        unsafe { (api.thread_loop_unlock)(thread_loop) };
        let (core, stream, inner, shared) = match setup {
            Ok(parts) => parts,
            Err(err) => {
                unsafe { (api.thread_loop_destroy)(thread_loop) };
                return Err(err);
            }
        };

        if unsafe { (api.thread_loop_start)(thread_loop) } < 0 {
            unsafe {
                (api.thread_loop_lock)(thread_loop);
                let _ = (api.stream_disconnect)(stream);
                (api.stream_destroy)(stream);
                if !core.is_null() {
                    let _ = (api.core_disconnect)(core);
                }
                (api.context_destroy)(context);
                (api.thread_loop_unlock)(thread_loop);
                (api.thread_loop_destroy)(thread_loop);
            }
            return Err(CaptureError::Failed(format!(
                "cannot start PipeWire thread loop: {}",
                std::io::Error::last_os_error()
            )));
        }

        Ok(Self {
            thread_loop,
            thread_loop_started: true,
            context,
            core,
            stream,
            _inner: inner,
            shared,
            stopped: false,
        })
    }

    fn setup_locked(
        api: &'static PipeWireApi,
        context: *mut PwContext,
        fd: OwnedFd,
        node_id: u32,
        request_size: (u32, u32),
    ) -> Result<StreamSetup, CaptureError> {
        let raw_fd = fd.into_raw_fd();
        let core = unsafe { (api.context_connect_fd)(context, raw_fd, ptr::null_mut(), 0) };
        if core.is_null() {
            unsafe { (api.context_destroy)(context) };
            return Err(CaptureError::Failed(format!(
                "cannot connect to PipeWire remote: {}",
                std::io::Error::last_os_error()
            )));
        }
        let props = unsafe {
            (api.properties_new)(
                c"media.type".as_ptr(),
                c"Video".as_ptr(),
                c"media.category".as_ptr(),
                c"Capture".as_ptr(),
                c"media.role".as_ptr(),
                c"Screen".as_ptr(),
                ptr::null::<std::ffi::c_char>(),
            )
        };
        if props.is_null() {
            unsafe {
                let _ = (api.core_disconnect)(core);
                (api.context_destroy)(context);
            }
            return Err(CaptureError::Failed(
                "cannot create PipeWire stream properties".to_string(),
            ));
        }
        let stream = unsafe { (api.stream_new)(core, c"enam-capture".as_ptr(), props) };
        if stream.is_null() {
            unsafe {
                let _ = (api.core_disconnect)(core);
                (api.context_destroy)(context);
            }
            return Err(CaptureError::Failed(
                "cannot create PipeWire stream".to_string(),
            ));
        }

        let shared = Arc::new(StreamShared {
            state: Mutex::new(StreamState {
                format: None,
                pending: None,
                stream_state: 0,
                error: None,
            }),
            condvar: Condvar::new(),
        });
        let hook = Box::new(SpaHookStorage::default());
        let mut inner = Box::new(StreamInner {
            stream,
            shared: Arc::clone(&shared),
            dequeue: api.stream_dequeue_buffer,
            queue: api.stream_queue_buffer,
            _hook: hook,
        });
        let hook_ptr: *mut SpaHookStorage = &mut *inner._hook;
        unsafe {
            (api.stream_add_listener)(
                stream,
                hook_ptr,
                &STREAM_EVENTS,
                (&mut *inner as *mut StreamInner).cast(),
            );
        }

        let mut pods = Vec::with_capacity(REQUESTED_FORMATS.len());
        for format in REQUESTED_FORMATS {
            let mut buffer = PodBuffer([0u8; 1024]);
            let size = shim::build_video_pod(&mut buffer.0, format, request_size.0, request_size.1);
            if size == 0 {
                unsafe {
                    (api.stream_destroy)(stream);
                    let _ = (api.core_disconnect)(core);
                    (api.context_destroy)(context);
                }
                return Err(CaptureError::Unavailable(
                    "cannot build SPA video format parameters".to_string(),
                ));
            }
            pods.push(buffer);
        }
        let params: Vec<*const c_void> = pods.iter().map(|pod| pod.0.as_ptr().cast()).collect();
        let rc = unsafe {
            (api.stream_connect)(
                stream,
                PW_DIRECTION_INPUT,
                node_id,
                PW_STREAM_FLAGS,
                params.as_ptr(),
                params.len() as u32,
            )
        };
        if rc < 0 {
            unsafe {
                let _ = (api.stream_disconnect)(stream);
                (api.stream_destroy)(stream);
                let _ = (api.core_disconnect)(core);
                (api.context_destroy)(context);
            }
            return Err(CaptureError::Failed(format!(
                "cannot connect PipeWire capture stream (error {rc}): {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok((core, stream, inner, shared))
    }

    fn poll_raw(&mut self, timeout: Duration) -> Result<Option<RawFrame>, CaptureError> {
        if self.stopped {
            return Err(CaptureError::Stopped);
        }
        let deadline = Instant::now() + timeout;
        let mut guard = lock_state(&self.shared);
        loop {
            if let Some(error) = guard.error.clone() {
                return Err(CaptureError::Failed(format!(
                    "PipeWire screen capture failed: {error}"
                )));
            }
            if guard.stream_state == PW_STREAM_STATE_ERROR {
                return Err(CaptureError::Failed(
                    "PipeWire stream entered the error state".to_string(),
                ));
            }
            if let Some(frame) = guard.pending.take() {
                return Ok(Some(frame));
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            let remaining = deadline.saturating_duration_since(now);
            let (next, _) = self
                .shared
                .condvar
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next;
        }
    }

    fn shutdown(&mut self) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        if let Ok(api) = pipewire_api() {
            unsafe {
                (api.thread_loop_lock)(self.thread_loop);
                if !self.stream.is_null() {
                    let _ = (api.stream_disconnect)(self.stream);
                    (api.stream_destroy)(self.stream);
                    self.stream = ptr::null_mut();
                }
                if !self.core.is_null() {
                    let _ = (api.core_disconnect)(self.core);
                    self.core = ptr::null_mut();
                }
                if !self.context.is_null() {
                    (api.context_destroy)(self.context);
                    self.context = ptr::null_mut();
                }
                (api.thread_loop_unlock)(self.thread_loop);
                if self.thread_loop_started {
                    (api.thread_loop_stop)(self.thread_loop);
                    self.thread_loop_started = false;
                }
                if !self.thread_loop.is_null() {
                    (api.thread_loop_destroy)(self.thread_loop);
                    self.thread_loop = ptr::null_mut();
                }
            }
        }
    }
}

impl Drop for PipeWireStream {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[repr(C, align(8))]
struct PodBuffer([u8; 1024]);

fn lock_state(shared: &StreamShared) -> MutexGuard<'_, StreamState> {
    shared
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

unsafe extern "C" fn on_state_changed(
    data: *mut c_void,
    _old: c_int,
    state: c_int,
    error: *const c_char,
) {
    if data.is_null() {
        return;
    }
    let inner = unsafe { &*(data as *const StreamInner) };
    let message = if error.is_null() {
        None
    } else {
        Some(
            unsafe { CStr::from_ptr(error) }
                .to_string_lossy()
                .into_owned(),
        )
    };
    let mut guard = lock_state(&inner.shared);
    guard.stream_state = state;
    if let Some(message) = message {
        if !message.is_empty() && guard.error.is_none() {
            guard.error = Some(message);
        }
    }
    if state == PW_STREAM_STATE_ERROR && guard.error.is_none() {
        guard.error = Some("PipeWire stream entered the error state".to_string());
    }
    inner.shared.condvar.notify_all();
}

unsafe extern "C" fn on_param_changed(data: *mut c_void, id: u32, param: *const c_void) {
    if data.is_null() || id != SPA_PARAM_FORMAT || param.is_null() {
        return;
    }
    let inner = unsafe { &*(data as *const StreamInner) };
    let parsed = shim::parse_video_pod(param);
    let mut guard = lock_state(&inner.shared);
    match parsed {
        Ok((format, width, height)) if is_supported_spa_format(format) => {
            guard.format = Some(NegotiatedFormat {
                format,
                width,
                height,
            });
        }
        Ok((format, _, _)) => {
            if guard.error.is_none() {
                guard.error = Some(format!(
                    "PipeWire negotiated unsupported video format {format}"
                ));
            }
        }
        Err(rc) => {
            if guard.error.is_none() {
                guard.error = Some(format!(
                    "PipeWire returned an invalid video format parameter (code {rc})"
                ));
            }
        }
    }
    inner.shared.condvar.notify_all();
}

unsafe extern "C" fn on_process(data: *mut c_void) {
    if data.is_null() {
        return;
    }
    let inner = unsafe { &*(data as *const StreamInner) };
    if inner.stream.is_null() {
        return;
    }
    let pw_buffer = unsafe { (inner.dequeue)(inner.stream) };
    if pw_buffer.is_null() {
        return;
    }
    let result = unsafe { extract_raw_frame(inner, pw_buffer) };
    {
        let mut guard = lock_state(&inner.shared);
        match result {
            Ok(Some(frame)) => {
                guard.pending = Some(frame);
                inner.shared.condvar.notify_all();
            }
            Ok(None) => {}
            Err(message) => {
                if guard.error.is_none() {
                    guard.error = Some(message);
                }
                inner.shared.condvar.notify_all();
            }
        }
    }
    let _ = unsafe { (inner.queue)(inner.stream, pw_buffer) };
}

unsafe fn extract_raw_frame(
    inner: &StreamInner,
    pw_buffer: *mut PwBuffer,
) -> Result<Option<RawFrame>, String> {
    let format = {
        let guard = lock_state(&inner.shared);
        guard.format
    };
    let Some(format) = format else {
        return Ok(None);
    };
    let spa_buffer = unsafe { (*pw_buffer).buffer };
    if spa_buffer.is_null() {
        return Err("PipeWire returned a buffer without SPA data".to_string());
    }
    let spa_buffer = unsafe { &*spa_buffer };
    if spa_buffer.n_datas == 0 || spa_buffer.datas.is_null() {
        return Err("PipeWire buffer has no data planes".to_string());
    }
    let data = unsafe { &*spa_buffer.datas };
    if data.data.is_null() || data.chunk.is_null() {
        return Err("PipeWire did not provide a mapped CPU frame buffer".to_string());
    }
    let chunk = unsafe { &*data.chunk };
    if chunk.flags & SPA_CHUNK_FLAG_CORRUPTED != 0 {
        return Err("PipeWire buffer chunk is marked corrupted".to_string());
    }
    if chunk.flags & SPA_CHUNK_FLAG_EMPTY != 0 || chunk.size == 0 {
        return Ok(None);
    }
    let maxsize = data.maxsize as usize;
    if maxsize == 0 {
        return Err("PipeWire buffer has zero mapped size".to_string());
    }
    let offset = (chunk.offset as usize) % maxsize;
    let size = chunk.size as usize;
    if size > maxsize - offset {
        return Err(format!(
            "PipeWire buffer chunk ({size} bytes at offset {offset}) exceeds mapped size {maxsize}"
        ));
    }
    let base = data.data.cast::<u8>();
    let bytes = unsafe { std::slice::from_raw_parts(base.add(offset), size) };
    let pixels = convert_spa_frame(
        bytes,
        format.width,
        format.height,
        chunk.stride,
        format.format,
    )?;
    Ok(Some(RawFrame {
        width: format.width,
        height: format.height,
        pixels,
    }))
}

fn is_supported_spa_format(format: u32) -> bool {
    matches!(
        format,
        SPA_VIDEO_FORMAT_RGBX
            | SPA_VIDEO_FORMAT_BGRX
            | SPA_VIDEO_FORMAT_XRGB
            | SPA_VIDEO_FORMAT_XBGR
            | SPA_VIDEO_FORMAT_RGBA
            | SPA_VIDEO_FORMAT_BGRA
            | SPA_VIDEO_FORMAT_ARGB
            | SPA_VIDEO_FORMAT_ABGR
    )
}

fn convert_spa_pixel(pixel: &[u8; 4], format: u32) -> [u8; 4] {
    match format {
        SPA_VIDEO_FORMAT_RGBX => [pixel[0], pixel[1], pixel[2], 255],
        SPA_VIDEO_FORMAT_BGRX => [pixel[2], pixel[1], pixel[0], 255],
        SPA_VIDEO_FORMAT_XRGB => [pixel[1], pixel[2], pixel[3], 255],
        SPA_VIDEO_FORMAT_XBGR => [pixel[3], pixel[2], pixel[1], 255],
        SPA_VIDEO_FORMAT_RGBA => *pixel,
        SPA_VIDEO_FORMAT_BGRA => [pixel[2], pixel[1], pixel[0], pixel[3]],
        SPA_VIDEO_FORMAT_ARGB => [pixel[1], pixel[2], pixel[3], pixel[0]],
        SPA_VIDEO_FORMAT_ABGR => [pixel[3], pixel[2], pixel[1], pixel[0]],
        _ => [0, 0, 0, 255],
    }
}

fn convert_spa_frame(
    data: &[u8],
    width: u32,
    height: u32,
    stride: i32,
    format: u32,
) -> Result<Vec<u8>, String> {
    if !is_supported_spa_format(format) {
        return Err(format!("unsupported SPA video format {format}"));
    }
    if width == 0 || height == 0 {
        return Err(format!(
            "SPA video frame has empty dimensions {width}x{height}"
        ));
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| "SPA video frame dimensions overflow".to_string())?;
    if pixels > MAX_FRAME_PIXELS {
        return Err(format!(
            "SPA video frame {width}x{height} exceeds {} pixels",
            MAX_FRAME_PIXELS
        ));
    }
    if stride == 0 {
        return Err("SPA video frame has zero stride".to_string());
    }
    let abs_stride = stride.unsigned_abs() as usize;
    let width_usize = width as usize;
    let height_usize = height as usize;
    let row_bytes = width_usize
        .checked_mul(4)
        .ok_or_else(|| "SPA video row size overflow".to_string())?;
    if abs_stride < row_bytes {
        return Err(format!(
            "SPA video stride {abs_stride} is smaller than row size {row_bytes}"
        ));
    }
    let required = abs_stride
        .checked_mul(height_usize.saturating_sub(1))
        .and_then(|bytes| bytes.checked_add(row_bytes))
        .ok_or_else(|| "SPA video buffer size overflow".to_string())?;
    if data.len() < required {
        return Err(format!(
            "SPA video buffer is too short: {} bytes, need {required}",
            data.len()
        ));
    }
    let mut rgba = Vec::with_capacity(row_bytes * height_usize);
    for row in 0..height_usize {
        let source_row = if stride < 0 {
            height_usize - 1 - row
        } else {
            row
        };
        let start = source_row * abs_stride;
        let row_slice = &data[start..start + row_bytes];
        for pixel in row_slice.as_chunks::<4>().0 {
            rgba.extend_from_slice(&convert_spa_pixel(pixel, format));
        }
    }
    Ok(rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_all_requested_spa_pixel_layouts_to_rgba() {
        let rgbx = convert_spa_frame(&[1, 2, 3, 0], 1, 1, 4, SPA_VIDEO_FORMAT_RGBX).unwrap();
        assert_eq!(rgbx, vec![1, 2, 3, 255]);
        let bgrx = convert_spa_frame(&[1, 2, 3, 0], 1, 1, 4, SPA_VIDEO_FORMAT_BGRX).unwrap();
        assert_eq!(bgrx, vec![3, 2, 1, 255]);
        let xrgb = convert_spa_frame(&[0, 1, 2, 3], 1, 1, 4, SPA_VIDEO_FORMAT_XRGB).unwrap();
        assert_eq!(xrgb, vec![1, 2, 3, 255]);
        let xbgr = convert_spa_frame(&[0, 1, 2, 3], 1, 1, 4, SPA_VIDEO_FORMAT_XBGR).unwrap();
        assert_eq!(xbgr, vec![3, 2, 1, 255]);
        let rgba = convert_spa_frame(&[10, 20, 30, 40], 1, 1, 4, SPA_VIDEO_FORMAT_RGBA).unwrap();
        assert_eq!(rgba, vec![10, 20, 30, 40]);
        let bgra = convert_spa_frame(&[10, 20, 30, 40], 1, 1, 4, SPA_VIDEO_FORMAT_BGRA).unwrap();
        assert_eq!(bgra, vec![30, 20, 10, 40]);
        let argb = convert_spa_frame(&[40, 10, 20, 30], 1, 1, 4, SPA_VIDEO_FORMAT_ARGB).unwrap();
        assert_eq!(argb, vec![10, 20, 30, 40]);
        let abgr = convert_spa_frame(&[40, 30, 20, 10], 1, 1, 4, SPA_VIDEO_FORMAT_ABGR).unwrap();
        assert_eq!(abgr, vec![10, 20, 30, 40]);
    }

    #[test]
    fn converts_strided_rows_with_positive_and_negative_stride() {
        // 2x2 BGRx with 4 bytes padding per row.
        let data = [
            0, 0, 255, 0, 0, 255, 0, 0, 0xAA, 0xBB, 0xCC, 0xDD, 255, 0, 0, 0, 0, 0, 255, 0, 0x11,
            0x22, 0x33, 0x44,
        ];
        let rgba = convert_spa_frame(&data, 2, 2, 12, SPA_VIDEO_FORMAT_BGRX).unwrap();
        assert_eq!(
            rgba,
            vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 0, 0, 255]
        );

        // Negative stride stores rows bottom-up in memory: the bottom row
        // (blue, red) comes first, then the top row (red, green).
        let bottom_up = [255, 0, 0, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 255, 0, 0];
        let rgba = convert_spa_frame(&bottom_up, 2, 2, -8, SPA_VIDEO_FORMAT_BGRX).unwrap();
        assert_eq!(
            rgba,
            vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 0, 0, 255]
        );
    }

    #[test]
    fn rejects_invalid_frame_geometry_and_format() {
        assert!(convert_spa_frame(&[0; 4], 0, 1, 4, SPA_VIDEO_FORMAT_BGRX).is_err());
        assert!(convert_spa_frame(&[0; 4], 1, 1, 4, 99).is_err());
        assert!(convert_spa_frame(&[0; 4], 1, 1, 0, SPA_VIDEO_FORMAT_BGRX).is_err());
        assert!(convert_spa_frame(&[0; 4], 2, 1, 4, SPA_VIDEO_FORMAT_BGRX).is_err());
        assert!(convert_spa_frame(&[0; 8], 2, 2, 8, SPA_VIDEO_FORMAT_BGRX).is_err());
    }

    #[test]
    fn portal_helpers_build_tokens_paths_and_descriptions() {
        let first = fresh_token("start");
        let second = fresh_token("start");
        assert_ne!(first, second);
        assert!(first.starts_with("enam_sc_start_"));
        assert_eq!(
            request_path(":1.42", "token"),
            "/org/freedesktop/portal/desktop/request/1_42/token"
        );
        assert_eq!(
            describe_screencast_source_types(7),
            "monitor, window, virtual"
        );
        assert_eq!(describe_screencast_source_types(1), "monitor");
        assert_eq!(describe_screencast_source_types(0), "none");
        assert_eq!(describe_cursor_modes(7), "hidden, embedded, metadata");
        assert_eq!(describe_cursor_modes(2), "embedded");
        assert_eq!(describe_cursor_modes(0), "none");
    }

    #[test]
    fn monitors_for_stream_preserve_portal_position_and_size() {
        let monitors = monitors_for_stream((1920, 0), Some((2560, 1440)));
        assert_eq!(monitors.len(), 1);
        assert_eq!(monitors[0].index, 0);
        assert!(monitors[0].primary);
        assert_eq!(
            monitors[0].rect,
            Rect {
                x: 1920,
                y: 0,
                width: 2560,
                height: 1440
            }
        );
        let fallback = monitors_for_stream((0, 0), None);
        assert_eq!(fallback[0].rect.width, 0);
    }

    #[cfg(enam_have_spa_shim)]
    #[test]
    fn rust_ffi_layouts_match_spa_headers() {
        use crate::platform::wayland_capture::shim::abi_sizes;
        let sizes = abi_sizes();
        assert!(sizes.hook <= std::mem::size_of::<SpaHookStorage>());
        assert_eq!(sizes.buffer, std::mem::size_of::<SpaBuffer>());
        assert_eq!(sizes.data, std::mem::size_of::<SpaData>());
        assert_eq!(sizes.chunk, std::mem::size_of::<SpaChunk>());
        assert_eq!(sizes.data_data_offset, std::mem::offset_of!(SpaData, data));
        assert_eq!(
            sizes.data_chunk_offset,
            std::mem::offset_of!(SpaData, chunk)
        );
    }

    #[cfg(enam_have_spa_shim)]
    #[test]
    fn spa_shim_builds_valid_format_pod_round_trip() {
        let mut buffer = PodBuffer([0u8; 1024]);
        let size = shim::build_video_pod(&mut buffer.0, SPA_VIDEO_FORMAT_BGRX, 1920, 1080);
        assert!((8..=1024).contains(&size));
        let (format, width, height) = shim::parse_video_pod(buffer.0.as_ptr().cast()).unwrap();
        assert_eq!(format, SPA_VIDEO_FORMAT_BGRX);
        assert_eq!((width, height), (1920, 1080));

        let mut unknown_size = PodBuffer([0u8; 1024]);
        let size = shim::build_video_pod(&mut unknown_size.0, SPA_VIDEO_FORMAT_RGBA, 0, 0);
        assert!((8..=1024).contains(&size));
    }

    #[test]
    fn unsupported_capture_targets_are_rejected_before_portal_prompt() {
        let err = future::block_on(WaylandScreenCastCapture::connect_async(
            CaptureTarget::Monitor(2),
            Duration::from_millis(1),
            CancellationToken::new(),
            PortalPermissionStore::in_memory(),
        ))
        .err()
        .expect("monitor index must be rejected");
        assert!(matches!(err, CaptureError::Failed(_)));

        let err = future::block_on(WaylandScreenCastCapture::connect_async(
            CaptureTarget::AllMonitors,
            Duration::from_millis(1),
            CancellationToken::new(),
            PortalPermissionStore::in_memory(),
        ))
        .err()
        .expect("all monitors must be rejected");
        assert!(matches!(err, CaptureError::Failed(_)));
    }
}
