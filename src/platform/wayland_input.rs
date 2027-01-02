//! Wayland input backend through the XDG RemoteDesktop portal.
//!
//! Pointer, button, wheel and keyboard input are injected through
//! `org.freedesktop.portal.RemoteDesktop`. Starting a session makes the portal
//! ask the user to grant keyboard and pointer access. Absolute pointer
//! coordinates require a ScreenCast stream to map desktop coordinates, so this
//! backend honestly reports `pointer_absolute = false` and only claims relative
//! pointer motion, buttons, wheel scrolling and keyboard/text entry.

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_io::Timer;
use futures_lite::{future, StreamExt};
use xkeysym::{key, Keysym};
use zbus::zvariant::{DynamicType, OwnedObjectPath, OwnedValue, Value};
use zbus::{Connection, Proxy};

use crate::control::action::{DesktopAction, Key, KeyChord, Modifiers, MouseButton, NamedKey};
use crate::control::backend::{InputBackend, InputCapabilities, InputError};
use crate::control::cancellation::CancellationToken;
use crate::platform::portal_permissions::{
    apply_persistence_options, default_store, restore_token_from_results, PortalPermissionStore,
};

pub const PORTAL_BUS_NAME: &str = "org.freedesktop.portal.Desktop";
pub const PORTAL_OBJECT_PATH: &str = "/org/freedesktop/portal/desktop";
pub const REMOTE_DESKTOP_INTERFACE: &str = "org.freedesktop.portal.RemoteDesktop";
const REQUEST_INTERFACE: &str = "org.freedesktop.portal.Request";
const SESSION_INTERFACE: &str = "org.freedesktop.portal.Session";
const REQUEST_PATH_PREFIX: &str = "/org/freedesktop/portal/desktop/request";

/// Device type bit masks used by the RemoteDesktop portal.
pub const DEVICE_KEYBOARD: u32 = 1;
pub const DEVICE_POINTER: u32 = 2;
pub const DEVICE_TOUCHSCREEN: u32 = 4;

const PORTAL_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const PORTAL_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const PORTAL_START_TIMEOUT: Duration = Duration::from_secs(120);
const PORTAL_NOTIFY_TIMEOUT: Duration = Duration::from_secs(5);
const PORTAL_CLOSE_TIMEOUT: Duration = Duration::from_secs(1);
const PORTAL_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(2);

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(0);

/// Device types ENAM asks the portal for. Touchscreen is not implemented.
pub fn requested_device_types() -> u32 {
    DEVICE_KEYBOARD | DEVICE_POINTER
}

/// Human-readable list of the known device bits in `mask`.
pub fn describe_device_types(mask: u32) -> String {
    let mut names = Vec::new();
    if mask & DEVICE_KEYBOARD != 0 {
        names.push("keyboard");
    }
    if mask & DEVICE_POINTER != 0 {
        names.push("pointer");
    }
    if mask & DEVICE_TOUCHSCREEN != 0 {
        names.push("touchscreen");
    }
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(", ")
    }
}

/// What the portal advertises without opening a permission dialog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaylandPortalProbe {
    pub version: u32,
    pub available_device_types: u32,
}

/// Query the RemoteDesktop portal interface and its supported device types.
///
/// This only reads D-Bus properties and never starts a session, so it cannot
/// trigger a permission prompt.
pub fn probe_wayland_portal() -> Result<WaylandPortalProbe, InputError> {
    future::block_on(async {
        let never = CancellationToken::new();
        let connection = portal_call(
            &never,
            PORTAL_PROBE_TIMEOUT,
            "connect to the D-Bus session bus",
            Connection::session(),
        )
        .await
        .map_err(portal_unavailable)?;
        let remote = Proxy::new(
            &connection,
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            REMOTE_DESKTOP_INTERFACE,
        )
        .await
        .map_err(|err| {
            InputError::Unavailable(format!("cannot create RemoteDesktop proxy: {err}"))
        })?;
        let version = portal_call(
            &never,
            PORTAL_PROBE_TIMEOUT,
            "read RemoteDesktop version",
            remote.get_property::<u32>("version"),
        )
        .await
        .map_err(portal_unavailable)?;
        let available_device_types = portal_call(
            &never,
            PORTAL_PROBE_TIMEOUT,
            "read RemoteDesktop AvailableDeviceTypes",
            remote.get_property::<u32>("AvailableDeviceTypes"),
        )
        .await
        .map_err(portal_unavailable)?;
        Ok(WaylandPortalProbe {
            version,
            available_device_types,
        })
    })
}

fn portal_unavailable(err: InputError) -> InputError {
    match err {
        InputError::Unavailable(reason) => InputError::Unavailable(reason),
        InputError::Failure(reason) => InputError::Unavailable(format!(
            "Wayland RemoteDesktop portal unavailable: {reason}"
        )),
        other => other,
    }
}

/// Real Wayland input backend backed by an active RemoteDesktop session.
pub struct WaylandPortalInput {
    connection: Connection,
    remote: Proxy<'static>,
    session: OwnedObjectPath,
    capabilities: InputCapabilities,
}

impl WaylandPortalInput {
    /// Open a RemoteDesktop session, prompting the user for keyboard and
    /// pointer access with a bounded wait for the permission dialog. On later
    /// connections the remembered portal restore token avoids prompting again
    /// until the permission is revoked in the desktop privacy settings.
    pub fn connect() -> Result<Self, InputError> {
        Self::connect_with_store(default_store())
    }

    /// Like [`Self::connect`], with a custom wait for the portal permission
    /// dialog.
    pub fn connect_with_timeout(start_timeout: Duration) -> Result<Self, InputError> {
        Self::connect_with_timeout_and_store(start_timeout, default_store())
    }

    /// Connect using a specific restore-token store, sharing in-memory state
    /// with the rest of the application.
    pub fn connect_with_store(store: PortalPermissionStore) -> Result<Self, InputError> {
        Self::connect_with_timeout_and_store(PORTAL_START_TIMEOUT, store)
    }

    pub fn connect_with_timeout_and_store(
        start_timeout: Duration,
        store: PortalPermissionStore,
    ) -> Result<Self, InputError> {
        future::block_on(Self::connect_async(start_timeout, store))
    }

    async fn connect_async(
        start_timeout: Duration,
        store: PortalPermissionStore,
    ) -> Result<Self, InputError> {
        let never = CancellationToken::new();
        let connection = portal_call(
            &never,
            PORTAL_CONNECT_TIMEOUT,
            "connect to the D-Bus session bus",
            Connection::session(),
        )
        .await
        .map_err(portal_unavailable)?;
        let remote = Proxy::new(
            &connection,
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            REMOTE_DESKTOP_INTERFACE,
        )
        .await
        .map_err(|err| {
            InputError::Unavailable(format!("cannot create RemoteDesktop proxy: {err}"))
        })?;
        let portal_version = portal_call(
            &never,
            PORTAL_CONNECT_TIMEOUT,
            "query RemoteDesktop version",
            remote.get_property::<u32>("version"),
        )
        .await
        .map_err(portal_unavailable)?;
        let available_types = portal_call(
            &never,
            PORTAL_CONNECT_TIMEOUT,
            "query RemoteDesktop AvailableDeviceTypes",
            remote.get_property::<u32>("AvailableDeviceTypes"),
        )
        .await
        .map_err(portal_unavailable)?;
        let requested = requested_device_types();
        if available_types & requested != requested {
            return Err(InputError::Unavailable(format!(
                "portal backend supports {} but ENAM needs {}",
                describe_device_types(available_types),
                describe_device_types(requested)
            )));
        }

        let create_token = fresh_token("create");
        let session_token = fresh_token("session");
        let mut create_options: HashMap<&str, Value<'_>> = HashMap::new();
        create_options.insert("handle_token", Value::from(create_token.as_str()));
        create_options.insert("session_handle_token", Value::from(session_token.as_str()));
        let create_results = portal_request(
            &connection,
            &remote,
            "CreateSession",
            &(create_options,),
            &create_token,
            PORTAL_REQUEST_TIMEOUT,
        )
        .await?;
        let session = session_handle_from_results(&create_results)?;

        let restore_token = store.remote_desktop_token();
        let select_token = fresh_token("select");
        let mut select_options = request_options(&select_token);
        select_options.insert("types", Value::from(requested));
        if portal_version >= 2 {
            apply_persistence_options(&mut select_options, restore_token.as_deref());
        }
        if let Err(err) = portal_request(
            &connection,
            &remote,
            "SelectDevices",
            &(session.clone(), select_options),
            &select_token,
            PORTAL_REQUEST_TIMEOUT,
        )
        .await
        {
            close_session(&connection, &session).await;
            return Err(err);
        }

        let start_token = fresh_token("start");
        let start_options = request_options(&start_token);
        let start_results = match portal_request(
            &connection,
            &remote,
            "Start",
            &(session.clone(), "", start_options),
            &start_token,
            start_timeout,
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
        if portal_version >= 2 {
            match restore_token_from_results(&start_results) {
                Ok(token) => {
                    if let Err(err) = store.set_remote_desktop_token(token) {
                        eprintln!("ENAM: could not save RemoteDesktop restore token: {err}");
                    }
                }
                Err(message) => {
                    eprintln!("ENAM: {message}");
                    if let Err(err) = store.set_remote_desktop_token(None) {
                        eprintln!("ENAM: could not clear RemoteDesktop restore token: {err}");
                    }
                }
            }
        }
        let granted = match granted_devices_from_results(&start_results) {
            Ok(devices) => devices,
            Err(err) => {
                close_session(&connection, &session).await;
                return Err(err);
            }
        };

        Ok(Self {
            connection,
            remote,
            session,
            capabilities: capabilities_for_devices(granted),
        })
    }

    fn send_keysym_event(
        &self,
        event: KeysymEvent,
        cancel: &CancellationToken,
    ) -> Result<(), InputError> {
        cancel.check()?;
        let body = (
            self.session.clone(),
            empty_options(),
            event.keysym() as i32,
            u32::from(event.pressed()),
        );
        future::block_on(portal_call(
            cancel,
            PORTAL_NOTIFY_TIMEOUT,
            "NotifyKeyboardKeysym",
            self.remote.call_method("NotifyKeyboardKeysym", &body),
        ))
        .map(|_| ())
    }

    fn send_keysym_events(
        &self,
        events: &[KeysymEvent],
        cancel: &CancellationToken,
    ) -> Result<(), InputError> {
        for event in events {
            self.send_keysym_event(*event, cancel)?;
        }
        Ok(())
    }

    fn notify_pointer_motion_relative(
        &self,
        dx: i32,
        dy: i32,
        cancel: &CancellationToken,
    ) -> Result<(), InputError> {
        cancel.check()?;
        let body = (
            self.session.clone(),
            empty_options(),
            f64::from(dx),
            f64::from(dy),
        );
        future::block_on(portal_call(
            cancel,
            PORTAL_NOTIFY_TIMEOUT,
            "NotifyPointerMotion",
            self.remote.call_method("NotifyPointerMotion", &body),
        ))
        .map(|_| ())
    }

    fn notify_pointer_button(
        &self,
        button: MouseButton,
        pressed: bool,
        cancel: &CancellationToken,
    ) -> Result<(), InputError> {
        cancel.check()?;
        let body = (
            self.session.clone(),
            empty_options(),
            evdev_button(button),
            if pressed { 1_u32 } else { 0_u32 },
        );
        future::block_on(portal_call(
            cancel,
            PORTAL_NOTIFY_TIMEOUT,
            "NotifyPointerButton",
            self.remote.call_method("NotifyPointerButton", &body),
        ))
        .map(|_| ())
    }

    fn notify_scroll_axis(
        &self,
        axis: u32,
        steps: i32,
        cancel: &CancellationToken,
    ) -> Result<(), InputError> {
        cancel.check()?;
        let body = (self.session.clone(), empty_options(), axis, steps);
        future::block_on(portal_call(
            cancel,
            PORTAL_NOTIFY_TIMEOUT,
            "NotifyPointerAxisDiscrete",
            self.remote.call_method("NotifyPointerAxisDiscrete", &body),
        ))
        .map(|_| ())
    }
}

impl InputBackend for WaylandPortalInput {
    fn capabilities(&self) -> InputCapabilities {
        self.capabilities.clone()
    }

    fn perform(
        &mut self,
        action: &DesktopAction,
        cancel: &CancellationToken,
    ) -> Result<(), InputError> {
        cancel.check()?;
        match action {
            DesktopAction::PointerMove { .. } => Err(InputError::Unsupported {
                action: "pointer_move",
                reason: "Wayland RemoteDesktop portal needs a ScreenCast stream mapping for \
                         absolute pointer coordinates"
                    .to_string(),
            }),
            DesktopAction::PointerClick { .. } => Err(InputError::Unsupported {
                action: "pointer_click",
                reason: "Wayland RemoteDesktop portal needs a ScreenCast stream mapping for \
                         absolute pointer coordinates"
                    .to_string(),
            }),
            DesktopAction::PointerMoveRelative { dx, dy } => {
                self.notify_pointer_motion_relative(*dx, *dy, cancel)
            }
            DesktopAction::PointerDown { button } => {
                self.notify_pointer_button(*button, true, cancel)
            }
            DesktopAction::PointerUp { button } => {
                self.notify_pointer_button(*button, false, cancel)
            }
            DesktopAction::Scroll { delta_x, delta_y } => {
                for (axis, steps) in scroll_plan(*delta_x, *delta_y) {
                    self.notify_scroll_axis(axis, steps, cancel)?;
                }
                Ok(())
            }
            DesktopAction::TypeText { text } => {
                for ch in text.chars() {
                    cancel.check()?;
                    let events = plan_text_char(ch)?;
                    self.send_keysym_events(&events, cancel)?;
                }
                Ok(())
            }
            DesktopAction::KeyPress { chord } => {
                let events = plan_key_press(*chord)?;
                self.send_keysym_events(&events, cancel)
            }
            DesktopAction::KeyDown { chord } => {
                let events = plan_key_down(*chord)?;
                self.send_keysym_events(&events, cancel)
            }
            DesktopAction::KeyUp { chord } => {
                let events = plan_key_up(*chord)?;
                self.send_keysym_events(&events, cancel)
            }
            DesktopAction::Wait { .. } => Ok(()),
        }
    }
}

impl Drop for WaylandPortalInput {
    fn drop(&mut self) {
        let connection = self.connection.clone();
        let session = self.session.clone();
        future::block_on(async move {
            close_session(&connection, &session).await;
        });
    }
}

fn fresh_token(prefix: &str) -> String {
    let sequence = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    format!(
        "enam_{prefix}_{:x}_{nanos:x}_{sequence:x}",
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
) -> Result<OwnedObjectPath, InputError> {
    let value = results.get("session_handle").ok_or_else(|| {
        InputError::Failure("portal CreateSession response omitted session_handle".to_string())
    })?;
    if let Ok(path) = OwnedObjectPath::try_from(value.clone()) {
        return Ok(path);
    }
    // The portal specification types `session_handle` in CreateSession results
    // as a string holding an object path (some implementations send `o`).
    let text = String::try_from(value.clone()).map_err(|err| {
        InputError::Failure(format!(
            "portal CreateSession returned an invalid session_handle: {err}"
        ))
    })?;
    OwnedObjectPath::try_from(text.as_str()).map_err(|err| {
        InputError::Failure(format!(
            "portal CreateSession returned an invalid session_handle path: {err}"
        ))
    })
}

fn granted_devices_from_results(results: &HashMap<String, OwnedValue>) -> Result<u32, InputError> {
    let value = results.get("devices").ok_or_else(|| {
        InputError::Failure("portal Start response omitted granted devices".to_string())
    })?;
    u32::try_from(value).map_err(|err| {
        InputError::Failure(format!(
            "portal Start returned an invalid devices mask: {err}"
        ))
    })
}

fn capabilities_for_devices(devices: u32) -> InputCapabilities {
    let keyboard = devices & DEVICE_KEYBOARD != 0;
    let pointer = devices & DEVICE_POINTER != 0;
    InputCapabilities {
        pointer,
        pointer_absolute: false,
        keyboard,
        text_entry: keyboard,
        horizontal_scroll: pointer,
        description: "Wayland XDG RemoteDesktop portal (relative pointer, buttons, scroll, \
                      keyboard/text; absolute pointer needs a ScreenCast stream mapping)"
            .to_string(),
    }
}

async fn portal_call<T, F>(
    cancel: &CancellationToken,
    timeout: Duration,
    context: &str,
    call: F,
) -> Result<T, InputError>
where
    F: Future<Output = Result<T, zbus::Error>>,
{
    let call = async {
        call.await
            .map_err(|err| InputError::Failure(format!("{context} failed: {err}")))
    };
    let cancellation = async {
        loop {
            if cancel.is_cancelled() {
                return Err(InputError::Cancelled);
            }
            Timer::after(CANCEL_POLL_INTERVAL).await;
        }
    };
    let timeout_future = async {
        Timer::after(timeout).await;
        Err(InputError::Failure(format!(
            "{context} timed out after {} ms",
            timeout.as_millis()
        )))
    };
    future::or(future::or(call, cancellation), timeout_future).await
}

async fn portal_request<B>(
    connection: &Connection,
    remote: &Proxy<'_>,
    method: &'static str,
    body: &B,
    handle_token: &str,
    timeout: Duration,
) -> Result<HashMap<String, OwnedValue>, InputError>
where
    B: serde::Serialize + DynamicType,
{
    let unique_name = connection
        .unique_name()
        .map(|name| name.as_str())
        .ok_or_else(|| {
            InputError::Failure("D-Bus session connection has no unique name".to_string())
        })?;
    let predicted = request_path(unique_name, handle_token);
    let request_proxy = Proxy::new(
        connection,
        PORTAL_BUS_NAME,
        predicted.as_str(),
        REQUEST_INTERFACE,
    )
    .await
    .map_err(|err| {
        InputError::Failure(format!(
            "portal {method}: cannot watch request object: {err}"
        ))
    })?;
    let mut responses = request_proxy
        .receive_signal("Response")
        .await
        .map_err(|err| {
            InputError::Failure(format!(
                "portal {method}: cannot subscribe to Request.Response: {err}"
            ))
        })?;
    let reply = remote
        .call_method(method, body)
        .await
        .map_err(|err| InputError::Failure(format!("portal {method} call failed: {err}")))?;
    let returned_handle: OwnedObjectPath = reply.body().map_err(|err| {
        InputError::Failure(format!(
            "portal {method}: invalid request handle reply: {err}"
        ))
    })?;
    if returned_handle.as_str() != predicted {
        drop(responses);
        close_request(&request_proxy).await;
        return Err(InputError::Failure(format!(
            "portal {method} returned request handle {returned_handle} instead of predicted \
             {predicted}"
        )));
    }

    let outcome = future::or(async { Some(responses.next().await) }, async {
        Timer::after(timeout).await;
        None
    })
    .await;
    let Some(message) = outcome else {
        drop(responses);
        close_request(&request_proxy).await;
        return Err(InputError::Failure(format!(
            "portal {method} timed out after {} ms",
            timeout.as_millis()
        )));
    };
    let Some(message) = message else {
        return Err(InputError::Failure(format!(
            "portal {method}: response stream ended early"
        )));
    };
    let (code, results): (u32, HashMap<String, OwnedValue>) = message.body().map_err(|err| {
        InputError::Failure(format!(
            "portal {method}: invalid Request.Response body: {err}"
        ))
    })?;
    match code {
        0 => Ok(results),
        1 => Err(InputError::Failure(format!(
            "portal {method} request was cancelled"
        ))),
        2 => Err(InputError::Failure(format!(
            "portal {method} request failed (response code 2)"
        ))),
        other => Err(InputError::Failure(format!(
            "portal {method} returned unknown response code {other}"
        ))),
    }
}

async fn close_request(proxy: &Proxy<'_>) {
    let _ = future::or(
        async { proxy.call_method("Close", &()).await.map(|_| ()) },
        async {
            Timer::after(PORTAL_CLOSE_TIMEOUT).await;
            Ok::<(), zbus::Error>(())
        },
    )
    .await;
}

async fn close_session(connection: &Connection, session: &OwnedObjectPath) {
    let Ok(proxy) = Proxy::new(
        connection,
        PORTAL_BUS_NAME,
        session.as_str(),
        SESSION_INTERFACE,
    )
    .await
    else {
        return;
    };
    let _ = future::or(
        async { proxy.call_method("Close", &()).await.map(|_| ()) },
        async {
            Timer::after(PORTAL_CLOSE_TIMEOUT).await;
            Ok::<(), zbus::Error>(())
        },
    )
    .await;
}

fn evdev_button(button: MouseButton) -> i32 {
    match button {
        MouseButton::Left => 0x110,
        MouseButton::Middle => 0x112,
        MouseButton::Right => 0x111,
    }
}

fn scroll_plan(delta_x: i32, delta_y: i32) -> Vec<(u32, i32)> {
    // Portal axis 0 is vertical with positive steps scrolling down, while
    // ENAM's positive delta_y scrolls up. Axis 1 is horizontal with positive
    // steps scrolling right, matching ENAM's positive delta_x.
    let mut plan = Vec::new();
    if delta_y != 0 {
        plan.push((0, -delta_y));
    }
    if delta_x != 0 {
        plan.push((1, delta_x));
    }
    plan
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeysymEvent {
    Press(u32),
    Release(u32),
}

impl KeysymEvent {
    fn keysym(self) -> u32 {
        match self {
            Self::Press(keysym) | Self::Release(keysym) => keysym,
        }
    }

    fn pressed(self) -> bool {
        matches!(self, Self::Press(_))
    }
}

fn named_keysym(named: NamedKey) -> u32 {
    match named {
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
    }
}

/// Resolve a logical key to a keysym plus whether Shift must be held
/// explicitly. ASCII uppercase letters are normalized to their lowercase
/// keysym with an explicit shift; non-ASCII keysyms are passed through for the
/// compositor's keymap to resolve.
fn key_keysym_plan(key: Key) -> Option<(u32, bool)> {
    match key {
        Key::Named(named) => Some((named_keysym(named), false)),
        Key::Char(ch) if !ch.is_control() => {
            if ch.is_ascii_uppercase() {
                Some((ch.to_ascii_lowercase() as u32, true))
            } else {
                let keysym = Keysym::from_char(ch).raw();
                if keysym == 0 {
                    None
                } else {
                    Some((keysym, false))
                }
            }
        }
        Key::Char(_) => None,
    }
}

fn modifier_keysyms(modifiers: Modifiers, implicit_shift: bool) -> Vec<u32> {
    let mut sequence = Vec::new();
    if modifiers.ctrl {
        sequence.push(key::Control_L);
    }
    if modifiers.alt {
        sequence.push(key::Alt_L);
    }
    if modifiers.shift || implicit_shift {
        sequence.push(key::Shift_L);
    }
    if modifiers.super_key {
        sequence.push(key::Super_L);
    }
    sequence
}

fn plan_key_down(chord: KeyChord) -> Result<Vec<KeysymEvent>, InputError> {
    let (keysym, implicit_shift) = key_keysym_plan(chord.key)
        .ok_or_else(|| InputError::Failure(format!("no keysym for key {:?}", chord.key)))?;
    let modifiers = modifier_keysyms(chord.modifiers, implicit_shift);
    let mut events = Vec::with_capacity(modifiers.len() + 1);
    events.extend(modifiers.iter().map(|&keysym| KeysymEvent::Press(keysym)));
    events.push(KeysymEvent::Press(keysym));
    Ok(events)
}

fn plan_key_up(chord: KeyChord) -> Result<Vec<KeysymEvent>, InputError> {
    let (keysym, implicit_shift) = key_keysym_plan(chord.key)
        .ok_or_else(|| InputError::Failure(format!("no keysym for key {:?}", chord.key)))?;
    let modifiers = modifier_keysyms(chord.modifiers, implicit_shift);
    let mut events = Vec::with_capacity(modifiers.len() + 1);
    events.push(KeysymEvent::Release(keysym));
    events.extend(
        modifiers
            .iter()
            .rev()
            .map(|&keysym| KeysymEvent::Release(keysym)),
    );
    Ok(events)
}

fn plan_key_press(chord: KeyChord) -> Result<Vec<KeysymEvent>, InputError> {
    let mut events = plan_key_down(chord)?;
    events.extend(plan_key_up(chord)?);
    Ok(events)
}

fn plan_text_char(ch: char) -> Result<Vec<KeysymEvent>, InputError> {
    match ch {
        '\n' | '\r' => {
            let enter = named_keysym(NamedKey::Enter);
            Ok(vec![KeysymEvent::Press(enter), KeysymEvent::Release(enter)])
        }
        '\t' => {
            let tab = named_keysym(NamedKey::Tab);
            Ok(vec![KeysymEvent::Press(tab), KeysymEvent::Release(tab)])
        }
        _ => {
            let (keysym, implicit_shift) = key_keysym_plan(Key::Char(ch)).ok_or_else(|| {
                InputError::Failure(format!("no keysym for character U+{:04X}", ch as u32))
            })?;
            let mut events = Vec::new();
            if implicit_shift {
                events.push(KeysymEvent::Press(key::Shift_L));
            }
            events.push(KeysymEvent::Press(keysym));
            events.push(KeysymEvent::Release(keysym));
            if implicit_shift {
                events.push(KeysymEvent::Release(key::Shift_L));
            }
            Ok(events)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::action::ClickCount;

    fn press(keysym: u32) -> KeysymEvent {
        KeysymEvent::Press(keysym)
    }

    fn release(keysym: u32) -> KeysymEvent {
        KeysymEvent::Release(keysym)
    }

    #[test]
    fn requested_devices_are_keyboard_and_pointer_only() {
        assert_eq!(requested_device_types(), 3);
        assert_eq!(requested_device_types(), DEVICE_KEYBOARD | DEVICE_POINTER);
        assert_eq!(describe_device_types(7), "keyboard, pointer, touchscreen");
        assert_eq!(describe_device_types(DEVICE_POINTER), "pointer");
        assert_eq!(describe_device_types(0), "none");
    }

    #[test]
    fn request_path_matches_portal_sender_scheme() {
        assert_eq!(
            request_path(":1.1706", "enam_create_abc"),
            "/org/freedesktop/portal/desktop/request/1_1706/enam_create_abc"
        );
        assert_eq!(
            request_path(":1.42", "token"),
            "/org/freedesktop/portal/desktop/request/1_42/token"
        );
    }

    #[test]
    fn fresh_tokens_are_valid_path_elements_and_unique() {
        let first = fresh_token("create");
        let second = fresh_token("create");
        assert_ne!(first, second);
        for token in [&first, &second] {
            assert!(token.starts_with("enam_create_"));
            assert!(token
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_'));
        }
    }

    #[test]
    fn capabilities_follow_granted_devices_without_absolute_pointer() {
        let all = capabilities_for_devices(DEVICE_KEYBOARD | DEVICE_POINTER);
        assert!(all.pointer);
        assert!(all.keyboard);
        assert!(all.text_entry);
        assert!(all.horizontal_scroll);
        assert!(!all.pointer_absolute);
        assert!(all.supports(&DesktopAction::PointerMoveRelative { dx: 1, dy: -1 }));
        assert!(all.supports(&DesktopAction::PointerDown {
            button: MouseButton::Left
        }));
        assert!(all.supports(&DesktopAction::PointerUp {
            button: MouseButton::Right
        }));
        assert!(all.supports(&DesktopAction::Scroll {
            delta_x: 1,
            delta_y: 0
        }));
        assert!(all.supports(&DesktopAction::TypeText {
            text: "abc".to_string()
        }));
        assert!(all.supports(&DesktopAction::KeyPress {
            chord: KeyChord::key(Key::Named(NamedKey::Enter))
        }));
        assert!(!all.supports(&DesktopAction::PointerMove { x: 10, y: 10 }));
        assert!(!all.supports(&DesktopAction::PointerClick {
            x: 10,
            y: 10,
            button: MouseButton::Left,
            count: ClickCount::Single,
        }));

        let keyboard_only = capabilities_for_devices(DEVICE_KEYBOARD);
        assert!(keyboard_only.keyboard);
        assert!(keyboard_only.text_entry);
        assert!(!keyboard_only.pointer);
        assert!(!keyboard_only.horizontal_scroll);
        assert!(!keyboard_only.supports(&DesktopAction::Scroll {
            delta_x: 0,
            delta_y: 1
        }));
        assert!(keyboard_only.supports(&DesktopAction::KeyDown {
            chord: KeyChord::key(Key::Char('x'))
        }));

        let pointer_only = capabilities_for_devices(DEVICE_POINTER);
        assert!(pointer_only.pointer);
        assert!(pointer_only.horizontal_scroll);
        assert!(!pointer_only.keyboard);
        assert!(!pointer_only.text_entry);
        assert!(!pointer_only.supports(&DesktopAction::TypeText {
            text: "x".to_string()
        }));

        let none = capabilities_for_devices(0);
        assert!(!none.pointer);
        assert!(!none.keyboard);
        assert!(none.supports(&DesktopAction::Wait { milliseconds: 1 }));
        assert!(!none.supports(&DesktopAction::PointerMoveRelative { dx: 1, dy: 1 }));
    }

    #[test]
    fn mouse_buttons_use_evdev_codes() {
        assert_eq!(evdev_button(MouseButton::Left), 0x110);
        assert_eq!(evdev_button(MouseButton::Middle), 0x112);
        assert_eq!(evdev_button(MouseButton::Right), 0x111);
    }

    #[test]
    fn scroll_plan_matches_portal_axis_and_sign_conventions() {
        assert_eq!(scroll_plan(0, 0), Vec::<(u32, i32)>::new());
        assert_eq!(scroll_plan(0, 3), vec![(0, -3)]);
        assert_eq!(scroll_plan(0, -2), vec![(0, 2)]);
        assert_eq!(scroll_plan(4, 0), vec![(1, 4)]);
        assert_eq!(scroll_plan(-5, 0), vec![(1, -5)]);
        assert_eq!(scroll_plan(2, 3), vec![(0, -3), (1, 2)]);
    }

    #[test]
    fn key_plans_map_named_keys_and_ascii() {
        assert_eq!(
            key_keysym_plan(Key::Named(NamedKey::Enter)),
            Some((0xff0d, false))
        );
        assert_eq!(
            key_keysym_plan(Key::Named(NamedKey::Tab)),
            Some((0xff09, false))
        );
        assert_eq!(
            key_keysym_plan(Key::Named(NamedKey::Escape)),
            Some((0xff1b, false))
        );
        assert_eq!(
            key_keysym_plan(Key::Named(NamedKey::F12)),
            Some((0xffc9, false))
        );
        assert_eq!(key_keysym_plan(Key::Char('a')), Some((0x61, false)));
        assert_eq!(key_keysym_plan(Key::Char('Z')), Some((0x7a, true)));
        assert_eq!(key_keysym_plan(Key::Char(' ')), Some((0x20, false)));
        assert_eq!(key_keysym_plan(Key::Char('!')), Some((0x21, false)));
        assert_eq!(key_keysym_plan(Key::Char('\n')), None);
    }

    #[test]
    fn non_ascii_keysyms_are_passed_through_unchanged() {
        assert_eq!(key_keysym_plan(Key::Char('é')), Some((0xe9, false)));
        assert_eq!(key_keysym_plan(Key::Char('É')), Some((0xc9, false)));
        assert_eq!(key_keysym_plan(Key::Char('€')), Some((0x20ac, false)));
    }

    #[test]
    fn chord_plans_press_modifiers_in_order_and_release_in_reverse() {
        let chord = KeyChord::new(
            Modifiers {
                ctrl: true,
                alt: true,
                shift: true,
                super_key: true,
            },
            Key::Char('a'),
        );
        assert_eq!(
            plan_key_down(chord).unwrap(),
            vec![
                press(key::Control_L),
                press(key::Alt_L),
                press(key::Shift_L),
                press(key::Super_L),
                press(0x61),
            ]
        );
        assert_eq!(
            plan_key_up(chord).unwrap(),
            vec![
                release(0x61),
                release(key::Super_L),
                release(key::Shift_L),
                release(key::Alt_L),
                release(key::Control_L),
            ]
        );
    }

    #[test]
    fn uppercase_letters_add_one_implicit_shift() {
        let chord = KeyChord::key(Key::Char('A'));
        assert_eq!(
            plan_key_down(chord).unwrap(),
            vec![press(key::Shift_L), press(0x61)]
        );
        assert_eq!(
            plan_key_up(chord).unwrap(),
            vec![release(0x61), release(key::Shift_L)]
        );

        let explicit = KeyChord::new(Modifiers::shift(), Key::Char('A'));
        assert_eq!(
            plan_key_press(explicit).unwrap(),
            vec![
                press(key::Shift_L),
                press(0x61),
                release(0x61),
                release(key::Shift_L),
            ]
        );
    }

    #[test]
    fn key_press_taps_named_and_non_ascii_characters() {
        assert_eq!(
            plan_key_press(KeyChord::key(Key::Named(NamedKey::Enter))).unwrap(),
            vec![press(0xff0d), release(0xff0d)]
        );
        assert_eq!(
            plan_key_press(KeyChord::key(Key::Char('é'))).unwrap(),
            vec![press(0xe9), release(0xe9)]
        );
        assert_eq!(
            plan_key_press(KeyChord::key(Key::Char('É'))).unwrap(),
            vec![press(0xc9), release(0xc9)]
        );
    }

    #[test]
    fn session_handle_accepts_portal_string_path_results() {
        let mut results = HashMap::new();
        results.insert(
            "session_handle".to_string(),
            OwnedValue::from(Value::from(
                "/org/freedesktop/portal/desktop/session/1_42/enam_create_abc",
            )),
        );
        let path = session_handle_from_results(&results).unwrap();
        assert_eq!(
            path.as_str(),
            "/org/freedesktop/portal/desktop/session/1_42/enam_create_abc"
        );

        let mut invalid = HashMap::new();
        invalid.insert(
            "session_handle".to_string(),
            OwnedValue::from(Value::from("not/a/valid/path")),
        );
        assert!(session_handle_from_results(&invalid).is_err());
        assert!(session_handle_from_results(&HashMap::new()).is_err());
    }

    #[test]
    fn text_plan_maps_whitespace_controls_to_named_keys() {
        assert_eq!(
            plan_text_char('\n').unwrap(),
            vec![press(0xff0d), release(0xff0d)]
        );
        assert_eq!(
            plan_text_char('\r').unwrap(),
            vec![press(0xff0d), release(0xff0d)]
        );
        assert_eq!(
            plan_text_char('\t').unwrap(),
            vec![press(0xff09), release(0xff09)]
        );
        assert_eq!(
            plan_text_char('A').unwrap(),
            vec![
                press(key::Shift_L),
                press(0x61),
                release(0x61),
                release(key::Shift_L),
            ]
        );
        assert_eq!(
            plan_text_char('é').unwrap(),
            vec![press(0xe9), release(0xe9)]
        );
        assert!(plan_text_char('\0').is_err());
    }
}
