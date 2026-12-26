//! Wayland RemoteDesktop portal integration checks.
//!
//! The probe check runs when a D-Bus session bus and RemoteDesktop portal are
//! available and skips cleanly otherwise. Starting a live session and injecting
//! input requires `ENAM_PORTAL_LIVE=1` because the portal shows a permission
//! dialog and the test sends real input events.

use enam::control::action::DesktopAction;
use enam::control::backend::{InputBackend, InputError};
use enam::control::cancellation::CancellationToken;
use enam::platform::wayland_input::{probe_wayland_portal, WaylandPortalInput};

#[test]
fn portal_probe_reports_remote_desktop_properties_when_available() {
    if std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_none() {
        eprintln!("skipping Wayland portal probe: no D-Bus session bus");
        return;
    }
    match probe_wayland_portal() {
        Ok(probe) => {
            assert!(
                probe.version >= 1,
                "unexpected RemoteDesktop portal version: {}",
                probe.version
            );
            assert_ne!(probe.available_device_types, 0);
        }
        Err(err) => {
            eprintln!("skipping Wayland portal probe: {err}");
        }
    }
}

#[test]
fn portal_session_grants_devices_and_accepts_relative_motion_when_live() {
    if std::env::var_os("ENAM_PORTAL_LIVE").is_none() {
        eprintln!(
            "skipping live Wayland portal test: set ENAM_PORTAL_LIVE=1 and accept the portal dialog"
        );
        return;
    }

    let mut backend =
        WaylandPortalInput::connect().expect("connect to the Wayland RemoteDesktop portal");
    let capabilities = backend.capabilities();
    assert!(
        capabilities.pointer,
        "portal granted no pointer: {}",
        capabilities.description
    );
    assert!(
        capabilities.keyboard,
        "portal granted no keyboard: {}",
        capabilities.description
    );
    assert!(!capabilities.pointer_absolute);

    let cancel = CancellationToken::new();
    assert!(matches!(
        backend.perform(&DesktopAction::PointerMove { x: 1, y: 1 }, &cancel),
        Err(InputError::Unsupported { .. })
    ));
    backend
        .perform(
            &DesktopAction::PointerMoveRelative { dx: 0, dy: 0 },
            &cancel,
        )
        .expect("portal should accept relative pointer motion");
    // Dropping the backend closes the portal session.
}
