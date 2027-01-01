//! Central desktop-action executor.
//!
//! Every computer action must pass through this executor. It validates the
//! action, checks granted permissions and live screen geometry, enforces
//! cancellation, and only then delegates to the platform input backend.

use std::fmt;
use std::time::Duration;

use super::action::{ActionError, DesktopAction};
use super::backend::{InputBackend, InputCapabilities, InputError};
use super::cancellation::CancellationToken;
use super::geometry::{GeometryError, ScreenGeometry};
use super::permissions::{PermissionDenied, PermissionSet};

/// Why an action was rejected or failed. No input is generated for errors
/// raised before backend execution.
#[derive(Debug, Clone, PartialEq)]
pub enum ExecutionError {
    Validation(ActionError),
    Geometry(GeometryError),
    Permission(PermissionDenied),
    Cancelled,
    Backend(InputError),
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(err) => write!(f, "invalid action: {err}"),
            Self::Geometry(err) => write!(f, "invalid coordinates: {err}"),
            Self::Permission(err) => write!(f, "{err}"),
            Self::Cancelled => write!(f, "action cancelled"),
            Self::Backend(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for ExecutionError {}

impl From<ActionError> for ExecutionError {
    fn from(err: ActionError) -> Self {
        Self::Validation(err)
    }
}

impl From<GeometryError> for ExecutionError {
    fn from(err: GeometryError) -> Self {
        Self::Geometry(err)
    }
}

impl From<PermissionDenied> for ExecutionError {
    fn from(err: PermissionDenied) -> Self {
        Self::Permission(err)
    }
}

impl From<InputError> for ExecutionError {
    fn from(err: InputError) -> Self {
        match err {
            InputError::Cancelled => Self::Cancelled,
            other => Self::Backend(other),
        }
    }
}

/// Sole entry point between the assistant and real desktop input.
pub struct ActionExecutor {
    backend: Box<dyn InputBackend>,
    geometry: ScreenGeometry,
    permissions: PermissionSet,
}

impl ActionExecutor {
    pub fn new(
        backend: Box<dyn InputBackend>,
        geometry: ScreenGeometry,
        permissions: PermissionSet,
    ) -> Self {
        Self {
            backend,
            geometry,
            permissions,
        }
    }

    pub fn capabilities(&self) -> InputCapabilities {
        self.backend.capabilities()
    }

    pub fn geometry(&self) -> &ScreenGeometry {
        &self.geometry
    }

    pub fn permissions(&self) -> PermissionSet {
        self.permissions
    }

    pub fn set_permissions(&mut self, permissions: PermissionSet) {
        self.permissions = permissions;
    }

    /// Refresh the desktop geometry used for coordinate validation after a
    /// newer observation reports a monitor layout change.
    pub fn set_geometry(&mut self, geometry: ScreenGeometry) {
        self.geometry = geometry;
    }

    /// Validate an action before execution without generating any input.
    /// The agent calls this during its VALIDATE phase; [`Self::execute`] runs
    /// the same checks again so validation can never be bypassed.
    pub fn validate(
        &self,
        action: &DesktopAction,
        cancel: &CancellationToken,
    ) -> Result<(), ExecutionError> {
        cancel.check().map_err(|_| ExecutionError::Cancelled)?;
        action.validate()?;
        self.permissions.check(action)?;
        self.geometry.validate_action(action)?;
        let capabilities = self.backend.capabilities();
        if !capabilities.supports(action) {
            return Err(ExecutionError::Backend(InputError::Unsupported {
                action: action.kind(),
                reason: capabilities.description,
            }));
        }
        Ok(())
    }

    /// Validate and execute one action. `Wait` is implemented here so every
    /// delay remains immediately cancellable; other actions are checked
    /// against permissions, screen geometry and backend capabilities before
    /// reaching the backend.
    pub fn execute(
        &mut self,
        action: &DesktopAction,
        cancel: &CancellationToken,
    ) -> Result<(), ExecutionError> {
        self.validate(action, cancel)?;
        if let DesktopAction::Wait { milliseconds } = action {
            return if cancel.wait_timeout(Duration::from_millis(*milliseconds)) {
                Ok(())
            } else {
                Err(ExecutionError::Cancelled)
            };
        }
        self.backend
            .perform(action, cancel)
            .map_err(ExecutionError::from)
    }

    /// Execute actions in order, stopping at the first error or cancellation.
    pub fn execute_all(
        &mut self,
        actions: &[DesktopAction],
        cancel: &CancellationToken,
    ) -> Result<(), ExecutionError> {
        for action in actions {
            self.execute(action, cancel)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::action::{ClickCount, Key, KeyChord, MouseButton};
    use crate::control::geometry::Rect;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    struct MockBackend {
        capabilities: InputCapabilities,
        performed: Arc<Mutex<Vec<String>>>,
        fail_on: Option<String>,
        block_until_cancelled: Option<CancellationToken>,
    }

    impl MockBackend {
        fn new(capabilities: InputCapabilities) -> (Self, Arc<Mutex<Vec<String>>>) {
            let performed = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    capabilities,
                    performed: Arc::clone(&performed),
                    fail_on: None,
                    block_until_cancelled: None,
                },
                performed,
            )
        }
    }

    impl InputBackend for MockBackend {
        fn capabilities(&self) -> InputCapabilities {
            self.capabilities.clone()
        }

        fn perform(
            &mut self,
            action: &DesktopAction,
            cancel: &CancellationToken,
        ) -> Result<(), InputError> {
            if let Some(block_token) = &self.block_until_cancelled {
                while !block_token.is_cancelled() {
                    cancel.check()?;
                    std::thread::sleep(Duration::from_millis(2));
                }
                return Err(InputError::Cancelled);
            }
            if self.fail_on.as_deref() == Some(action.kind()) {
                return Err(InputError::Failure("simulated backend failure".to_string()));
            }
            self.performed
                .lock()
                .unwrap()
                .push(action.kind().to_string());
            Ok(())
        }
    }

    fn full_capabilities() -> InputCapabilities {
        InputCapabilities {
            pointer: true,
            pointer_absolute: true,
            keyboard: true,
            text_entry: true,
            horizontal_scroll: true,
            description: "mock backend".to_string(),
        }
    }

    fn geometry() -> ScreenGeometry {
        ScreenGeometry::new(
            vec![Rect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            }],
            0,
        )
        .unwrap()
    }

    fn executor_with(backend: MockBackend, permissions: PermissionSet) -> ActionExecutor {
        ActionExecutor::new(Box::new(backend), geometry(), permissions)
    }

    #[test]
    fn executes_valid_actions_in_order_through_backend() {
        let (backend, performed) = MockBackend::new(full_capabilities());
        let mut executor = executor_with(backend, PermissionSet::all());
        let actions = [
            DesktopAction::PointerMove { x: 100, y: 200 },
            DesktopAction::PointerClick {
                x: 100,
                y: 200,
                button: MouseButton::Left,
                count: ClickCount::Single,
            },
            DesktopAction::TypeText {
                text: "hello".to_string(),
            },
            DesktopAction::KeyPress {
                chord: KeyChord::key(Key::Char('a')),
            },
        ];
        let cancel = CancellationToken::new();
        executor.execute_all(&actions, &cancel).unwrap();
        assert_eq!(
            *performed.lock().unwrap(),
            vec!["pointer_move", "pointer_click", "type_text", "key_press"]
        );
    }

    #[test]
    fn permission_denial_prevents_backend_call() {
        let (backend, performed) = MockBackend::new(full_capabilities());
        let mut executor = executor_with(backend, PermissionSet::none().pointer(true));
        let cancel = CancellationToken::new();
        assert_eq!(
            executor.execute(
                &DesktopAction::TypeText {
                    text: "secret".to_string()
                },
                &cancel
            ),
            Err(ExecutionError::Permission(PermissionDenied {
                permission: crate::control::permissions::Permission::TextEntry
            }))
        );
        assert!(performed.lock().unwrap().is_empty());
    }

    #[test]
    fn invalid_geometry_prevents_backend_call() {
        let (backend, performed) = MockBackend::new(full_capabilities());
        let mut executor = executor_with(backend, PermissionSet::all());
        let cancel = CancellationToken::new();
        let result = executor.execute(&DesktopAction::PointerMove { x: 5000, y: 10 }, &cancel);
        assert!(matches!(result, Err(ExecutionError::Geometry(_))));
        assert!(performed.lock().unwrap().is_empty());
    }

    #[test]
    fn intrinsic_validation_prevents_backend_call() {
        let (backend, performed) = MockBackend::new(full_capabilities());
        let mut executor = executor_with(backend, PermissionSet::all());
        let cancel = CancellationToken::new();
        let result = executor.execute(
            &DesktopAction::TypeText {
                text: String::new(),
            },
            &cancel,
        );
        assert_eq!(
            result,
            Err(ExecutionError::Validation(ActionError::EmptyText))
        );
        assert!(performed.lock().unwrap().is_empty());
    }

    #[test]
    fn missing_backend_capability_is_reported_without_call() {
        let mut capabilities = full_capabilities();
        capabilities.pointer = false;
        let (backend, performed) = MockBackend::new(capabilities);
        let mut executor = executor_with(backend, PermissionSet::all());
        let cancel = CancellationToken::new();
        let result = executor.execute(&DesktopAction::PointerMove { x: 10, y: 10 }, &cancel);
        assert!(matches!(
            result,
            Err(ExecutionError::Backend(InputError::Unsupported {
                action: "pointer_move",
                ..
            }))
        ));
        assert!(performed.lock().unwrap().is_empty());
    }

    #[test]
    fn backend_failure_stops_execution_all() {
        let (mut backend, performed) = MockBackend::new(full_capabilities());
        backend.fail_on = Some("pointer_click".to_string());
        let mut executor = executor_with(backend, PermissionSet::all());
        let cancel = CancellationToken::new();
        let actions = [
            DesktopAction::PointerMove { x: 10, y: 10 },
            DesktopAction::PointerClick {
                x: 10,
                y: 10,
                button: MouseButton::Left,
                count: ClickCount::Single,
            },
            DesktopAction::Scroll {
                delta_x: 0,
                delta_y: 1,
            },
        ];
        let result = executor.execute_all(&actions, &cancel);
        assert_eq!(
            result,
            Err(ExecutionError::Backend(InputError::Failure(
                "simulated backend failure".to_string()
            )))
        );
        assert_eq!(*performed.lock().unwrap(), vec!["pointer_move"]);
    }

    #[test]
    fn pre_cancelled_token_prevents_backend_call() {
        let (backend, performed) = MockBackend::new(full_capabilities());
        let mut executor = executor_with(backend, PermissionSet::all());
        let cancel = CancellationToken::new();
        cancel.cancel();
        assert_eq!(
            executor.execute(&DesktopAction::PointerMove { x: 10, y: 10 }, &cancel),
            Err(ExecutionError::Cancelled)
        );
        assert!(performed.lock().unwrap().is_empty());
    }

    #[test]
    fn wait_is_cancellable_without_reaching_backend() {
        let (backend, performed) = MockBackend::new(full_capabilities());
        let mut executor = executor_with(backend, PermissionSet::all());
        let cancel = CancellationToken::new();
        let waker = cancel.clone();
        let thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            waker.cancel();
        });
        let start = Instant::now();
        let result = executor.execute(&DesktopAction::Wait { milliseconds: 5000 }, &cancel);
        assert_eq!(result, Err(ExecutionError::Cancelled));
        assert!(start.elapsed() < Duration::from_secs(2));
        thread.join().unwrap();
        assert!(performed.lock().unwrap().is_empty());
    }

    #[test]
    fn zero_wait_completes_and_cancellation_between_actions_stops_next() {
        let (mut backend, performed) = MockBackend::new(full_capabilities());
        let cancel = CancellationToken::new();
        backend.block_until_cancelled = None;
        let mut executor = executor_with(backend, PermissionSet::all());
        executor
            .execute(&DesktopAction::Wait { milliseconds: 0 }, &cancel)
            .unwrap();

        // Simulate cancellation arriving from another thread while executing
        // a long list that begins with a wait.
        let waker = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            waker.cancel();
        });
        let actions = [
            DesktopAction::Wait { milliseconds: 40 },
            DesktopAction::PointerMove { x: 10, y: 10 },
        ];
        assert_eq!(
            executor.execute_all(&actions, &cancel),
            Err(ExecutionError::Cancelled)
        );
        assert!(performed.lock().unwrap().is_empty());
    }

    #[test]
    fn backend_observed_cancellation_maps_to_cancelled_error() {
        let (mut backend, _performed) = MockBackend::new(full_capabilities());
        let internal = CancellationToken::new();
        internal.cancel();
        backend.block_until_cancelled = Some(internal);
        let mut executor = executor_with(backend, PermissionSet::all());
        let cancel = CancellationToken::new();
        assert_eq!(
            executor.execute(&DesktopAction::PointerMove { x: 10, y: 10 }, &cancel),
            Err(ExecutionError::Cancelled)
        );
    }

    #[test]
    fn absolute_pointer_actions_require_absolute_capability() {
        let mut capabilities = full_capabilities();
        capabilities.pointer_absolute = false;
        let (backend, performed) = MockBackend::new(capabilities);
        let mut executor = executor_with(backend, PermissionSet::all());
        let cancel = CancellationToken::new();

        for action in [
            DesktopAction::PointerMove { x: 10, y: 10 },
            DesktopAction::PointerClick {
                x: 10,
                y: 10,
                button: MouseButton::Left,
                count: ClickCount::Single,
            },
        ] {
            assert!(matches!(
                executor.execute(&action, &cancel),
                Err(ExecutionError::Backend(InputError::Unsupported { .. }))
            ));
        }
        assert!(performed.lock().unwrap().is_empty());

        let relative_actions = [
            DesktopAction::PointerMoveRelative { dx: 5, dy: -5 },
            DesktopAction::PointerDown {
                button: MouseButton::Left,
            },
            DesktopAction::PointerUp {
                button: MouseButton::Left,
            },
            DesktopAction::Scroll {
                delta_x: 2,
                delta_y: -3,
            },
            DesktopAction::TypeText {
                text: "ok".to_string(),
            },
            DesktopAction::KeyPress {
                chord: KeyChord::key(Key::Char('a')),
            },
        ];
        for action in &relative_actions {
            executor.execute(action, &cancel).unwrap();
        }
        assert_eq!(performed.lock().unwrap().len(), relative_actions.len());
    }
}
