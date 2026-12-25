//! Desktop control primitives: validated actions, coordinate mapping,
//! cancellation, permissions and the central action executor.

pub mod action;
pub mod backend;
pub mod cancellation;
pub mod executor;
pub mod geometry;
pub mod permissions;

pub use action::{ClickCount, DesktopAction, Key, KeyChord, Modifiers, MouseButton, NamedKey};
pub use backend::{InputBackend, InputCapabilities, InputError};
pub use cancellation::{CancellationToken, Cancelled};
pub use executor::{ActionExecutor, ExecutionError};
pub use geometry::{GeometryError, Point, Rect, ScreenGeometry};
pub use permissions::{PermissionDenied, PermissionSet};
