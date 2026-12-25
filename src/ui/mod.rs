//! Native GTK4 interface for ENAM.

use std::rc::Rc;

pub mod panel;
pub mod pill;
pub mod theme;
pub mod waveform;
pub mod window;

pub use window::run_application;

use crate::app::events::UiCommand;

/// Callback used by widgets to send typed commands to the application engine.
pub type CommandSink = Rc<dyn Fn(UiCommand)>;
/// Callback used to switch between the Floating Pill and expanded panel.
pub type ToggleExpand = Rc<dyn Fn()>;
/// Callback used to close the main window and shut the application down cleanly.
pub type QuitApp = Rc<dyn Fn()>;
