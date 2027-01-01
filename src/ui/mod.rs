//! Native GTK4 interface for ENAM.

use std::cell::Cell;
use std::rc::Rc;

use gtk4 as gtk;
use gtk4::gdk;
use gtk4::prelude::*;

pub mod annotation;
pub mod panel;
pub mod pill;
pub mod theme;
pub mod waveform;
pub mod window;

pub use window::run_application;

use crate::app::config::{PermissionConfig, PrivacyConfig};
use crate::app::events::UiCommand;

/// Callback used by widgets to send typed commands to the application engine.
pub type CommandSink = Rc<dyn Fn(UiCommand)>;
/// Callback used to switch between the Floating Pill and expanded panel.
pub type ToggleExpand = Rc<dyn Fn()>;
/// Callback used to close the main window and shut the application down cleanly.
pub type QuitApp = Rc<dyn Fn()>;
/// Callback persisting updated permission and privacy controls.
pub type SettingsChanged = Rc<dyn Fn(PermissionConfig, PrivacyConfig)>;

/// Shared push-to-talk state used by microphone buttons and the window-wide
/// release observer. A press starts capture and release ends it, even if the
/// Floating Pill rebuilt its controls while the pointer was held.
#[derive(Clone, Default)]
pub struct PushToTalk {
    active: Rc<Cell<bool>>,
}

impl PushToTalk {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_active(&self) -> bool {
        self.active.get()
    }

    fn begin(&self, send: &CommandSink) {
        if !self.active.replace(true) {
            send(UiCommand::StartListening);
        }
    }

    /// End a held push-to-talk session. Repeated releases are harmless.
    pub fn release(&self, send: &CommandSink) {
        if self.active.replace(false) {
            send(UiCommand::StopListening);
        }
    }

    /// Make a GTK button behave as a push-to-talk control.
    pub fn attach(&self, button: &gtk::Button, send: &CommandSink) {
        let gesture = gtk::GestureClick::new();
        gesture.set_button(gdk::BUTTON_PRIMARY);
        gesture.set_propagation_phase(gtk::PropagationPhase::Capture);
        let press_ptt = self.clone();
        let press_send = Rc::clone(send);
        gesture.connect_pressed(move |_, _, _, _| {
            press_ptt.begin(&press_send);
        });
        let release_ptt = self.clone();
        let release_send = Rc::clone(send);
        gesture.connect_released(move |_, _, _, _| {
            release_ptt.release(&release_send);
        });
        button.add_controller(gesture);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn push_to_talk_emits_start_once_and_stop_on_release() {
        let commands = Rc::new(RefCell::new(Vec::new()));
        let sink_commands = Rc::clone(&commands);
        let send: CommandSink = Rc::new(move |command| {
            sink_commands.borrow_mut().push(command);
        });
        let ptt = PushToTalk::new();

        ptt.begin(&send);
        assert!(ptt.is_active());
        ptt.begin(&send);
        assert_eq!(commands.borrow().len(), 1);
        assert!(matches!(&commands.borrow()[0], UiCommand::StartListening));

        ptt.release(&send);
        assert!(!ptt.is_active());
        ptt.release(&send);
        let commands = commands.borrow();
        assert_eq!(commands.len(), 2);
        assert!(matches!(&commands[1], UiCommand::StopListening));
    }
}
