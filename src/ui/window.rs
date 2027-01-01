//! GTK4 application shell hosting the Floating Pill and expanded panel.
//!
//! The UI owns no assistant state: it renders snapshots received from the
//! engine thread and forwards user intents through a bounded command channel.
//! On X11 it restores, clamps, applies window hints, and persists the pill
//! position. On Wayland the compositor owns window placement, so only
//! compositor-managed dragging is offered and no position is persisted.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use gtk4 as gtk;
use gtk4::prelude::*;
use gtk4::{gdk, glib};

use crate::app::config::ConfigStore;
use crate::app::engine::EngineHandle;
use crate::app::events::{ChatMessage, EngineUpdate, UiCommand};
use crate::app::state::{AgentState, Snapshot, StateMachine};
use crate::platform::{self, x11, PlatformCapabilities, WindowBackend};
use crate::safety::emergency_stop::DoubleEscape;
use crate::ui::annotation::AnnotationOverlay;
use crate::ui::panel::{ExpandedPanel, PANEL_HEIGHT, PANEL_WIDTH};
use crate::ui::pill::{PillView, PILL_HEIGHT, PILL_WIDTH};
use crate::ui::{theme, CommandSink, PushToTalk, QuitApp, ToggleExpand};

const APPLICATION_ID: &str = "io.github.ehudedoh.enam";
const LEVEL_POLL_INTERVAL: Duration = Duration::from_millis(50);

struct AppUi {
    window: gtk::ApplicationWindow,
    pill: PillView,
    panel: ExpandedPanel,
    expanded: Cell<bool>,
    snapshot: RefCell<Snapshot>,
    store: Rc<RefCell<ConfigStore>>,
    capabilities: PlatformCapabilities,
    /// Saved (or last known) top-left position of the Floating Pill.
    pill_position: Rc<RefCell<Option<(i32, i32)>>>,
    engine: RefCell<Option<EngineHandle>>,
    /// Double-Escape emergency stop gesture detector.
    escape_detector: RefCell<DoubleEscape>,
    /// Whether the physical Escape key is currently held (suppresses repeat).
    escape_held: Cell<bool>,
    /// Temporary click-through screen annotations owned by the UI.
    annotations: RefCell<AnnotationOverlay>,
}

impl AppUi {
    /// Handle an Escape key press. The first press collapses an expanded
    /// panel; two presses within the configured interval trigger an emergency
    /// stop directly in the engine, independent of any AI provider.
    fn handle_escape_press(&self) {
        if self.escape_held.replace(true) {
            return;
        }
        if self.expanded.get() {
            self.collapse();
        }
        if self.escape_detector.borrow_mut().press(Instant::now()) {
            self.trigger_emergency_stop();
        }
    }

    fn handle_escape_release(&self) {
        self.escape_held.set(false);
    }

    fn trigger_emergency_stop(&self) {
        sent_emergency_stop(self.engine.borrow().as_ref());
    }
    fn handle_update(&self, update: EngineUpdate) {
        match update {
            EngineUpdate::Snapshot(snapshot) => {
                let was_listening = self.snapshot.borrow().state == AgentState::Listening;
                let is_listening = snapshot.state == AgentState::Listening;
                if was_listening != is_listening {
                    self.pill.reset_level();
                }
                self.pill.render(&snapshot);
                self.panel.render(&snapshot);
                *self.snapshot.borrow_mut() = snapshot;
            }
            EngineUpdate::Message(message) => self.panel.append_message(&message),
            EngineUpdate::Provider(status) => self.panel.update_provider(&status),
            EngineUpdate::Vision(status) => self.panel.update_vision(&status),
            EngineUpdate::Annotations {
                annotations,
                duration_ms,
            } => {
                self.annotations
                    .borrow()
                    .show(&self.window, &annotations, duration_ms);
            }
        }
    }

    fn report_system(&self, text: impl Into<String>) {
        let text = text.into();
        eprintln!("ENAM: {text}");
        self.panel.append_message(&ChatMessage::system(text));
    }

    fn toggle_expanded(&self) {
        if self.expanded.get() {
            self.collapse();
        } else {
            self.expand();
        }
    }

    fn expand(&self) {
        if self.expanded.get() {
            return;
        }
        if self.capabilities.can_position {
            if let Some(position) = x11::window_position(&self.window) {
                *self.pill_position.borrow_mut() = Some(position);
            }
        }
        self.expanded.set(true);
        self.window.set_child(Some(&self.panel.root));
        self.window.set_default_size(PANEL_WIDTH, PANEL_HEIGHT);
        self.resize_surface_for_panel();
        self.panel.focus_entry();
    }

    fn collapse(&self) {
        if !self.expanded.get() {
            return;
        }
        self.expanded.set(false);
        self.window.set_child(Some(&self.pill.root));
        self.window.set_default_size(PILL_WIDTH, PILL_HEIGHT);
        if self.capabilities.can_position {
            if let Some((x, y)) = *self.pill_position.borrow() {
                x11::move_window(&self.window, x, y);
            }
        }
    }

    /// Keep the larger expanded panel fully inside the monitor that contained
    /// the Floating Pill, then return the pill to its remembered spot on
    /// collapse.
    fn resize_surface_for_panel(&self) {
        if !self.capabilities.can_position {
            return;
        }
        let Some((x, y)) = *self.pill_position.borrow() else {
            return;
        };
        let Some(display) = gdk::Display::default() else {
            return;
        };
        let (clamped_x, clamped_y) =
            platform::clamp_fully_to_monitors(&display, x, y, PANEL_WIDTH, PANEL_HEIGHT);
        x11::move_window(&self.window, clamped_x, clamped_y);
    }

    fn save_pill_position(&self, x: i32, y: i32) {
        if !self.capabilities.can_persist_position {
            return;
        }
        *self.pill_position.borrow_mut() = Some((x, y));
        let mut store = self.store.borrow_mut();
        let unchanged = store.config().window.x == Some(x) && store.config().window.y == Some(y);
        if unchanged {
            return;
        }
        store.set_window_position(x, y);
        if let Err(err) = store.save() {
            drop(store);
            self.report_system(format!("Could not save window position: {err}"));
        }
    }

    fn persist_position(&self) {
        if !self.capabilities.can_persist_position {
            return;
        }
        let position = if self.expanded.get() {
            *self.pill_position.borrow()
        } else {
            x11::window_position(&self.window).or_else(|| *self.pill_position.borrow())
        };
        if let Some((x, y)) = position {
            self.save_pill_position(x, y);
        }
    }

    fn on_realize(&self, window: &gtk::ApplicationWindow) {
        if self.capabilities.backend != WindowBackend::X11 {
            return;
        }
        let always_on_top = self.store.borrow().config().window.always_on_top;
        x11::apply_window_hints(window, always_on_top);

        let Some(display) = gdk::Display::default() else {
            return;
        };
        let (x, y) = match *self.pill_position.borrow() {
            Some((saved_x, saved_y)) => {
                platform::clamp_to_monitors(&display, saved_x, saved_y, PILL_WIDTH, PILL_HEIGHT)
            }
            None => platform::default_pill_position(&display, PILL_WIDTH, PILL_HEIGHT),
        };
        if x11::move_window(window, x, y) {
            *self.pill_position.borrow_mut() = Some((x, y));
        }
    }

    fn on_map(&self, window: &gtk::ApplicationWindow) {
        if self.capabilities.backend != WindowBackend::X11 {
            return;
        }
        let always_on_top = self.store.borrow().config().window.always_on_top;
        if always_on_top && !x11::set_always_on_top(window, true) {
            eprintln!("ENAM: window manager did not accept the always-on-top request");
        }
    }

    fn shutdown_engine(&self) {
        if let Some(mut engine) = self.engine.borrow_mut().take() {
            engine.shutdown();
        }
    }

    fn handle_close(&self) {
        self.annotations.borrow().clear();
        self.persist_position();
        self.shutdown_engine();
    }
}

impl Drop for AppUi {
    fn drop(&mut self) {
        self.shutdown_engine();
    }
}

fn build_window(
    app: &gtk::Application,
    store: Rc<RefCell<ConfigStore>>,
    config_warning: Option<String>,
) -> Result<Rc<AppUi>> {
    let display = gdk::Display::default().context("no graphical display is available")?;
    let capabilities = PlatformCapabilities::detect(&display);

    let vision_config = store.borrow().config().vision.clone();
    let audio_config = store.borrow().config().audio.clone();
    let provider_config = store.borrow().config().provider.clone();
    let permission_config = store.borrow().config().permissions.clone();
    let privacy_config = store.borrow().config().privacy.clone();
    let mut engine = EngineHandle::spawn_with_settings(
        vision_config,
        audio_config,
        provider_config,
        permission_config.clone(),
        privacy_config.clone(),
    )
    .context("cannot start the ENAM engine")?;
    let updates = engine
        .take_updates()
        .context("engine update channel is unavailable")?;
    let level = engine.level().clone();
    let sender = engine.command_sender();
    let send: CommandSink = Rc::new(move |command| {
        if let Err(err) = sender.try_send(command) {
            eprintln!("ENAM: command could not be sent to the engine: {err}");
        }
    });

    let saved_position = {
        let store = store.borrow();
        let window = &store.config().window;
        if capabilities.can_persist_position {
            window.x.zip(window.y)
        } else {
            None
        }
    };
    let pill_position = Rc::new(RefCell::new(saved_position));

    let window = gtk::ApplicationWindow::builder()
        .application(app)
        .title("ENAM")
        .decorated(false)
        .resizable(false)
        .default_width(PILL_WIDTH)
        .default_height(PILL_HEIGHT)
        .build();
    window.add_css_class("enam-window");

    // Deferred toggle callback: widgets are constructed before the fully
    // assembled AppUi, so callbacks upgrade a weak reference at click time.
    let toggle_slot: Rc<RefCell<Option<ToggleExpand>>> = Rc::new(RefCell::new(None));
    let toggle_click: ToggleExpand = {
        let slot = Rc::clone(&toggle_slot);
        Rc::new(move || {
            if let Some(toggle) = slot.borrow().as_ref() {
                toggle();
            }
        })
    };
    let quit: QuitApp = {
        let window = window.clone();
        Rc::new(move || {
            window.close();
        })
    };

    let ptt = PushToTalk::new();
    let pill = PillView::new(Rc::clone(&send), Rc::clone(&toggle_click), ptt.clone());
    let settings_store = Rc::clone(&store);
    let on_settings: crate::ui::SettingsChanged = Rc::new(move |permissions, privacy| {
        let mut store = settings_store.borrow_mut();
        store.set_permissions(permissions);
        store.set_privacy(privacy);
        if let Err(err) = store.save() {
            eprintln!("ENAM: could not save permission/privacy settings: {err}");
        }
    });
    let panel = ExpandedPanel::new(
        Rc::clone(&send),
        Rc::clone(&toggle_click),
        quit,
        ptt.clone(),
        permission_config,
        privacy_config,
        on_settings,
    );
    window.set_child(Some(&pill.root));
    window.set_default_size(PILL_WIDTH, PILL_HEIGHT);

    let escape_interval = store
        .borrow()
        .config()
        .emergency_stop
        .double_escape_interval();
    let ui = Rc::new(AppUi {
        window: window.clone(),
        pill,
        panel,
        expanded: Cell::new(false),
        snapshot: RefCell::new(StateMachine::new().snapshot().clone()),
        store,
        capabilities,
        pill_position: Rc::clone(&pill_position),
        engine: RefCell::new(Some(engine)),
        escape_detector: RefCell::new(DoubleEscape::new(escape_interval)),
        escape_held: Cell::new(false),
        annotations: RefCell::new(AnnotationOverlay::new()),
    });

    {
        let weak = Rc::downgrade(&ui);
        *toggle_slot.borrow_mut() = Some(Rc::new(move || {
            if let Some(ui) = weak.upgrade() {
                ui.toggle_expanded();
            }
        }));
    }

    {
        let weak = Rc::downgrade(&ui);
        let on_moved = Rc::new(move |x: i32, y: i32| {
            if let Some(ui) = weak.upgrade() {
                ui.save_pill_position(x, y);
            }
        });
        ui.pill.attach_drag(
            &ui.window,
            capabilities,
            Rc::clone(&pill_position),
            on_moved,
        );
    }

    {
        let weak = Rc::downgrade(&ui);
        window.connect_realize(move |window| {
            if let Some(ui) = weak.upgrade() {
                ui.on_realize(window);
            }
        });
    }

    {
        let weak = Rc::downgrade(&ui);
        window.connect_map(move |window| {
            if let Some(ui) = weak.upgrade() {
                ui.on_map(window);
            }
        });
    }

    {
        let weak = Rc::downgrade(&ui);
        window.connect_close_request(move |_| {
            if let Some(ui) = weak.upgrade() {
                ui.handle_close();
            }
            glib::Propagation::Proceed
        });
    }

    {
        let weak = Rc::downgrade(&ui);
        window.connect_destroy(move |_| {
            if let Some(ui) = weak.upgrade() {
                ui.shutdown_engine();
            }
        });
    }

    {
        let controller = gtk::EventControllerKey::new();
        controller.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(&ui);
        controller.connect_key_pressed(move |_, key, _, _| {
            if key == gdk::Key::Escape {
                if let Some(ui) = weak.upgrade() {
                    ui.handle_escape_press();
                    return glib::Propagation::Stop;
                }
            }
            glib::Propagation::Proceed
        });
        let weak = Rc::downgrade(&ui);
        controller.connect_key_released(move |_, key, _, _| {
            if key == gdk::Key::Escape {
                if let Some(ui) = weak.upgrade() {
                    ui.handle_escape_release();
                }
            }
        });
        window.add_controller(controller);
    }

    // Release a held push-to-talk gesture even if the Floating Pill rebuilt
    // its microphone button while the pointer or finger was still down.
    {
        let release_ptt = ptt;
        let release_send = Rc::clone(&send);
        let controller = gtk::EventControllerLegacy::new();
        controller.set_propagation_phase(gtk::PropagationPhase::Capture);
        controller.connect_event(move |_, event| {
            if matches!(
                event.event_type(),
                gdk::EventType::ButtonRelease | gdk::EventType::TouchEnd
            ) {
                release_ptt.release(&release_send);
            }
            glib::Propagation::Proceed
        });
        window.add_controller(controller);
    }

    // Pump engine updates onto the GTK main loop. Holding only a weak
    // reference across awaits lets the UI be released once the engine closes
    // its update channel during shutdown.
    {
        let weak = Rc::downgrade(&ui);
        glib::spawn_future_local(async move {
            while let Ok(update) = updates.recv().await {
                let Some(ui) = weak.upgrade() else {
                    break;
                };
                ui.handle_update(update);
            }
        });
    }

    // Poll the lock-free audio level shared with the capture callback.
    {
        let weak = Rc::downgrade(&ui);
        glib::timeout_add_local(LEVEL_POLL_INTERVAL, move || {
            let Some(ui) = weak.upgrade() else {
                return glib::ControlFlow::Break;
            };
            ui.pill.update_level(level.get());
            glib::ControlFlow::Continue
        });
    }

    if let Some(warning) = config_warning {
        ui.report_system(format!("Configuration warning: {warning}"));
    }

    Ok(ui)
}

/// Send an emergency Stop to the engine, independent of the AI model.
/// Returns false only if the engine is gone or its queue is saturated.
fn sent_emergency_stop(engine: Option<&EngineHandle>) -> bool {
    let sent = engine.is_some_and(|engine| engine.send(UiCommand::Stop));
    if !sent {
        eprintln!("ENAM: emergency stop could not be sent to the engine");
    }
    sent
}

/// Launch the native GTK4 application and block until the window closes.
pub fn run_application(store: ConfigStore, config_warning: Option<String>) -> Result<()> {
    let store = Rc::new(RefCell::new(store));
    let app = gtk::Application::builder()
        .application_id(APPLICATION_ID)
        .build();

    let active_ui: Rc<RefCell<Option<Rc<AppUi>>>> = Rc::new(RefCell::new(None));
    let startup_error: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));

    {
        let store = Rc::clone(&store);
        let active_ui = Rc::clone(&active_ui);
        let startup_error = Rc::clone(&startup_error);
        app.connect_activate(move |app| {
            if let Some(ui) = active_ui.borrow().as_ref() {
                ui.window.present();
                return;
            }
            theme::install_theme();
            match build_window(app, Rc::clone(&store), config_warning.clone()) {
                Ok(ui) => {
                    ui.window.present();
                    *active_ui.borrow_mut() = Some(ui);
                }
                Err(err) => {
                    *startup_error.borrow_mut() = Some(format!("{err:#}"));
                    app.quit();
                }
            }
        });
    }

    let exit = app.run();
    let startup_error = startup_error.borrow_mut().take();
    if let Some(message) = startup_error {
        anyhow::bail!("{message}");
    }
    if exit != glib::ExitCode::SUCCESS {
        anyhow::bail!("GTK application exited with status {}", exit.value());
    }
    // Tear down the engine before the GTK runtime goes away.
    if let Some(ui) = active_ui.borrow_mut().take() {
        ui.shutdown_engine();
    }
    Ok(())
}
