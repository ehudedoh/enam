//! Application engine running on a dedicated worker thread.
//!
//! The GTK interface never touches audio or engine state directly: it sends
//! typed [`UiCommand`] values and receives typed [`EngineUpdate`] values on
//! the GLib main loop. Audio levels are shared through a lock-free atomic so
//! the waveform can be refreshed without flooding the event channel.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, Result};

use crate::app::config::{AudioConfig, VisionConfig};
use crate::app::events::{ChatMessage, EngineUpdate, UiCommand};
use crate::app::state::{AgentState, StateMachine};
use crate::audio::{
    AudioCapture, AudioLevel, SpeechPlayer, SttError, WhisperRecognizer, SPEECH_SAMPLE_RATE,
};
use crate::brain::conversation::Conversation;
use crate::vision::runtime::{should_observe, VisionService, VisionStatus};

/// Bounded command queue between the UI and the engine.
const COMMAND_QUEUE_BOUND: usize = 64;
/// Bounded update queue between the engine and the GTK main loop.
const UPDATE_QUEUE_BOUND: usize = 128;
/// Engine wake-up period while listening (checks stream errors).
const TICK: Duration = Duration::from_millis(50);

/// Owns the engine worker thread and the channels connected to the UI.
pub struct EngineHandle {
    commands: SyncSender<UiCommand>,
    updates: Option<async_channel::Receiver<EngineUpdate>>,
    updates_live: async_channel::Receiver<EngineUpdate>,
    level: AudioLevel,
    thread: Option<JoinHandle<()>>,
}

impl EngineHandle {
    /// Spawn the engine thread with default audio settings. Must be called
    /// before taking `take_updates` and driving it from the GLib main loop.
    pub fn spawn(vision: VisionConfig) -> Result<Self> {
        Self::spawn_with_audio(vision, AudioConfig::default())
    }

    /// Spawn the engine thread with configured vision and audio settings.
    pub fn spawn_with_audio(vision: VisionConfig, audio: AudioConfig) -> Result<Self> {
        let (update_tx, update_rx) = async_channel::bounded::<EngineUpdate>(UPDATE_QUEUE_BOUND);
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<UiCommand>(COMMAND_QUEUE_BOUND);
        let level = AudioLevel::new();
        let engine_level = level.clone();

        let thread = thread::Builder::new()
            .name("enam-engine".to_string())
            .spawn(move || {
                let updates = move |update: EngineUpdate| {
                    // Bounded backpressure: waits for the UI to drain updates.
                    // The receiver is closed during shutdown to unblock this.
                    let _ = update_tx.send_blocking(update);
                };
                let mut engine = Engine::new_with_audio(updates, engine_level, vision, audio);
                engine.emit_initial();
                engine.run(cmd_rx);
            })
            .context("Cannot spawn ENAM engine thread")?;

        Ok(Self {
            commands: cmd_tx,
            updates: Some(update_rx.clone()),
            updates_live: update_rx,
            level,
            thread: Some(thread),
        })
    }

    /// Try to enqueue a UI command without blocking the GTK main thread.
    /// Returns false if the bounded queue is saturated or the engine stopped.
    pub fn send(&self, command: UiCommand) -> bool {
        self.commands.try_send(command).is_ok()
    }

    /// Take the update receiver once, for attaching to the GLib main loop.
    pub fn take_updates(&mut self) -> Option<async_channel::Receiver<EngineUpdate>> {
        self.updates.take()
    }

    pub fn level(&self) -> &AudioLevel {
        &self.level
    }

    /// Clone the bounded command sender so UI callbacks can enqueue commands
    /// without borrowing the engine handle.
    pub fn command_sender(&self) -> SyncSender<UiCommand> {
        self.commands.clone()
    }

    /// Request a clean shutdown and wait for the engine thread to finish.
    pub fn shutdown(&mut self) {
        if let Some(handle) = self.thread.take() {
            // Closing the update channel prevents a full queue from blocking
            // the engine thread while we wait for it to exit.
            self.updates_live.close();
            // The queue is bounded; shutdown must not block the UI if full.
            let mut pending = UiCommand::Shutdown;
            loop {
                match self.commands.try_send(pending) {
                    Ok(()) => break,
                    Err(mpsc::TrySendError::Full(returned)) => {
                        pending = returned;
                        thread::yield_now();
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => break,
                }
            }
            if handle.join().is_err() {
                eprintln!("ENAM engine thread panicked during shutdown");
            }
        }
        self.level.clear();
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

type UpdateSink = Box<dyn FnMut(EngineUpdate) + Send>;

/// Engine state machine and audio session. Kept independent from GTK so it
/// can be tested deterministically.
pub struct Engine {
    machine: StateMachine,
    conversation: Conversation,
    audio: Option<AudioCapture>,
    audio_config: AudioConfig,
    recognizer: WhisperRecognizer,
    speech: SpeechPlayer,
    level: AudioLevel,
    vision: VisionService,
    emit: UpdateSink,
}

struct CaptureResult {
    seconds: f64,
    samples: Vec<f32>,
    dropped: u64,
    speech_detected: bool,
}

impl Engine {
    pub fn new(
        emit: impl FnMut(EngineUpdate) + Send + 'static,
        level: AudioLevel,
        vision: VisionConfig,
    ) -> Self {
        Self::new_with_audio(emit, level, vision, AudioConfig::default())
    }

    pub fn new_with_audio(
        emit: impl FnMut(EngineUpdate) + Send + 'static,
        level: AudioLevel,
        vision: VisionConfig,
        audio_config: AudioConfig,
    ) -> Self {
        let service = VisionService::new(vision.observation_config());
        Self::with_audio(emit, level, service, audio_config)
    }

    #[cfg(test)]
    fn with_vision(
        emit: impl FnMut(EngineUpdate) + Send + 'static,
        level: AudioLevel,
        vision: VisionService,
    ) -> Self {
        Self::with_audio(emit, level, vision, AudioConfig::default())
    }

    fn with_audio(
        emit: impl FnMut(EngineUpdate) + Send + 'static,
        level: AudioLevel,
        vision: VisionService,
        audio_config: AudioConfig,
    ) -> Self {
        let recognizer = WhisperRecognizer::new(audio_config.stt_config());
        let speech = SpeechPlayer::new(audio_config.language, audio_config.tts_enabled);
        Self {
            machine: StateMachine::new(),
            conversation: Conversation::new(),
            audio: None,
            audio_config,
            recognizer,
            speech,
            level,
            vision,
            emit: Box::new(emit),
        }
    }

    fn send(&mut self, update: EngineUpdate) {
        (self.emit)(update);
    }

    fn publish_snapshot(&mut self) {
        let snapshot = self.machine.snapshot().clone();
        self.send(EngineUpdate::Snapshot(snapshot));
    }

    fn record_and_send(&mut self, message: ChatMessage) {
        self.conversation.record(message.clone());
        self.send(EngineUpdate::Message(message));
    }

    fn system_message(&mut self, text: impl Into<String>) {
        self.record_and_send(ChatMessage::system(text));
    }

    pub fn emit_initial(&mut self) {
        self.publish_snapshot();
        self.send(EngineUpdate::Provider(self.conversation.provider_status()));
        self.send(EngineUpdate::Vision(VisionStatus::idle(self.vision.mode())));
    }

    fn run(&mut self, rx: Receiver<UiCommand>) {
        loop {
            match rx.recv_timeout(TICK) {
                Ok(UiCommand::Shutdown) => break,
                Ok(command) => {
                    if !self.handle_command(command) {
                        break;
                    }
                }
                Err(RecvTimeoutError::Timeout) => self.tick(),
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        self.vision.shutdown();
        self.speech.stop();
        self.stop_audio();
    }

    /// Handle one command. Returns false when the engine should terminate.
    fn handle_command(&mut self, command: UiCommand) -> bool {
        match command {
            UiCommand::StartListening => self.start_listening(),
            UiCommand::StopListening => self.stop_listening(),
            UiCommand::SubmitText(text) => self.submit_text(&text),
            UiCommand::Stop => self.stop(),
            UiCommand::TakeOver => self.take_over(),
            UiCommand::Resume => self.resume(),
            UiCommand::Cancel => self.cancel(),
            UiCommand::Confirm => self.confirm(),
            UiCommand::Reject => self.reject(),
            UiCommand::Dismiss => self.dismiss(),
            UiCommand::Shutdown => return false,
        }
        // Never leave screen capture running after a command moved the
        // assistant out of an active working state. Starting capture is
        // deferred to the periodic tick so brief command-side states do not
        // open a backend needlessly.
        self.sync_vision(false);
        true
    }

    fn tick(&mut self) {
        self.sync_vision(true);
        if self.machine.state() != AgentState::Listening {
            return;
        }
        let error = self.audio.as_ref().and_then(AudioCapture::take_error);
        if let Some(message) = error {
            self.stop_audio();
            self.report_error(message);
            self.sync_vision(false);
            return;
        }
        if self
            .audio
            .as_ref()
            .is_some_and(AudioCapture::take_utterance_end)
        {
            self.stop_listening();
        }
    }

    /// Keep the observation service aligned with the assistant state. Screen
    /// capture is only allowed in active working states and is stopped
    /// immediately in Idle, Listening, Interrupted, Completed, and Error.
    fn sync_vision(&mut self, allow_start: bool) {
        let should_capture = should_observe(self.machine.state());
        if should_capture {
            if allow_start {
                self.vision.set_active(true);
            }
        } else {
            self.vision.set_active(false);
        }
        for status in self.vision.drain() {
            self.send(EngineUpdate::Vision(status));
        }
    }

    fn start_listening(&mut self) {
        if self.machine.state() == AgentState::Listening {
            return;
        }
        // Push-to-talk barges in: stop any response before opening the
        // microphone so speaker output cannot feed back into recognition.
        self.speech.stop();
        // Voice steering: speaking while a task is active interrupts that
        // task before capture begins. The resulting transcript enters the
        // same shared session through `submit_text`.
        if matches!(
            self.machine.state(),
            AgentState::Processing
                | AgentState::Observing
                | AgentState::Acting
                | AgentState::Waiting
        ) {
            self.stop_audio();
            if self.machine.stop().is_ok() {
                self.publish_snapshot();
            }
        }
        // Validate the transition first, then open the device for real.
        if self.machine.start_listening().is_err() {
            return;
        }
        let options = self.audio_config.capture_options();
        match AudioCapture::start_with_options(self.level.clone(), options) {
            Ok(capture) => {
                self.audio = Some(capture);
                self.publish_snapshot();
            }
            Err(err) => {
                self.report_error(format!("Microphone unavailable: {err:#}"));
            }
        }
    }

    fn stop_listening(&mut self) {
        if self.machine.state() != AgentState::Listening {
            return;
        }
        let Some(captured) = self.finish_capture() else {
            if let Err(err) = self.machine.finish_listening() {
                self.report_error(err.to_string());
            } else {
                self.publish_snapshot();
            }
            return;
        };
        if let Err(err) = self.machine.finish_listening() {
            self.report_error(err.to_string());
            return;
        }
        self.publish_snapshot();
        if !captured.speech_detected {
            self.system_message(format!(
                "No speech detected ({:.1} s captured).",
                captured.seconds
            ));
            return;
        }
        if captured.dropped > 0 {
            self.system_message(format!(
                "Audio buffer limit reached; {} sample(s) were discarded.",
                captured.dropped
            ));
        }
        match self
            .recognizer
            .transcribe(&captured.samples, SPEECH_SAMPLE_RATE)
        {
            Ok(transcript) => {
                self.submit_text(&transcript.text);
            }
            Err(SttError::EmptyTranscript) => {
                self.system_message("No speech was recognized.");
            }
            Err(err) => {
                self.report_error(format!("Speech recognition failed: {err}"));
            }
        }
    }

    fn finish_capture(&mut self) -> Option<CaptureResult> {
        let mut capture = self.audio.take()?;
        let seconds = capture.captured_seconds();
        let speech_detected = capture.speech_detected();
        capture.stop();
        let (samples, dropped) = capture.drain_samples();
        self.level.clear();
        Some(CaptureResult {
            seconds,
            samples,
            dropped,
            speech_detected,
        })
    }

    /// Stop and drop any active capture. Returns the captured duration in
    /// seconds when a capture session was active.
    fn stop_audio(&mut self) -> Option<f64> {
        self.finish_capture().map(|captured| captured.seconds)
    }

    fn submit_text(&mut self, text: &str) {
        let task = text.trim();
        if task.is_empty() {
            return;
        }

        if self.machine.state() == AgentState::Listening {
            self.stop_audio();
        }
        self.speech.stop();

        // Typing while a task is running is real steering: interrupt the
        // current plan and start a new request in the same session.
        let steering = matches!(
            self.machine.state(),
            AgentState::Processing
                | AgentState::Observing
                | AgentState::Acting
                | AgentState::Waiting
        );

        self.record_and_send(ChatMessage::user(task));
        if steering && self.machine.stop().is_ok() {
            self.system_message("Previous task interrupted by a new instruction.");
        }

        if let Err(err) = self.machine.begin_processing(task) {
            self.report_error(err.to_string());
            return;
        }
        self.publish_snapshot();
        self.dispatch_task(task);
    }

    /// Forward the current task to the conversation backend and apply its
    /// explicit result to the state machine.
    fn dispatch_task(&mut self, task: &str) {
        match self.conversation.submit(task) {
            Ok(reply) => {
                if self.machine.complete(true, reply.clone()).is_ok() {
                    self.publish_snapshot();
                }
                self.record_and_send(ChatMessage::assistant(reply.clone()));
                self.speak_reply(&reply);
            }
            Err(err) => {
                let message = err.to_string();
                if self.machine.fail(&message).is_ok() {
                    self.publish_snapshot();
                }
                self.system_message(format!("Error: {message}"));
            }
        }
    }

    fn speak_reply(&mut self, text: &str) {
        if !self.audio_config.tts_enabled {
            return;
        }
        if let Err(err) = self.speech.speak(text) {
            self.system_message(format!("Speech playback error: {err}"));
        }
    }

    fn stop(&mut self) {
        let was_speaking = self.speech.is_speaking();
        self.speech.stop();
        if !self.machine.snapshot().can_stop() {
            if was_speaking {
                self.system_message("Speech playback stopped.");
            }
            return;
        }
        self.stop_audio();
        if let Err(err) = self.machine.stop() {
            self.report_error(err.to_string());
            return;
        }
        self.publish_snapshot();
        self.system_message("Interrupted by user.");
    }

    fn take_over(&mut self) {
        self.speech.stop();
        match self.machine.take_over() {
            Ok(_) => {
                self.publish_snapshot();
                self.system_message("Paused for manual control.");
            }
            Err(err) => self.report_error(err.to_string()),
        }
    }

    fn resume(&mut self) {
        if self.machine.state() != AgentState::Interrupted {
            return;
        }
        let snapshot = match self.machine.resume() {
            Ok(snapshot) => snapshot,
            Err(err) => {
                self.system_message(format!("Cannot resume: {err}"));
                return;
            }
        };

        match snapshot.state {
            // Resuming a listening session opens the audio device again.
            AgentState::Listening => {
                self.speech.stop();
                let options = self.audio_config.capture_options();
                match AudioCapture::start_with_options(self.level.clone(), options) {
                    Ok(capture) => {
                        self.audio = Some(capture);
                        self.publish_snapshot();
                    }
                    Err(err) => {
                        self.report_error(format!("Microphone unavailable: {err:#}"));
                    }
                }
            }
            // Pending confirmations are shown again without replaying actions.
            AgentState::Waiting => {
                self.publish_snapshot();
            }
            // Working tasks resume from a fresh observation. The conversation
            // backend is asked to continue; no old action is replayed.
            AgentState::Processing => {
                self.publish_snapshot();
                if let Some(task) = snapshot.task {
                    self.dispatch_task(&task);
                } else {
                    self.report_error("No task is available to resume.");
                }
            }
            _ => self.publish_snapshot(),
        }
    }

    fn cancel(&mut self) {
        if self.machine.state() != AgentState::Interrupted {
            return;
        }
        self.speech.stop();
        self.stop_audio();
        if self.machine.cancel_interrupted().is_ok() {
            self.publish_snapshot();
            self.system_message("Task cancelled.");
        }
    }

    fn confirm(&mut self) {
        if self.machine.state() != AgentState::Waiting {
            return;
        }
        if self.machine.confirm().is_ok() {
            self.publish_snapshot();
            let task = self.machine.snapshot().task.clone().unwrap_or_default();
            self.dispatch_task(&task);
        }
    }

    fn reject(&mut self) {
        if self.machine.state() != AgentState::Waiting {
            return;
        }
        if self.machine.reject_confirmation().is_ok() {
            self.publish_snapshot();
            self.system_message("Operation declined by user.");
        }
    }

    fn dismiss(&mut self) {
        self.speech.stop();
        if matches!(
            self.machine.state(),
            AgentState::Error | AgentState::Completed
        ) && self.machine.dismiss().is_ok()
        {
            self.publish_snapshot();
        }
    }

    fn report_error(&mut self, message: impl Into<String>) {
        let message = message.into();
        eprintln!("ENAM error: {message}");
        if self.machine.fail(&message).is_ok() {
            self.publish_snapshot();
        }
        self.system_message(format!("Error: {message}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::state::AgentState;
    use crate::control::geometry::Rect;
    use crate::vision::capture::{CaptureError, FramePoll, FrameSource, MonitorInfo};
    use crate::vision::frame::CaptureBackendKind;
    use crate::vision::preprocess::PreprocessMode;
    use crate::vision::runtime::{Connector, VisionService};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Instant;

    fn test_engine() -> (Engine, Receiver<EngineUpdate>) {
        let (tx, rx) = mpsc::channel();
        let engine = Engine::new(
            move |update| {
                let _ = tx.send(update);
            },
            AudioLevel::new(),
            VisionConfig::default(),
        );
        (engine, rx)
    }

    fn drain(rx: &Receiver<EngineUpdate>) -> Vec<EngineUpdate> {
        rx.try_iter().collect()
    }

    #[test]
    fn initial_updates_report_idle_and_unconfigured_provider() {
        let (mut engine, rx) = test_engine();
        engine.emit_initial();
        let updates = drain(&rx);
        assert!(matches!(
            updates.first(),
            Some(EngineUpdate::Snapshot(snapshot)) if snapshot.state == AgentState::Idle
        ));
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Provider(status) if !status.available
        )));
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Vision(status) if !status.active
        )));
    }

    #[test]
    fn submit_text_records_user_message_and_reports_missing_provider() {
        let (mut engine, rx) = test_engine();
        engine.handle_command(UiCommand::SubmitText("Open Firefox".to_string()));
        let updates = drain(&rx);

        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Message(message)
                if message.role == crate::app::events::Role::User
                    && message.text == "Open Firefox"
        )));
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Snapshot(snapshot) if snapshot.state == AgentState::Processing
        )));
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Snapshot(snapshot)
                if snapshot.state == AgentState::Error
                    && snapshot.detail.as_deref().unwrap_or("").contains("No AI provider")
        )));
        assert_eq!(engine.machine.state(), AgentState::Error);
    }

    #[test]
    fn empty_text_is_ignored() {
        let (mut engine, rx) = test_engine();
        engine.handle_command(UiCommand::SubmitText("   ".to_string()));
        assert!(drain(&rx).is_empty());
        assert_eq!(engine.machine.state(), AgentState::Idle);
    }

    #[test]
    fn dismiss_returns_error_state_to_idle() {
        let (mut engine, rx) = test_engine();
        engine.handle_command(UiCommand::SubmitText("Hello".to_string()));
        let _ = drain(&rx);
        engine.handle_command(UiCommand::Dismiss);
        let updates = drain(&rx);
        assert!(matches!(
            updates.last(),
            Some(EngineUpdate::Snapshot(snapshot)) if snapshot.state == AgentState::Idle
        ));
        assert_eq!(engine.machine.state(), AgentState::Idle);
    }

    #[test]
    fn stop_in_idle_is_safe_noop() {
        let (mut engine, rx) = test_engine();
        engine.handle_command(UiCommand::Stop);
        assert!(drain(&rx).is_empty());
        assert_eq!(engine.machine.state(), AgentState::Idle);
    }

    #[test]
    fn history_stays_bounded_after_many_requests() {
        let (mut engine, _rx) = test_engine();
        for index in 0..(crate::brain::conversation::MAX_HISTORY + 25) {
            engine.handle_command(UiCommand::SubmitText(format!("Task {index}")));
            engine.handle_command(UiCommand::Dismiss);
        }
        assert_eq!(
            engine.conversation.history().len(),
            crate::brain::conversation::MAX_HISTORY
        );
    }

    struct IdleFakeSource {
        polls: Arc<AtomicUsize>,
        stopped: Arc<AtomicBool>,
    }

    impl FrameSource for IdleFakeSource {
        fn backend(&self) -> CaptureBackendKind {
            CaptureBackendKind::X11
        }

        fn monitors(&self) -> Vec<MonitorInfo> {
            vec![MonitorInfo::new(
                0,
                "primary",
                Rect {
                    x: 0,
                    y: 0,
                    width: 64,
                    height: 64,
                },
                true,
            )]
        }

        fn poll_frame(&mut self, _timeout: Duration) -> Result<FramePoll, CaptureError> {
            self.polls.fetch_add(1, Ordering::SeqCst);
            if self.stopped.load(Ordering::SeqCst) {
                Err(CaptureError::Stopped)
            } else {
                Ok(FramePoll::NoNewFrame)
            }
        }

        fn stop(&mut self) {
            self.stopped.store(true, Ordering::SeqCst);
        }
    }

    fn pump_engine(
        engine: &mut Engine,
        rx: &Receiver<EngineUpdate>,
        timeout: Duration,
        mut done: impl FnMut(&[EngineUpdate]) -> bool,
    ) -> Vec<EngineUpdate> {
        let deadline = Instant::now() + timeout;
        let mut seen = Vec::new();
        loop {
            engine.tick();
            seen.extend(drain(rx));
            if done(&seen) || Instant::now() >= deadline {
                return seen;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn observation_runs_only_in_active_states_and_stops_when_interrupted() {
        let starts = Arc::new(AtomicUsize::new(0));
        let polls = Arc::new(AtomicUsize::new(0));
        let stopped = Arc::new(AtomicBool::new(false));
        let connector: Connector = {
            let starts = Arc::clone(&starts);
            let polls = Arc::clone(&polls);
            let stopped = Arc::clone(&stopped);
            Arc::new(move |_| {
                starts.fetch_add(1, Ordering::SeqCst);
                stopped.store(false, Ordering::SeqCst);
                Ok(Box::new(IdleFakeSource {
                    polls: Arc::clone(&polls),
                    stopped: Arc::clone(&stopped),
                }))
            })
        };
        let vision =
            VisionService::with_connector(VisionConfig::default().observation_config(), connector);
        let (tx, rx) = mpsc::channel();
        let mut engine = Engine::with_vision(
            move |update| {
                let _ = tx.send(update);
            },
            AudioLevel::new(),
            vision,
        );

        thread::sleep(Duration::from_millis(60));
        engine.tick();
        let updates = drain(&rx);
        assert_eq!(starts.load(Ordering::SeqCst), 0);
        assert_eq!(polls.load(Ordering::SeqCst), 0);
        assert!(!updates
            .iter()
            .any(|update| matches!(update, EngineUpdate::Vision(status) if status.active)));

        engine
            .machine
            .begin_processing("Observe the active desktop")
            .unwrap();
        let active_updates = pump_engine(&mut engine, &rx, Duration::from_secs(2), |updates| {
            updates
                .iter()
                .any(|update| matches!(update, EngineUpdate::Vision(status) if status.active))
                && polls.load(Ordering::SeqCst) >= 1
        });
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        assert!(active_updates
            .iter()
            .any(|update| matches!(update, EngineUpdate::Vision(status) if status.active)));

        engine.machine.stop().unwrap();
        let stopped_updates = pump_engine(&mut engine, &rx, Duration::from_secs(2), |updates| {
            updates
                .iter()
                .any(|update| matches!(update, EngineUpdate::Vision(status) if !status.active))
        });
        assert!(stopped_updates
            .iter()
            .any(|update| matches!(update, EngineUpdate::Vision(status) if !status.active)));
        let polls_after_stop = polls.load(Ordering::SeqCst);
        thread::sleep(Duration::from_millis(100));
        engine.tick();
        let _ = drain(&rx);
        assert_eq!(polls.load(Ordering::SeqCst), polls_after_stop);
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        engine.vision.shutdown();
    }

    #[test]
    fn vision_service_mode_matches_configuration() {
        let config = VisionConfig {
            mode: PreprocessMode::LowResource,
            ..VisionConfig::default()
        };
        let (tx, _rx) = mpsc::channel();
        let engine = Engine::new(
            move |update| {
                let _ = tx.send(update);
            },
            AudioLevel::new(),
            config,
        );
        assert_eq!(engine.vision.mode(), PreprocessMode::LowResource);
    }
}
