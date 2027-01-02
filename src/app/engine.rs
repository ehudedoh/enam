//! Application engine running on a dedicated worker thread.
//!
//! The GTK interface never touches audio or engine state directly: it sends
//! typed [`UiCommand`] values and receives typed [`EngineUpdate`] values on
//! the GLib main loop. Audio levels are shared through a lock-free atomic so
//! the waveform can be refreshed without flooding the event channel.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, Result};

use crate::app::config::{AudioConfig, PermissionConfig, PrivacyConfig, VisionConfig};
use crate::app::events::{ChatMessage, EngineUpdate, ProviderStatus, UiCommand};
use crate::app::state::{AgentState, ConfirmationKind, StateMachine};
use crate::audio::{
    AudioCapture, AudioLevel, SpeechPlayer, SttError, WhisperRecognizer, SPEECH_SAMPLE_RATE,
};
use crate::brain::agent::{
    run_agent, AgentControl, AgentEvent, AgentEventKind, AgentOutcome, AgentRequest,
    ExecutorFactory,
};
use crate::brain::conversation::Conversation;
use crate::brain::provider::{provider_status, resolve_provider, AiProvider, ProviderConfig};
use crate::control::cancellation::CancellationToken;
use crate::control::permissions::PermissionSet;
use crate::platform::portal_permissions::default_store;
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
        Self::spawn_configured(vision, audio, ProviderConfig::default())
    }

    /// Spawn the engine thread with configured vision, audio, and AI provider
    /// settings. Provider resolution runs on the engine thread, never on GTK.
    pub fn spawn_configured(
        vision: VisionConfig,
        audio: AudioConfig,
        provider: ProviderConfig,
    ) -> Result<Self> {
        Self::spawn_with_settings(
            vision,
            audio,
            provider,
            PermissionConfig::default(),
            PrivacyConfig::default(),
        )
    }

    /// Spawn the engine with configured permissions and privacy controls in
    /// addition to audio, vision and provider settings.
    pub fn spawn_with_settings(
        vision: VisionConfig,
        audio: AudioConfig,
        provider: ProviderConfig,
        permissions: PermissionConfig,
        privacy: PrivacyConfig,
    ) -> Result<Self> {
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
                let mut engine =
                    Engine::new_with_provider(updates, engine_level, vision, audio, provider);
                engine.permissions = permissions.to_set();
                engine.cloud_vision_allowed = privacy.allow_cloud_vision;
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
    provider_config: ProviderConfig,
    provider: Option<Arc<dyn AiProvider>>,
    permissions: PermissionSet,
    cloud_vision_allowed: bool,
    annotations_visible: bool,
    executor_factory: ExecutorFactory,
    active_run: Option<ActiveRun>,
    stale_workers: Vec<JoinHandle<()>>,
    next_run_id: u64,
    next_session_id: u64,
    emit: UpdateSink,
}

struct ActiveRun {
    run_id: u64,
    cancel: CancellationToken,
    control: Sender<AgentControl>,
    events: Receiver<AgentEvent>,
    worker: Option<JoinHandle<()>>,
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
        Self::new_with_provider(emit, level, vision, audio_config, ProviderConfig::default())
    }

    pub fn new_with_provider(
        emit: impl FnMut(EngineUpdate) + Send + 'static,
        level: AudioLevel,
        vision: VisionConfig,
        audio_config: AudioConfig,
        provider_config: ProviderConfig,
    ) -> Self {
        let service = VisionService::new(vision.observation_config());
        Self::with_audio_and_provider(emit, level, service, audio_config, provider_config)
    }

    #[cfg(test)]
    fn with_vision(
        emit: impl FnMut(EngineUpdate) + Send + 'static,
        level: AudioLevel,
        vision: VisionService,
    ) -> Self {
        Self::with_audio_and_provider(
            emit,
            level,
            vision,
            AudioConfig::default(),
            ProviderConfig::disabled(),
        )
    }

    #[cfg(test)]
    fn with_test_parts(
        emit: impl FnMut(EngineUpdate) + Send + 'static,
        level: AudioLevel,
        vision: VisionService,
        provider: Option<Arc<dyn AiProvider>>,
        executor_factory: ExecutorFactory,
    ) -> Self {
        let mut engine = Self::with_audio_and_provider(
            emit,
            level,
            vision,
            AudioConfig::default(),
            ProviderConfig::disabled(),
        );
        if let Some(provider) = provider {
            engine.conversation.set_provider_status(provider.status());
            engine.provider = Some(provider);
        }
        engine.executor_factory = executor_factory;
        engine
    }

    fn with_audio_and_provider(
        emit: impl FnMut(EngineUpdate) + Send + 'static,
        level: AudioLevel,
        vision: VisionService,
        audio_config: AudioConfig,
        provider_config: ProviderConfig,
    ) -> Self {
        let recognizer = WhisperRecognizer::new(audio_config.stt_config());
        let speech = SpeechPlayer::new(audio_config.language, audio_config.tts_enabled);
        let (provider, status) = provider_status(&provider_config);
        let mut conversation = Conversation::new();
        conversation.set_provider_status(status);
        Self {
            machine: StateMachine::new(),
            conversation,
            audio: None,
            audio_config,
            recognizer,
            speech,
            level,
            vision,
            provider_config,
            provider,
            permissions: PermissionSet::all(),
            cloud_vision_allowed: true,
            annotations_visible: false,
            executor_factory: crate::brain::agent::system_executor_factory_with_store(
                default_store(),
            ),
            active_run: None,
            stale_workers: Vec::new(),
            next_run_id: 1,
            next_session_id: 1,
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
        self.cancel_active_run();
        self.join_workers();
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
            UiCommand::SetPermissions {
                pointer,
                keyboard,
                text_entry,
            } => self.set_permissions(pointer, keyboard, text_entry),
            UiCommand::SetCloudVision(allowed) => self.set_cloud_vision(allowed),
            UiCommand::Shutdown => return false,
        }
        // Never leave screen capture running after a command moved the
        // assistant out of an active working state. Starting capture is
        // deferred to the periodic tick so brief command-side states do not
        // open a backend needlessly.
        self.sync_vision(false);
        self.reap_workers();
        true
    }

    fn tick(&mut self) {
        self.process_agent_events();
        self.reap_workers();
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

    fn cancel_active_run(&mut self) {
        if let Some(run) = self.active_run.take() {
            run.cancel.cancel();
            if let Some(worker) = run.worker {
                self.stale_workers.push(worker);
            }
        }
    }

    fn reap_workers(&mut self) {
        let mut remaining = Vec::new();
        for worker in self.stale_workers.drain(..) {
            if worker.is_finished() {
                if worker.join().is_err() {
                    eprintln!("ENAM agent worker panicked");
                }
            } else {
                remaining.push(worker);
            }
        }
        self.stale_workers = remaining;
    }

    fn join_workers(&mut self) {
        self.cancel_active_run();
        for worker in self.stale_workers.drain(..) {
            if worker.join().is_err() {
                eprintln!("ENAM agent worker panicked during shutdown");
            }
        }
    }

    fn update_provider_status(&mut self, status: ProviderStatus) {
        if self.conversation.provider_status() != status {
            self.conversation.set_provider_status(status.clone());
            self.send(EngineUpdate::Provider(status));
        }
    }

    fn ensure_provider(&mut self) -> Result<Arc<dyn AiProvider>, String> {
        if let Some(provider) = &self.provider {
            return Ok(Arc::clone(provider));
        }
        match resolve_provider(&self.provider_config) {
            Ok(provider) => {
                self.update_provider_status(provider.status());
                self.provider = Some(Arc::clone(&provider));
                Ok(provider)
            }
            Err(err) => {
                let message = err.to_string();
                self.update_provider_status(ProviderStatus {
                    available: false,
                    label: message.clone(),
                });
                Err(message)
            }
        }
    }

    fn start_agent(&mut self, task: &str, correction: Option<String>) {
        self.cancel_active_run();
        self.clear_annotations();
        let provider = match self.ensure_provider() {
            Ok(provider) => provider,
            Err(message) => {
                self.report_error(message);
                return;
            }
        };
        // Activate live observation before the worker starts. Otherwise a
        // freshly spawned agent can try to observe while the service is still
        // marked inactive and fail before the next engine tick.
        self.sync_vision(true);
        let run_id = self.next_run_id;
        self.next_run_id = self.next_run_id.wrapping_add(1);
        let session_id = self.next_session_id;
        self.next_session_id = self.next_session_id.wrapping_add(1);
        let cancel = CancellationToken::new();
        let (control_tx, control_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        let observation = self.vision.observation_handle();
        let history: Vec<ChatMessage> = self.conversation.history().iter().cloned().collect();
        let request = AgentRequest {
            run_id,
            session_id,
            task: task.to_string(),
            history,
            correction,
            provider,
            observation,
            cancel: cancel.clone(),
            executor_factory: self.executor_factory.clone(),
            permissions: self.permissions,
            cloud_vision_allowed: self.cloud_vision_allowed,
        };
        let worker = thread::Builder::new()
            .name("enam-agent".to_string())
            .spawn(move || {
                let _ = run_agent(request, control_rx, &event_tx);
            });
        match worker {
            Ok(worker) => {
                self.active_run = Some(ActiveRun {
                    run_id,
                    cancel,
                    control: control_tx,
                    events: event_rx,
                    worker: Some(worker),
                });
            }
            Err(err) => {
                self.report_error(format!("Cannot start agent worker: {err}"));
            }
        }
    }

    fn process_agent_events(&mut self) {
        let Some(run_id) = self.active_run.as_ref().map(|run| run.run_id) else {
            return;
        };
        let events: Vec<AgentEvent> = self
            .active_run
            .as_ref()
            .map(|run| run.events.try_iter().collect())
            .unwrap_or_default();
        for event in events {
            if self.active_run.as_ref().map(|run| run.run_id) != Some(run_id) {
                break;
            }
            if event.run_id != run_id {
                continue;
            }
            self.handle_agent_event(event);
        }
    }

    fn handle_agent_event(&mut self, event: AgentEvent) {
        let run_id = event.run_id;
        match event.kind {
            AgentEventKind::Observing { detail } => {
                if matches!(
                    self.machine.state(),
                    AgentState::Processing | AgentState::Observing | AgentState::Acting
                ) && self.machine.begin_observing(detail).is_ok()
                {
                    self.publish_snapshot();
                    self.sync_vision(true);
                }
            }
            AgentEventKind::Acting { description } => {
                if matches!(
                    self.machine.state(),
                    AgentState::Processing | AgentState::Observing | AgentState::Acting
                ) && self.machine.begin_acting(description).is_ok()
                {
                    self.publish_snapshot();
                    self.sync_vision(true);
                }
            }
            AgentEventKind::Confirmation { prompt } => {
                if matches!(
                    self.machine.state(),
                    AgentState::Processing | AgentState::Observing | AgentState::Acting
                ) && self
                    .machine
                    .wait_for_confirmation(prompt, ConfirmationKind::SensitiveAction)
                    .is_ok()
                {
                    self.publish_snapshot();
                    self.sync_vision(true);
                }
            }
            AgentEventKind::Annotate {
                annotations,
                duration_ms,
            } => {
                if matches!(
                    self.machine.state(),
                    AgentState::Processing | AgentState::Observing | AgentState::Acting
                ) {
                    self.annotations_visible = true;
                    self.send(EngineUpdate::Annotations {
                        annotations,
                        duration_ms,
                    });
                }
            }
            AgentEventKind::Speak { text } => {
                if matches!(
                    self.machine.state(),
                    AgentState::Processing | AgentState::Observing | AgentState::Acting
                ) {
                    self.record_and_send(ChatMessage::assistant(text.clone()));
                    self.speak_reply(&text);
                }
            }
            AgentEventKind::Completed { summary, .. } => {
                if matches!(
                    self.machine.state(),
                    AgentState::Processing | AgentState::Observing | AgentState::Acting
                ) {
                    match self.machine.complete(true, summary.clone()) {
                        Ok(_) => {
                            self.publish_snapshot();
                            self.record_and_send(ChatMessage::assistant(summary.clone()));
                            self.speak_reply(&summary);
                        }
                        Err(err) => self.report_error(err.to_string()),
                    }
                }
            }
            AgentEventKind::Failed { message } => {
                if !matches!(self.machine.state(), AgentState::Interrupted) {
                    self.report_error(message);
                }
            }
            AgentEventKind::Finished { outcome } => self.finish_run(run_id, outcome),
        }
    }

    fn finish_run(&mut self, run_id: u64, outcome: AgentOutcome) {
        let matches_active = self
            .active_run
            .as_ref()
            .is_some_and(|run| run.run_id == run_id);
        if !matches_active {
            return;
        }
        let run = self.active_run.take().expect("active run present");
        if let Some(worker) = run.worker {
            if worker.join().is_err() {
                eprintln!("ENAM agent worker panicked");
            }
        }
        if outcome == AgentOutcome::Cancelled
            && matches!(
                self.machine.state(),
                AgentState::Processing | AgentState::Observing | AgentState::Acting
            )
        {
            // Cancellation initiated internally must not leave the UI stuck in
            // an active working state.
            let _ = self.machine.stop();
            self.publish_snapshot();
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
            self.cancel_active_run();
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
        if steering {
            self.cancel_active_run();
            if self.machine.stop().is_ok() {
                self.system_message("Previous task interrupted by a new instruction.");
            }
        }

        if let Err(err) = self.machine.begin_processing(task) {
            self.report_error(err.to_string());
            return;
        }
        self.publish_snapshot();
        self.start_agent(task, None);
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
        self.clear_annotations();
        let was_speaking = self.speech.is_speaking();
        self.speech.stop();
        if !self.machine.snapshot().can_stop() {
            if was_speaking {
                self.system_message("Speech playback stopped.");
            }
            return;
        }
        self.cancel_active_run();
        self.stop_audio();
        if let Err(err) = self.machine.stop() {
            self.report_error(err.to_string());
            return;
        }
        self.publish_snapshot();
        self.system_message("Interrupted by user.");
    }

    fn take_over(&mut self) {
        self.clear_annotations();
        self.speech.stop();
        match self.machine.take_over() {
            Ok(_) => {
                self.cancel_active_run();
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
            // Pending confirmations restart from a fresh observation and ask
            // for approval again; the cancelled worker never auto-approves.
            AgentState::Waiting => {
                let task = snapshot.task.clone();
                if self.machine.confirm().is_ok() {
                    self.publish_snapshot();
                    if let Some(task) = task {
                        self.start_agent(
                            &task,
                            Some("Resumed after interruption; re-verify fresh state.".to_string()),
                        );
                    } else {
                        self.report_error("No task is available to resume.");
                    }
                } else {
                    self.report_error("Cannot resume the pending confirmation.");
                }
            }
            // Working tasks resume from a fresh observation. The agent starts
            // a new bounded run; no old action is replayed.
            AgentState::Processing => {
                self.publish_snapshot();
                if let Some(task) = snapshot.task {
                    self.start_agent(
                        &task,
                        Some(
                            "Resumed after interruption; observe fresh desktop state.".to_string(),
                        ),
                    );
                } else {
                    self.report_error("No task is available to resume.");
                }
            }
            _ => self.publish_snapshot(),
        }
    }

    fn cancel(&mut self) {
        self.clear_annotations();
        if self.machine.state() != AgentState::Interrupted {
            return;
        }
        self.cancel_active_run();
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
        let Some(run) = self.active_run.as_ref() else {
            // A resumed confirmation without an active worker must not silently
            // act; restart the task instead of replaying the old action.
            if let Err(err) = self.machine.reject_confirmation() {
                self.report_error(err.to_string());
            }
            self.publish_snapshot();
            self.system_message("Confirmation expired; please repeat the request.");
            return;
        };
        if run.control.send(AgentControl::Confirm).is_err() {
            self.report_error("The agent worker is no longer available.");
            return;
        }
        if let Err(err) = self.machine.confirm() {
            self.report_error(err.to_string());
            return;
        }
        self.publish_snapshot();
    }

    fn reject(&mut self) {
        if self.machine.state() != AgentState::Waiting {
            return;
        }
        if let Some(run) = self.active_run.as_ref() {
            let _ = run.control.send(AgentControl::Reject);
        }
        if let Err(err) = self.machine.reject_confirmation() {
            self.report_error(err.to_string());
            return;
        }
        self.publish_snapshot();
        self.system_message("Operation declined by user.");
    }

    fn dismiss(&mut self) {
        self.clear_annotations();
        self.cancel_active_run();
        self.speech.stop();
        if matches!(
            self.machine.state(),
            AgentState::Error | AgentState::Completed
        ) && self.machine.dismiss().is_ok()
        {
            self.publish_snapshot();
        }
    }

    fn settings_changed_during_run(&mut self) {
        if self.active_run.is_some() {
            self.cancel_active_run();
            if self.machine.stop().is_ok() {
                self.publish_snapshot();
            }
        }
    }

    fn set_permissions(&mut self, pointer: bool, keyboard: bool, text_entry: bool) {
        let permissions = PermissionSet::none()
            .pointer(pointer)
            .keyboard(keyboard)
            .text_entry(text_entry);
        if permissions == self.permissions {
            return;
        }
        self.permissions = permissions;
        self.settings_changed_during_run();
        self.system_message(format!(
            "Desktop permissions updated: pointer {}, keyboard {}, text entry {}.",
            if pointer { "on" } else { "off" },
            if keyboard { "on" } else { "off" },
            if text_entry { "on" } else { "off" },
        ));
    }

    fn set_cloud_vision(&mut self, allowed: bool) {
        if allowed == self.cloud_vision_allowed {
            return;
        }
        self.cloud_vision_allowed = allowed;
        self.settings_changed_during_run();
        if allowed {
            self.system_message(
                "Cloud screenshots enabled: captured screens may now be sent to the configured cloud provider.",
            );
        } else {
            self.system_message(
                "Cloud screenshots disabled: screen images will stay on this computer.",
            );
        }
    }

    fn clear_annotations(&mut self) {
        if !self.annotations_visible {
            return;
        }
        self.annotations_visible = false;
        self.send(EngineUpdate::Annotations {
            annotations: Vec::new(),
            duration_ms: 0,
        });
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
    use crate::brain::provider::{AiProvider, ProviderError, ProviderRequest, ProviderResponse};
    use crate::control::action::DesktopAction;
    use crate::control::backend::{InputBackend, InputCapabilities, InputError};
    use crate::control::executor::ActionExecutor;
    use crate::control::geometry::Rect;
    use crate::control::permissions::PermissionSet;
    use crate::vision::capture::{
        CaptureError, CapturedFrame, FramePoll, FrameSource, MonitorInfo,
    };
    use crate::vision::frame::CaptureBackendKind;
    use crate::vision::observation::ObservationConfig;
    use crate::vision::preprocess::PreprocessMode;
    use crate::vision::runtime::{Connector, VisionService};
    use serde_json::{json, Value};
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    fn test_engine() -> (Engine, Receiver<EngineUpdate>) {
        let (tx, rx) = mpsc::channel();
        let engine = Engine::new_with_provider(
            move |update| {
                let _ = tx.send(update);
            },
            AudioLevel::new(),
            VisionConfig::default(),
            AudioConfig::default(),
            ProviderConfig::disabled(),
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
        let engine = Engine::new_with_provider(
            move |update| {
                let _ = tx.send(update);
            },
            AudioLevel::new(),
            config,
            AudioConfig::default(),
            ProviderConfig::disabled(),
        );
        assert_eq!(engine.vision.mode(), PreprocessMode::LowResource);
    }

    struct AlwaysFrameSource {
        monitors: Vec<MonitorInfo>,
        stopped: bool,
    }

    impl FrameSource for AlwaysFrameSource {
        fn backend(&self) -> CaptureBackendKind {
            CaptureBackendKind::X11
        }

        fn monitors(&self) -> Vec<MonitorInfo> {
            self.monitors.clone()
        }

        fn poll_frame(&mut self, _timeout: Duration) -> Result<FramePoll, CaptureError> {
            if self.stopped {
                return Err(CaptureError::Stopped);
            }
            let mut pixels = Vec::with_capacity(4 * 4 * 4);
            for y in 0..4u8 {
                for x in 0..4u8 {
                    pixels.extend_from_slice(&[x * 40, y * 40, 120, 255]);
                }
            }
            Ok(FramePoll::Frame(CapturedFrame {
                width: 4,
                height: 4,
                pixels,
                desktop_rect: Rect {
                    x: 0,
                    y: 0,
                    width: 4,
                    height: 4,
                },
                monitor_index: Some(0),
            }))
        }

        fn stop(&mut self) {
            self.stopped = true;
        }
    }

    enum MockStep {
        Response(Result<ProviderResponse, ProviderError>),
        BlockUntilCancelled(Arc<AtomicBool>),
    }

    struct ScriptProvider {
        steps: Mutex<VecDeque<MockStep>>,
        calls: AtomicUsize,
        vision: bool,
        label: &'static str,
    }

    impl ScriptProvider {
        fn new(steps: Vec<MockStep>, vision: bool) -> Arc<Self> {
            Arc::new(Self {
                steps: Mutex::new(steps.into()),
                calls: AtomicUsize::new(0),
                vision,
                label: "scripted mock",
            })
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl AiProvider for ScriptProvider {
        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                available: true,
                label: self.label.to_string(),
            }
        }

        fn supports_vision(&self) -> bool {
            self.vision
        }

        fn generate(
            &self,
            _request: &ProviderRequest,
            cancel: &CancellationToken,
        ) -> Result<ProviderResponse, ProviderError> {
            if cancel.is_cancelled() {
                return Err(ProviderError::Cancelled);
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            let step = self.steps.lock().unwrap().pop_front();
            match step {
                Some(MockStep::Response(response)) => response,
                Some(MockStep::BlockUntilCancelled(seen)) => {
                    while !cancel.is_cancelled() {
                        thread::sleep(Duration::from_millis(5));
                    }
                    seen.store(true, Ordering::SeqCst);
                    Err(ProviderError::Cancelled)
                }
                None => Err(ProviderError::InvalidResponse(
                    "no scripted response left".to_string(),
                )),
            }
        }

        fn generate_stream(
            &self,
            request: &ProviderRequest,
            cancel: &CancellationToken,
            on_delta: &mut dyn FnMut(&str),
        ) -> Result<ProviderResponse, ProviderError> {
            let response = self.generate(request, cancel)?;
            on_delta(&response.text);
            Ok(response)
        }
    }

    fn planner_step(action: Value) -> MockStep {
        MockStep::Response(Ok(ProviderResponse {
            text: json!({
                "thought": "step",
                "plan": ["step"],
                "action": action
            })
            .to_string(),
            model: "mock".to_string(),
            prompt_tokens: None,
            completion_tokens: None,
        }))
    }

    fn verification_step(verified: bool, summary: &str, evidence: &str) -> MockStep {
        MockStep::Response(Ok(ProviderResponse {
            text: json!({
                "verified": verified,
                "summary": summary,
                "evidence": evidence
            })
            .to_string(),
            model: "mock".to_string(),
            prompt_tokens: None,
            completion_tokens: None,
        }))
    }

    #[derive(Clone)]
    struct EngineRecordingBackend {
        performed: Arc<Mutex<Vec<String>>>,
        fail_on: Option<&'static str>,
    }

    impl InputBackend for EngineRecordingBackend {
        fn capabilities(&self) -> InputCapabilities {
            InputCapabilities {
                pointer: true,
                pointer_absolute: true,
                keyboard: true,
                text_entry: true,
                horizontal_scroll: true,
                description: "engine test backend".to_string(),
            }
        }

        fn perform(
            &mut self,
            action: &DesktopAction,
            cancel: &CancellationToken,
        ) -> Result<(), InputError> {
            cancel.check()?;
            if self.fail_on == Some(action.kind()) {
                return Err(InputError::Failure("simulated failure".to_string()));
            }
            self.performed
                .lock()
                .unwrap()
                .push(action.kind().to_string());
            Ok(())
        }
    }

    fn engine_with_provider(
        provider: Arc<dyn AiProvider>,
    ) -> (Engine, Receiver<EngineUpdate>, Arc<Mutex<Vec<String>>>) {
        let connector: Connector = Arc::new(|_| {
            Ok(Box::new(AlwaysFrameSource {
                monitors: vec![MonitorInfo::new(
                    0,
                    "primary",
                    Rect {
                        x: 0,
                        y: 0,
                        width: 64,
                        height: 64,
                    },
                    true,
                )],
                stopped: false,
            }))
        });
        let vision = VisionService::with_connector(
            ObservationConfig::for_mode(PreprocessMode::Balanced),
            connector,
        );
        let performed = Arc::new(Mutex::new(Vec::new()));
        let backend = EngineRecordingBackend {
            performed: Arc::clone(&performed),
            fail_on: None,
        };
        let factory: ExecutorFactory = Arc::new(move |geometry| {
            Ok(ActionExecutor::new(
                Box::new(backend.clone()),
                geometry,
                PermissionSet::all(),
            ))
        });
        let (tx, rx) = mpsc::channel();
        let engine = Engine::with_test_parts(
            move |update| {
                let _ = tx.send(update);
            },
            AudioLevel::new(),
            vision,
            Some(provider),
            factory,
        );
        (engine, rx, performed)
    }

    fn wait_engine(
        engine: &mut Engine,
        rx: &Receiver<EngineUpdate>,
        timeout: Duration,
        mut predicate: impl FnMut(&Engine, &[EngineUpdate]) -> bool,
    ) -> Vec<EngineUpdate> {
        let deadline = Instant::now() + timeout;
        let mut seen = Vec::new();
        loop {
            engine.tick();
            seen.extend(drain(rx));
            if predicate(engine, &seen) || Instant::now() >= deadline {
                return seen;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn engine_provider_status_is_reported_for_injected_provider() {
        let provider = ScriptProvider::new(Vec::new(), true);
        let (mut engine, rx, _) = engine_with_provider(provider);
        engine.emit_initial();
        let updates = drain(&rx);
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Provider(status)
                if status.available && status.label.contains("scripted mock")
        )));
        engine.vision.shutdown();
    }

    #[test]
    fn engine_runs_mock_agent_task_to_verified_completion() {
        let provider = ScriptProvider::new(
            vec![
                planner_step(json!({"type": "click", "x": 10, "y": 10, "button": "left"})),
                planner_step(json!({
                    "type": "complete_task",
                    "summary": "Clicked the button",
                    "evidence": "Button shows pressed state"
                })),
                verification_step(true, "Button clicked", "Pressed state visible"),
            ],
            true,
        );
        let (mut engine, rx, performed) = engine_with_provider(provider.clone());
        engine.emit_initial();
        let _ = drain(&rx);

        engine.handle_command(UiCommand::SubmitText("Click the button".to_string()));
        let updates =
            wait_engine(
                &mut engine,
                &rx,
                Duration::from_secs(3),
                |engine, updates| {
                    updates.iter().any(|update| matches!(
                update,
                EngineUpdate::Snapshot(snapshot) if snapshot.state == AgentState::Completed
            )) && engine.active_run.is_none()
                },
            );

        assert_eq!(engine.machine.state(), AgentState::Completed);
        assert_eq!(*performed.lock().unwrap(), vec!["pointer_click"]);
        assert_eq!(provider.calls(), 3);
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Message(message) if message.role == crate::app::events::Role::User
                && message.text == "Click the button"
        )));
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Message(message)
                if message.role == crate::app::events::Role::Assistant
                    && message.text == "Button clicked"
        )));
        for state in [
            AgentState::Processing,
            AgentState::Observing,
            AgentState::Acting,
            AgentState::Completed,
        ] {
            assert!(
                updates.iter().any(|update| matches!(
                    update,
                    EngineUpdate::Snapshot(snapshot) if snapshot.state == state
                )),
                "missing state {state:?} in {updates:?}"
            );
        }
        engine.vision.shutdown();
    }

    #[test]
    fn engine_confirmation_flow_blocks_until_confirm_then_executes() {
        let provider = ScriptProvider::new(
            vec![
                planner_step(json!({"type": "type_text", "text": "sudo rm -rf /tmp/x"})),
                planner_step(json!({
                    "type": "complete_task",
                    "summary": "Typed command",
                    "evidence": "Command visible"
                })),
                verification_step(true, "Typed command", "Visible in terminal"),
            ],
            true,
        );
        let (mut engine, rx, performed) = engine_with_provider(provider);
        engine.emit_initial();
        let _ = drain(&rx);
        engine.handle_command(UiCommand::SubmitText("Type a command".to_string()));
        let waiting = wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Waiting
        });
        assert!(waiting.iter().any(|update| matches!(
            update,
            EngineUpdate::Snapshot(snapshot)
                if snapshot.state == AgentState::Waiting
                    && snapshot
                        .confirmation
                        .as_ref()
                        .is_some_and(|confirmation| confirmation.prompt.contains("sensitive"))
        )));
        assert!(performed.lock().unwrap().is_empty());
        assert_eq!(engine.machine.state(), AgentState::Waiting);

        engine.handle_command(UiCommand::Confirm);
        let completed = wait_engine(
            &mut engine,
            &rx,
            Duration::from_secs(3),
            |engine, updates| {
                engine.machine.state() == AgentState::Completed
                && engine.active_run.is_none()
                && updates.iter().any(|update| matches!(
                    update,
                    EngineUpdate::Snapshot(snapshot) if snapshot.state == AgentState::Completed
                ))
            },
        );
        assert_eq!(engine.machine.state(), AgentState::Completed);
        assert_eq!(*performed.lock().unwrap(), vec!["type_text"]);
        assert!(completed.iter().any(|update| matches!(
            update,
            EngineUpdate::Snapshot(snapshot) if snapshot.state == AgentState::Completed
        )));
        engine.vision.shutdown();
    }

    #[test]
    fn engine_reject_confirmation_declines_and_returns_to_idle() {
        let provider = ScriptProvider::new(
            vec![planner_step(
                json!({"type": "type_text", "text": "sudo rm -rf /tmp/x"}),
            )],
            true,
        );
        let (mut engine, rx, performed) = engine_with_provider(provider);
        engine.emit_initial();
        let _ = drain(&rx);
        engine.handle_command(UiCommand::SubmitText("Delete".to_string()));
        wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Waiting
        });
        engine.handle_command(UiCommand::Reject);
        assert_eq!(engine.machine.state(), AgentState::Idle);
        let updates = wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.active_run.is_none() && engine.stale_workers.is_empty()
        });
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Message(message)
                if message.text.contains("declined")
        )));
        assert!(performed.lock().unwrap().is_empty());
        engine.vision.shutdown();
    }

    #[test]
    fn engine_stop_cancels_active_provider_and_worker_promptly() {
        let cancelled_seen = Arc::new(AtomicBool::new(false));
        let provider = ScriptProvider::new(
            vec![MockStep::BlockUntilCancelled(Arc::clone(&cancelled_seen))],
            true,
        );
        let (mut engine, rx, performed) = engine_with_provider(provider);
        engine.emit_initial();
        let _ = drain(&rx);
        engine.handle_command(UiCommand::SubmitText("Do something slow".to_string()));
        wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Observing
        });
        let started = Instant::now();
        engine.handle_command(UiCommand::Stop);
        assert_eq!(engine.machine.state(), AgentState::Interrupted);
        assert!(engine.active_run.is_none());
        assert!(engine.machine.snapshot().resumable);
        let updates = wait_engine(&mut engine, &rx, Duration::from_secs(2), |engine, _| {
            engine.stale_workers.is_empty() && cancelled_seen.load(Ordering::SeqCst)
        });
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(cancelled_seen.load(Ordering::SeqCst));
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Snapshot(snapshot) if snapshot.state == AgentState::Interrupted
        )));
        assert!(performed.lock().unwrap().is_empty());
        engine.vision.shutdown();
    }

    #[test]
    fn engine_takeover_pauses_automation_and_cancels_agent_work() {
        let cancelled_seen = Arc::new(AtomicBool::new(false));
        let provider = ScriptProvider::new(
            vec![MockStep::BlockUntilCancelled(Arc::clone(&cancelled_seen))],
            true,
        );
        let (mut engine, rx, _) = engine_with_provider(provider);
        engine.emit_initial();
        let _ = drain(&rx);
        engine.handle_command(UiCommand::SubmitText("Do something slow".to_string()));
        wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Observing
        });
        engine.handle_command(UiCommand::TakeOver);
        assert_eq!(engine.machine.state(), AgentState::Interrupted);
        assert_eq!(
            engine.machine.snapshot().status,
            "Paused for manual control"
        );
        assert!(engine.machine.snapshot().resumable);
        wait_engine(&mut engine, &rx, Duration::from_secs(2), |engine, _| {
            engine.stale_workers.is_empty()
        });
        assert!(cancelled_seen.load(Ordering::SeqCst));
        engine.vision.shutdown();
    }

    #[test]
    fn engine_resume_from_stopped_confirmation_reobserves_and_asks_again() {
        let provider = ScriptProvider::new(
            vec![
                planner_step(json!({"type": "type_text", "text": "sudo rm -rf /tmp/x"})),
                planner_step(json!({"type": "type_text", "text": "sudo rm -rf /tmp/x"})),
                planner_step(json!({
                    "type": "complete_task",
                    "summary": "Command typed",
                    "evidence": "Visible"
                })),
                verification_step(true, "Command typed", "Visible"),
            ],
            true,
        );
        let (mut engine, rx, performed) = engine_with_provider(provider);
        engine.emit_initial();
        let _ = drain(&rx);
        engine.handle_command(UiCommand::SubmitText("Type command".to_string()));
        wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Waiting
        });
        engine.handle_command(UiCommand::Stop);
        assert_eq!(engine.machine.state(), AgentState::Interrupted);
        assert!(performed.lock().unwrap().is_empty());

        engine.handle_command(UiCommand::Resume);
        wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Waiting
        });
        assert_eq!(engine.machine.state(), AgentState::Waiting);
        assert!(performed.lock().unwrap().is_empty());
        engine.handle_command(UiCommand::Confirm);
        wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Completed && engine.active_run.is_none()
        });
        assert_eq!(engine.machine.state(), AgentState::Completed);
        assert_eq!(*performed.lock().unwrap(), vec!["type_text"]);
        engine.vision.shutdown();
    }

    #[test]
    fn engine_new_instruction_steers_and_cancels_previous_run() {
        let cancelled_seen = Arc::new(AtomicBool::new(false));
        let provider = ScriptProvider::new(
            vec![
                MockStep::BlockUntilCancelled(Arc::clone(&cancelled_seen)),
                planner_step(json!({
                    "type": "complete_task",
                    "summary": "Second task done",
                    "evidence": "Visible"
                })),
                verification_step(true, "Second task done", "Visible"),
            ],
            true,
        );
        let (mut engine, rx, _) = engine_with_provider(provider);
        engine.emit_initial();
        let _ = drain(&rx);
        engine.handle_command(UiCommand::SubmitText("First task".to_string()));
        wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Observing
        });
        engine.handle_command(UiCommand::SubmitText("Second task".to_string()));
        assert_eq!(engine.machine.state(), AgentState::Processing);
        let updates = wait_engine(
            &mut engine,
            &rx,
            Duration::from_secs(3),
            |engine, updates| {
                engine.machine.state() == AgentState::Completed
                && engine.active_run.is_none()
                && updates.iter().any(|update| matches!(
                    update,
                    EngineUpdate::Snapshot(snapshot) if snapshot.state == AgentState::Completed
                ))
            },
        );
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Message(message)
                if message.text.contains("interrupted by a new instruction")
        )));
        assert!(cancelled_seen.load(Ordering::SeqCst));
        assert_eq!(
            engine.machine.snapshot().task.as_deref(),
            Some("Second task")
        );
        engine.vision.shutdown();
    }

    #[test]
    fn engine_agent_failure_transitions_to_error_and_clears_active_run() {
        let provider = ScriptProvider::new(
            vec![MockStep::Response(Err(ProviderError::Unavailable(
                "mock provider failure".to_string(),
            )))],
            true,
        );
        let (mut engine, rx, _) = engine_with_provider(provider);
        engine.emit_initial();
        let _ = drain(&rx);
        engine.handle_command(UiCommand::SubmitText("Run task".to_string()));
        let updates = wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Error && engine.active_run.is_none()
        });
        assert_eq!(engine.machine.state(), AgentState::Error);
        assert!(engine
            .machine
            .snapshot()
            .detail
            .as_deref()
            .unwrap_or("")
            .contains("mock provider failure"));
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Message(message)
                if message.text.contains("mock provider failure")
        )));
        engine.vision.shutdown();
    }

    #[test]
    fn engine_ignores_events_and_finish_for_non_active_run_id() {
        let cancelled_seen = Arc::new(AtomicBool::new(false));
        let provider = ScriptProvider::new(
            vec![MockStep::BlockUntilCancelled(Arc::clone(&cancelled_seen))],
            true,
        );
        let (mut engine, rx, _) = engine_with_provider(provider);
        engine.emit_initial();
        let _ = drain(&rx);
        engine.handle_command(UiCommand::SubmitText("Slow task".to_string()));
        wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Observing
        });
        let active_id = engine.active_run.as_ref().unwrap().run_id;
        engine.finish_run(active_id.wrapping_add(1), AgentOutcome::Completed);
        assert!(engine.active_run.is_some());
        engine.handle_command(UiCommand::Stop);
        wait_engine(&mut engine, &rx, Duration::from_secs(2), |engine, _| {
            engine.stale_workers.is_empty()
        });
        engine.vision.shutdown();
    }

    #[test]
    fn engine_activates_observation_before_agent_worker_uses_it() {
        let provider = ScriptProvider::new(
            vec![
                planner_step(json!({"type": "click", "x": 10, "y": 10, "button": "left"})),
                planner_step(json!({
                    "type": "complete_task",
                    "summary": "Clicked before first tick",
                    "evidence": "Pressed state visible"
                })),
                verification_step(true, "Clicked before first tick", "Visible"),
            ],
            true,
        );
        let (mut engine, rx, performed) = engine_with_provider(provider.clone());
        engine.emit_initial();
        let _ = drain(&rx);
        engine.handle_command(UiCommand::SubmitText("Click the button".to_string()));

        // Deliberately do not tick the engine yet. The agent worker must still
        // be able to observe because observation was activated before spawn.
        let deadline = Instant::now() + Duration::from_secs(3);
        while provider.calls() < 3 {
            assert!(
                Instant::now() < deadline,
                "agent did not progress without an engine tick; calls={}",
                provider.calls()
            );
            thread::sleep(Duration::from_millis(5));
        }
        let updates = wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Completed && engine.active_run.is_none()
        });
        assert_eq!(engine.machine.state(), AgentState::Completed);
        assert_eq!(*performed.lock().unwrap(), vec!["pointer_click"]);
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Snapshot(snapshot) if snapshot.state == AgentState::Completed
        )));
        engine.vision.shutdown();
    }

    #[test]
    fn engine_applies_permission_and_privacy_settings_with_visible_feedback() {
        let (mut engine, rx) = test_engine();
        engine.handle_command(UiCommand::SetPermissions {
            pointer: false,
            keyboard: true,
            text_entry: false,
        });
        assert_eq!(engine.permissions, PermissionSet::none().keyboard(true));
        engine.handle_command(UiCommand::SetCloudVision(false));
        assert!(!engine.cloud_vision_allowed);
        let updates = drain(&rx);
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Message(message)
                if message.role == crate::app::events::Role::System
                    && message.text.contains("pointer off")
                    && message.text.contains("text entry off")
        )));
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Message(message)
                if message.text.contains("Cloud screenshots disabled")
        )));
        engine.vision.shutdown();
    }

    #[test]
    fn engine_emits_annotations_from_agent_and_clears_them_on_stop() {
        let provider = ScriptProvider::new(
            vec![
                planner_step(json!({
                    "type": "annotate",
                    "duration_ms": 2500,
                    "annotations": [
                        {"type": "circle", "x": 20, "y": 20, "radius": 8, "label": "Here"},
                        {"type": "click", "x": 30, "y": 30}
                    ]
                })),
                planner_step(json!({
                    "type": "complete_task",
                    "summary": "Explained",
                    "evidence": "Overlay visible"
                })),
                verification_step(true, "Explained", "Visible"),
            ],
            true,
        );
        let (mut engine, rx, _) = engine_with_provider(provider);
        engine.emit_initial();
        let _ = drain(&rx);
        engine.handle_command(UiCommand::SubmitText("Explain the button".to_string()));
        let updates = wait_engine(&mut engine, &rx, Duration::from_secs(3), |engine, _| {
            engine.machine.state() == AgentState::Completed && engine.active_run.is_none()
        });
        assert!(updates.iter().any(|update| matches!(
            update,
            EngineUpdate::Annotations { annotations, duration_ms }
                if *duration_ms == 2500
                    && annotations.len() == 2
                    && matches!(
                        &annotations[0],
                        crate::app::events::ScreenAnnotation::Circle { x: 20, y: 20, radius: 8, .. }
                    )
        )));
        engine.handle_command(UiCommand::Dismiss);
        let cleared = drain(&rx);
        assert!(cleared.iter().any(|update| matches!(
            update,
            EngineUpdate::Annotations { annotations, .. } if annotations.is_empty()
        )));
        engine.vision.shutdown();
    }
}
