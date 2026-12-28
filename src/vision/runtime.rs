//! Background observation service used by the application engine.
//!
//! Screen capture runs on its own worker thread only while the assistant is
//! doing active work. The worker is completely idle otherwise: it blocks on a
//! control channel and never opens a capture backend while ENAM is idle,
//! listening, interrupted, completed, or showing an error. A fresh observation
//! session is opened when active work begins and closed (releasing the X11
//! connection or Wayland portal session and PipeWire stream) when it ends.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::app::state::AgentState;
use crate::control::cancellation::CancellationToken;
use crate::platform::is_wayland_session;
use crate::platform::wayland_capture::{WaylandScreenCastCapture, PORTAL_START_TIMEOUT};
use crate::platform::x11_capture::X11Capture;
use crate::vision::capture::{CaptureError, CaptureTarget, FrameSource};
use crate::vision::frame::CaptureBackendKind;
use crate::vision::observation::{
    ObservationConfig, ObservationEvent, ObservationEventKind, ObservationSession,
    ObservationStats, ObservationStopReason,
};
use crate::vision::preprocess::PreprocessMode;

/// Maximum time the active worker sleeps without checking control messages.
const ACTIVE_WAIT_SLICE: Duration = Duration::from_millis(10);
/// Maximum time a single frame poll may block the worker.
const FRAME_POLL_WAIT: Duration = Duration::from_millis(10);

/// Whether the agent state requires live desktop observation.
///
/// Observation is deliberately excluded for `Idle`, `Listening`, `Interrupted`,
/// `Completed`, and `Error`. Screen capture must never remain active outside
/// active working states.
pub fn should_observe(state: AgentState) -> bool {
    matches!(
        state,
        AgentState::Processing | AgentState::Observing | AgentState::Acting | AgentState::Waiting
    )
}

/// Current observation status reported to the UI.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionStatus {
    pub active: bool,
    pub mode: PreprocessMode,
    pub backend: Option<CaptureBackendKind>,
    pub summary: String,
    pub stats: ObservationStats,
    pub last_error: Option<String>,
}

impl VisionStatus {
    pub fn idle(mode: PreprocessMode) -> Self {
        Self {
            active: false,
            mode,
            backend: None,
            summary: format!("{} · idle (no capture)", mode.label()),
            stats: ObservationStats::default(),
            last_error: None,
        }
    }
}

pub(crate) type Connector =
    Arc<dyn Fn(&CancellationToken) -> Result<Box<dyn FrameSource>, CaptureError> + Send + Sync>;

enum WorkerCommand {
    Start {
        config: ObservationConfig,
        cancel: CancellationToken,
    },
    Stop,
    Shutdown,
}

struct ActiveSession {
    session: ObservationSession,
    started: Instant,
    backend: CaptureBackendKind,
    mode: PreprocessMode,
    cancel: CancellationToken,
    last_error: Option<String>,
}

/// Controller for the background observation worker owned by the engine thread.
pub struct VisionService {
    commands: Sender<WorkerCommand>,
    reports: Receiver<VisionStatus>,
    thread: Option<JoinHandle<()>>,
    config: ObservationConfig,
    requested_active: bool,
    cancel: Option<CancellationToken>,
    spawn_error: Option<String>,
}

impl VisionService {
    pub fn new(config: ObservationConfig) -> Self {
        Self::with_connector(config, Arc::new(default_connector))
    }

    pub(crate) fn with_connector(config: ObservationConfig, connector: Connector) -> Self {
        let (command_tx, command_rx) = mpsc::channel();
        let (report_tx, report_rx) = mpsc::channel();
        let mode = config.mode;
        let (thread, spawn_error) = match thread::Builder::new()
            .name("enam-vision".to_string())
            .spawn(move || worker_loop(command_rx, report_tx, mode, connector))
        {
            Ok(thread) => (Some(thread), None),
            Err(err) => (
                None,
                Some(format!("cannot start observation worker thread: {err}")),
            ),
        };
        Self {
            commands: command_tx,
            reports: report_rx,
            thread,
            config,
            requested_active: false,
            cancel: None,
            spawn_error,
        }
    }

    pub fn mode(&self) -> PreprocessMode {
        self.config.mode
    }

    pub fn is_requested_active(&self) -> bool {
        self.requested_active
    }

    /// Start or stop observation according to the current agent state.
    /// Repeated calls with the same value are ignored, so the engine can call
    /// this on every tick.
    pub fn set_active(&mut self, active: bool) {
        if active == self.requested_active {
            return;
        }
        self.requested_active = active;
        if active {
            let cancel = CancellationToken::new();
            self.cancel = Some(cancel.clone());
            let _ = self.commands.send(WorkerCommand::Start {
                config: self.config.clone(),
                cancel,
            });
        } else {
            if let Some(cancel) = self.cancel.take() {
                cancel.cancel();
            }
            let _ = self.commands.send(WorkerCommand::Stop);
        }
    }

    /// Collect observation status updates produced since the last call.
    pub fn drain(&mut self) -> Vec<VisionStatus> {
        let mut updates = Vec::new();
        if let Some(error) = self.spawn_error.take() {
            updates.push(VisionStatus {
                active: false,
                mode: self.config.mode,
                backend: None,
                summary: format!("Observation unavailable: {error}"),
                stats: ObservationStats::default(),
                last_error: Some(error),
            });
        }
        updates.extend(self.reports.try_iter());
        updates
    }

    /// Stop any active capture and release the worker thread.
    pub fn shutdown(&mut self) {
        if let Some(cancel) = self.cancel.take() {
            cancel.cancel();
        }
        let _ = self.commands.send(WorkerCommand::Stop);
        let _ = self.commands.send(WorkerCommand::Shutdown);
        if let Some(thread) = self.thread.take() {
            if thread.join().is_err() {
                eprintln!("ENAM observation worker panicked during shutdown");
            }
        }
        self.requested_active = false;
    }
}

impl Drop for VisionService {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Open the real screen capture backend for the running display session.
///
/// Wayland sessions use the XDG ScreenCast portal and PipeWire; X11 sessions
/// use native `XGetImage` capture. A cancellation token aborts a pending
/// portal permission request promptly.
pub fn connect_preferred_source(
    target: CaptureTarget,
    cancel: &CancellationToken,
) -> Result<Box<dyn FrameSource>, CaptureError> {
    if cancel.is_cancelled() {
        return Err(CaptureError::Stopped);
    }
    if is_wayland_session() {
        WaylandScreenCastCapture::connect_cancellable(target, PORTAL_START_TIMEOUT, cancel.clone())
            .map(|source| Box::new(source) as Box<dyn FrameSource>)
    } else {
        X11Capture::connect(target).map(|source| Box::new(source) as Box<dyn FrameSource>)
    }
}

fn default_connector(cancel: &CancellationToken) -> Result<Box<dyn FrameSource>, CaptureError> {
    connect_preferred_source(CaptureTarget::PrimaryMonitor, cancel)
}

fn worker_loop(
    commands: Receiver<WorkerCommand>,
    reports: Sender<VisionStatus>,
    initial_mode: PreprocessMode,
    connector: Connector,
) {
    let mut mode = initial_mode;
    let mut active: Option<ActiveSession> = None;
    loop {
        // Process every queued control message before touching the source.
        let mut shutdown = false;
        loop {
            match commands.try_recv() {
                Ok(command) => {
                    if apply_command(command, &mut active, &mut mode, &connector, &reports) {
                        shutdown = true;
                        break;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    shutdown = true;
                    break;
                }
            }
        }
        if shutdown {
            if let Some(mut session) = active.take() {
                session.cancel.cancel();
                stop_session(&mut session, ObservationStopReason::Requested, &reports);
            }
            break;
        }

        match active.as_mut() {
            None => match commands.recv() {
                Ok(command) => {
                    if apply_command(command, &mut active, &mut mode, &connector, &reports) {
                        break;
                    }
                }
                Err(_) => break,
            },
            Some(session) => {
                if session.cancel.is_cancelled() {
                    let mut stopped = active.take().expect("session present");
                    stop_session(&mut stopped, ObservationStopReason::Requested, &reports);
                    continue;
                }
                let elapsed = session.started.elapsed();
                let next_capture = session.session.next_capture_at();
                if elapsed >= next_capture {
                    let events = session.session.poll_if_due(FRAME_POLL_WAIT, elapsed);
                    let stopped = session.session.is_stopped();
                    for event in &events {
                        emit_event(session, event, &reports);
                    }
                    if stopped {
                        active = None;
                    }
                    continue;
                }
                let wait = (next_capture - elapsed)
                    .min(ACTIVE_WAIT_SLICE)
                    .max(Duration::from_millis(1));
                match commands.recv_timeout(wait) {
                    Ok(command) => {
                        if apply_command(command, &mut active, &mut mode, &connector, &reports) {
                            break;
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        let mut stopped = active.take().expect("session present");
                        stopped.cancel.cancel();
                        stop_session(&mut stopped, ObservationStopReason::Requested, &reports);
                        break;
                    }
                }
            }
        }
    }
}

/// Apply one control message. Returns true when the worker should exit.
fn apply_command(
    command: WorkerCommand,
    active: &mut Option<ActiveSession>,
    mode: &mut PreprocessMode,
    connector: &Connector,
    reports: &Sender<VisionStatus>,
) -> bool {
    match command {
        WorkerCommand::Start { config, cancel } => {
            *mode = config.mode;
            if let Some(mut current) = active.take() {
                current.cancel.cancel();
                stop_session(&mut current, ObservationStopReason::Requested, reports);
            }
            if let Some(started) = start_session(config, cancel, connector, reports) {
                *active = Some(started);
            }
            false
        }
        WorkerCommand::Stop => {
            if let Some(mut current) = active.take() {
                current.cancel.cancel();
                stop_session(&mut current, ObservationStopReason::Requested, reports);
            }
            false
        }
        WorkerCommand::Shutdown => {
            if let Some(mut current) = active.take() {
                current.cancel.cancel();
                stop_session(&mut current, ObservationStopReason::Requested, reports);
            }
            true
        }
    }
}

fn start_session(
    config: ObservationConfig,
    cancel: CancellationToken,
    connector: &Connector,
    reports: &Sender<VisionStatus>,
) -> Option<ActiveSession> {
    if cancel.is_cancelled() {
        return None;
    }
    let source = match connector(&cancel) {
        Ok(source) => source,
        Err(CaptureError::Stopped) => return None,
        Err(err) => {
            let mode = config.mode;
            let message = err.to_string();
            send_status(
                reports,
                VisionStatus {
                    active: false,
                    mode,
                    backend: None,
                    summary: format!("Observation unavailable: {message}"),
                    stats: ObservationStats::default(),
                    last_error: Some(message),
                },
            );
            return None;
        }
    };
    if cancel.is_cancelled() {
        let mut source = source;
        source.stop();
        return None;
    }
    let backend = source.backend();
    let mode = config.mode;
    let mut session = match ObservationSession::new(source, config) {
        Ok(session) => session,
        Err(err) => {
            send_status(
                reports,
                VisionStatus {
                    active: false,
                    mode,
                    backend: Some(backend),
                    summary: format!("Observation unavailable: {err}"),
                    stats: ObservationStats::default(),
                    last_error: Some(err),
                },
            );
            return None;
        }
    };
    if cancel.is_cancelled() {
        let _ = session.stop(Duration::ZERO, ObservationStopReason::Requested);
        return None;
    }
    let mut active = ActiveSession {
        session,
        started: Instant::now(),
        backend,
        mode,
        cancel,
        last_error: None,
    };
    let started_event = active.session.started_event();
    emit_event(&mut active, &started_event, reports);
    Some(active)
}

fn stop_session(
    active: &mut ActiveSession,
    reason: ObservationStopReason,
    reports: &Sender<VisionStatus>,
) {
    let elapsed = active.started.elapsed();
    if let Some(event) = active.session.stop(elapsed, reason) {
        emit_event(active, &event, reports);
    }
}

fn emit_event(
    active: &mut ActiveSession,
    event: &ObservationEvent,
    reports: &Sender<VisionStatus>,
) {
    let mut active_flag = true;
    match &event.kind {
        ObservationEventKind::Error { message } => {
            active.last_error = Some(message.clone());
        }
        ObservationEventKind::Stopped { reason, .. } => {
            active_flag = false;
            if let ObservationStopReason::CaptureError(message) = reason {
                active.last_error = Some(message.clone());
            }
        }
        _ => {}
    }
    let stats = active.session.stats().clone();
    send_status(
        reports,
        VisionStatus {
            active: active_flag,
            mode: active.mode,
            backend: Some(active.backend),
            summary: summarize_event(active, &event.kind, &stats),
            stats,
            last_error: active.last_error.clone(),
        },
    );
}

fn summarize_event(
    active: &ActiveSession,
    kind: &ObservationEventKind,
    stats: &ObservationStats,
) -> String {
    match kind {
        ObservationEventKind::Started {
            backend,
            mode,
            monitors,
        } => format!(
            "{} · {} · {} monitor{}",
            backend.label(),
            mode.label(),
            monitors.len(),
            if monitors.len() == 1 { "" } else { "s" }
        ),
        ObservationEventKind::FrameAccepted { .. } => format!(
            "{} · {} · {} captured, {} accepted, {} duplicate · queue {}/{}",
            backend_short(active.backend),
            active.mode.label(),
            stats.frames_captured,
            stats.frames_accepted,
            stats.duplicate_frames,
            stats.queue_frames,
            stats.queue_bytes
        ),
        ObservationEventKind::FrameSkipped { reason, .. } => {
            let skipped = match reason {
                crate::vision::observation::FrameSkipReason::Duplicate { .. } => "duplicate",
                crate::vision::observation::FrameSkipReason::TooLarge { .. } => "too large",
            };
            format!(
                "{} · {} · {} · skipped {} frame",
                backend_short(active.backend),
                active.mode.label(),
                skipped,
                stats.frames_captured
            )
        }
        ObservationEventKind::Error { .. } | ObservationEventKind::Stopped { .. } => kind.summary(),
    }
}

fn backend_short(backend: CaptureBackendKind) -> &'static str {
    match backend {
        CaptureBackendKind::X11 => "X11 capture",
        CaptureBackendKind::WaylandPortal => "ScreenCast",
    }
}

fn send_status(reports: &Sender<VisionStatus>, status: VisionStatus) {
    let _ = reports.send(status);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::geometry::Rect;
    use crate::vision::capture::{CapturedFrame, FramePoll, MonitorInfo};
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct FakeSource {
        monitors: Vec<MonitorInfo>,
        frames: VecDeque<Result<FramePoll, CaptureError>>,
        polls: Arc<AtomicUsize>,
        stopped: Arc<AtomicBool>,
    }

    impl FakeSource {
        fn new(
            frames: VecDeque<Result<FramePoll, CaptureError>>,
            polls: Arc<AtomicUsize>,
            stopped: Arc<AtomicBool>,
        ) -> Self {
            Self {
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
                frames,
                polls,
                stopped,
            }
        }
    }

    impl FrameSource for FakeSource {
        fn backend(&self) -> CaptureBackendKind {
            CaptureBackendKind::X11
        }

        fn monitors(&self) -> Vec<MonitorInfo> {
            self.monitors.clone()
        }

        fn poll_frame(&mut self, _timeout: Duration) -> Result<FramePoll, CaptureError> {
            self.polls.fetch_add(1, Ordering::SeqCst);
            if self.stopped.load(Ordering::SeqCst) {
                return Err(CaptureError::Stopped);
            }
            self.frames.pop_front().unwrap_or(Ok(FramePoll::NoNewFrame))
        }

        fn stop(&mut self) {
            self.stopped.store(true, Ordering::SeqCst);
        }
    }

    fn captured_frame() -> CapturedFrame {
        let mut pixels = Vec::with_capacity(4 * 4 * 4);
        for y in 0..4u8 {
            for x in 0..4u8 {
                pixels.extend_from_slice(&[x * 40, y * 40, 120, 255]);
            }
        }
        CapturedFrame {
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
        }
    }

    fn wait_for_reports(
        service: &mut VisionService,
        timeout: Duration,
        mut predicate: impl FnMut(&[VisionStatus]) -> bool,
    ) -> Vec<VisionStatus> {
        let deadline = Instant::now() + timeout;
        let mut all = Vec::new();
        loop {
            all.extend(service.drain());
            if predicate(&all) || Instant::now() >= deadline {
                return all;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn observation_gate_excludes_idle_listening_and_terminal_states() {
        for state in [
            AgentState::Idle,
            AgentState::Listening,
            AgentState::Interrupted,
            AgentState::Completed,
            AgentState::Error,
        ] {
            assert!(!should_observe(state), "{state:?} must not capture");
        }
        for state in [
            AgentState::Processing,
            AgentState::Observing,
            AgentState::Acting,
            AgentState::Waiting,
        ] {
            assert!(should_observe(state), "{state:?} should observe");
        }
    }

    #[test]
    fn service_does_not_start_capture_until_active_and_stops_when_idle() {
        let polls = Arc::new(AtomicUsize::new(0));
        let starts = Arc::new(AtomicUsize::new(0));
        let connector: Connector = {
            let polls = Arc::clone(&polls);
            let starts = Arc::clone(&starts);
            Arc::new(move |_| {
                starts.fetch_add(1, Ordering::SeqCst);
                let stopped = Arc::new(AtomicBool::new(false));
                Ok(Box::new(FakeSource::new(
                    VecDeque::new(),
                    Arc::clone(&polls),
                    stopped,
                )))
            })
        };
        let mut service = VisionService::with_connector(
            ObservationConfig::for_mode(PreprocessMode::Balanced),
            connector,
        );

        thread::sleep(Duration::from_millis(60));
        assert_eq!(starts.load(Ordering::SeqCst), 0);
        assert_eq!(polls.load(Ordering::SeqCst), 0);
        assert!(service.drain().is_empty());

        service.set_active(true);
        let statuses = wait_for_reports(&mut service, Duration::from_secs(2), |reports| {
            reports.iter().any(|status| status.active) && polls.load(Ordering::SeqCst) >= 1
        });
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        assert!(statuses.iter().any(|status| status.active));
        assert!(
            statuses
                .iter()
                .any(|status| status.summary.contains("Observation")
                    || status.summary.contains("X11"))
        );

        service.set_active(false);
        let stopped = wait_for_reports(&mut service, Duration::from_secs(2), |reports| {
            reports.iter().any(|status| !status.active)
        });
        assert!(stopped.iter().any(|status| !status.active));
        let polls_after_stop = polls.load(Ordering::SeqCst);
        thread::sleep(Duration::from_millis(120));
        assert_eq!(polls.load(Ordering::SeqCst), polls_after_stop);
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        service.shutdown();
    }

    #[test]
    fn active_observation_processes_real_frames() {
        let polls = Arc::new(AtomicUsize::new(0));
        let connector: Connector = {
            let polls = Arc::clone(&polls);
            Arc::new(move |_| {
                let stopped = Arc::new(AtomicBool::new(false));
                let mut frames = VecDeque::new();
                frames.push_back(Ok(FramePoll::Frame(captured_frame())));
                Ok(Box::new(FakeSource::new(
                    frames,
                    Arc::clone(&polls),
                    stopped,
                )))
            })
        };
        let mut service = VisionService::with_connector(
            ObservationConfig::for_mode(PreprocessMode::Balanced),
            connector,
        );
        service.set_active(true);
        let statuses = wait_for_reports(&mut service, Duration::from_secs(3), |reports| {
            reports
                .iter()
                .any(|status| status.stats.frames_accepted >= 1)
        });
        assert!(
            statuses.iter().any(
                |status| status.stats.frames_captured >= 1 && status.stats.frames_accepted >= 1
            ),
            "expected accepted frame status, got {statuses:?}"
        );
        service.set_active(false);
        wait_for_reports(&mut service, Duration::from_secs(2), |reports| {
            reports.iter().any(|status| !status.active)
        });
        service.shutdown();
    }

    #[test]
    fn unavailable_capture_is_reported_without_pretending_frames() {
        let connector: Connector = Arc::new(|_| {
            Err(CaptureError::Unavailable(
                "test capture backend unavailable".to_string(),
            ))
        });
        let mut service = VisionService::with_connector(
            ObservationConfig::for_mode(PreprocessMode::LowResource),
            connector,
        );
        service.set_active(true);
        let statuses = wait_for_reports(&mut service, Duration::from_secs(2), |reports| {
            reports.iter().any(|status| status.last_error.is_some())
        });
        let failed = statuses
            .iter()
            .find(|status| status.last_error.is_some())
            .expect("unavailable status");
        assert!(!failed.active);
        assert!(failed
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("test capture backend unavailable"));
        assert_eq!(failed.stats.frames_captured, 0);
        assert_eq!(failed.stats.frames_accepted, 0);
        service.shutdown();
    }

    #[test]
    fn stop_cancels_a_pending_capture_connection_promptly() {
        let connector: Connector = Arc::new(|cancel| {
            while cancel.wait_timeout(Duration::from_millis(5)) {}
            Err(CaptureError::Stopped)
        });
        let mut service = VisionService::with_connector(
            ObservationConfig::for_mode(PreprocessMode::Balanced),
            connector,
        );
        service.set_active(true);
        thread::sleep(Duration::from_millis(20));
        let started = Instant::now();
        service.set_active(false);
        service.shutdown();
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "shutdown waited on a cancelled connection: {:?}",
            started.elapsed()
        );
    }
}
