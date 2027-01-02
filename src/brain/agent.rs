//! Bounded agent loop: OBSERVE -> REASON -> PLAN -> VALIDATE -> ACT ->
//! OBSERVE -> VERIFY.
//!
//! The loop runs on its own worker thread, talks to the AI provider, waits for
//! real screen observations from the vision worker and executes desktop input
//! only through the central [`ActionExecutor`]. It reports typed events to the
//! engine so the GTK interface never blocks and Stop cancels work promptly.

use std::collections::HashMap;
use std::fmt;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::Duration;

use crate::app::events::{ChatMessage, ScreenAnnotation};
use crate::control::cancellation::CancellationToken;
use crate::control::executor::{ActionExecutor, ExecutionError};
use crate::control::geometry::{Rect, ScreenGeometry};
use crate::control::permissions::PermissionSet;
use crate::control::InputBackend;
use crate::platform::is_wayland_session;
use crate::platform::portal_permissions::{default_store, PortalPermissionStore};
use crate::platform::wayland_input::WaylandPortalInput;
use crate::platform::x11_input::X11Input;
use crate::vision::queue::ProcessedFrame;
use crate::vision::runtime::{ObservationHandle, ObservationView, ObservationWaitError};

use super::memory::SessionMemory;
use super::plan::{
    parse_planner_response, parse_verification_response, planner_response_schema,
    verification_response_schema, AgentAction, PlannedResponse, VerificationResponse,
};
use super::provider::{
    AiProvider, ProviderError, ProviderImage, ProviderMessage, ProviderRequest, ProviderResponse,
};

/// Hard bound on planning/action iterations for one task.
pub const MAX_AGENT_ITERATIONS: usize = 24;
/// Hard bound on consecutive failures before the task stops explicitly.
pub const MAX_CONSECUTIVE_FAILURES: usize = 4;
/// Maximum failed attempts of the same action before it is refused.
pub const MAX_FAILED_ATTEMPTS_PER_ACTION: usize = 2;
/// Maximum time to wait for a fresh screen observation.
pub const OBSERVATION_TIMEOUT: Duration = Duration::from_secs(8);
const CONFIRM_POLL: Duration = Duration::from_millis(25);

/// Outcome of one agent task run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentOutcome {
    Completed,
    Failed,
    Cancelled,
    Declined,
}

/// Typed events sent from the agent worker to the engine thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentEventKind {
    Observing {
        detail: String,
    },
    Acting {
        description: String,
    },
    Confirmation {
        prompt: String,
    },
    Annotate {
        annotations: Vec<ScreenAnnotation>,
        duration_ms: u64,
    },
    Speak {
        text: String,
    },
    Completed {
        summary: String,
        evidence: String,
    },
    Failed {
        message: String,
    },
    Finished {
        outcome: AgentOutcome,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentEvent {
    pub run_id: u64,
    pub kind: AgentEventKind,
}

/// Control decisions sent by the engine back to a waiting agent worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentControl {
    Confirm,
    Reject,
}

/// Factory that connects the real platform input backend and builds the
/// central executor. Tests inject a deterministic mock backend through this
/// same interface.
pub type ExecutorFactory =
    Arc<dyn Fn(ScreenGeometry) -> Result<ActionExecutor, String> + Send + Sync>;

/// Build the default executor backed by the real X11 or Wayland input backend.
pub fn system_executor_factory() -> ExecutorFactory {
    system_executor_factory_with_store(default_store())
}

/// Build the default executor sharing an explicit portal restore-token store
/// with the observation worker.
pub fn system_executor_factory_with_store(store: PortalPermissionStore) -> ExecutorFactory {
    Arc::new(move |geometry| {
        let backend: Box<dyn InputBackend> = if is_wayland_session() {
            Box::new(
                WaylandPortalInput::connect_with_store(store.clone())
                    .map_err(|err| format!("Wayland input backend unavailable: {err}"))?,
            )
        } else {
            Box::new(
                X11Input::connect()
                    .map_err(|err| format!("X11 input backend unavailable: {err}"))?,
            )
        };
        Ok(ActionExecutor::new(backend, geometry, PermissionSet::all()))
    })
}

/// Inputs for one agent worker run.
pub struct AgentRequest {
    pub run_id: u64,
    pub session_id: u64,
    pub task: String,
    pub history: Vec<ChatMessage>,
    pub correction: Option<String>,
    pub provider: Arc<dyn AiProvider>,
    pub observation: ObservationHandle,
    pub cancel: CancellationToken,
    pub executor_factory: ExecutorFactory,
    pub permissions: PermissionSet,
    pub cloud_vision_allowed: bool,
}

enum RunStop {
    Completed { summary: String, evidence: String },
    Failed(String),
    Cancelled,
    Declined,
}

/// Result of a validation/check helper. `Proceed` means the action or plan
/// can continue; `Replan` re-observes and asks the model again within the
/// bounded loop; `Stop` ends the run with a terminal outcome.
enum Check {
    Proceed,
    Replan,
    Stop(RunStop),
}

enum Decision {
    Confirm,
    Reject,
    Cancelled,
}

struct AgentRun<'a> {
    request: &'a AgentRequest,
    control: &'a Receiver<AgentControl>,
    events: &'a Sender<AgentEvent>,
    memory: SessionMemory,
    executor: Option<ActionExecutor>,
    latest_view: Option<ObservationView>,
    needs_observation: bool,
    consecutive_failures: usize,
    failed_attempts: HashMap<String, usize>,
    approved_sensitive_once: Option<String>,
}

/// Run one agent task synchronously on the calling thread. The engine calls
/// this from a dedicated worker thread; tests call it directly.
pub fn run_agent(
    request: AgentRequest,
    control: Receiver<AgentControl>,
    events: &Sender<AgentEvent>,
) -> AgentOutcome {
    let memory = SessionMemory::new(
        request.session_id,
        &request.task,
        &request.history,
        request.correction.as_deref(),
    );
    let mut run = AgentRun {
        request: &request,
        control: &control,
        events,
        memory,
        executor: None,
        latest_view: None,
        needs_observation: false,
        consecutive_failures: 0,
        failed_attempts: HashMap::new(),
        approved_sensitive_once: None,
    };
    let stop = run.execute();
    match stop {
        RunStop::Completed { summary, evidence } => {
            run.emit(AgentEventKind::Completed { summary, evidence });
            run.emit(AgentEventKind::Finished {
                outcome: AgentOutcome::Completed,
            });
            AgentOutcome::Completed
        }
        RunStop::Failed(message) => {
            run.emit(AgentEventKind::Failed { message });
            run.emit(AgentEventKind::Finished {
                outcome: AgentOutcome::Failed,
            });
            AgentOutcome::Failed
        }
        RunStop::Cancelled => {
            run.emit(AgentEventKind::Finished {
                outcome: AgentOutcome::Cancelled,
            });
            AgentOutcome::Cancelled
        }
        RunStop::Declined => {
            run.emit(AgentEventKind::Finished {
                outcome: AgentOutcome::Declined,
            });
            AgentOutcome::Declined
        }
    }
}

impl<'a> AgentRun<'a> {
    fn emit(&self, kind: AgentEventKind) {
        let _ = self.events.send(AgentEvent {
            run_id: self.request.run_id,
            kind,
        });
    }

    fn cancelled(&self) -> bool {
        self.request.cancel.is_cancelled()
    }

    fn wait_for_confirmation(&self) -> Decision {
        loop {
            if self.cancelled() {
                return Decision::Cancelled;
            }
            match self.control.recv_timeout(CONFIRM_POLL) {
                Ok(AgentControl::Confirm) => return Decision::Confirm,
                Ok(AgentControl::Reject) => return Decision::Reject,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return Decision::Cancelled,
            }
        }
    }

    fn capture_observation(&mut self, detail: &str) -> Result<ObservationView, RunStop> {
        if self.cancelled() {
            return Err(RunStop::Cancelled);
        }
        self.emit(AgentEventKind::Observing {
            detail: detail.to_string(),
        });
        let handle = &self.request.observation;
        let before = handle.snapshot();
        let _ = handle.request_capture_now();
        let result = if before.frame.is_none() {
            handle.wait_for_frame(
                before.accepted_sequence,
                OBSERVATION_TIMEOUT,
                &self.request.cancel,
            )
        } else {
            handle.wait_for_capture(
                before.capture_generation,
                OBSERVATION_TIMEOUT,
                &self.request.cancel,
            )
        };
        match result {
            Ok(view) => {
                let Some(frame) = &view.frame else {
                    return Err(RunStop::Failed(
                        "Screen observation completed without a usable frame.".to_string(),
                    ));
                };
                self.memory.record_observation(frame);
                self.latest_view = Some(view.clone());
                if self.executor.is_some() {
                    match self.geometry_from_latest_view() {
                        Ok(geometry) => {
                            if let Some(executor) = &mut self.executor {
                                executor.set_geometry(geometry);
                            }
                        }
                        Err(err) => return Err(RunStop::Failed(err)),
                    }
                }
                self.needs_observation = false;
                Ok(view)
            }
            Err(ObservationWaitError::Cancelled) => Err(RunStop::Cancelled),
            Err(ObservationWaitError::TimedOut) => Err(RunStop::Failed(
                "Timed out waiting for a fresh screen observation.".to_string(),
            )),
            Err(ObservationWaitError::Stopped(reason)) => Err(RunStop::Failed(format!(
                "Screen observation is unavailable: {}",
                reason.unwrap_or_else(|| "capture session stopped".to_string())
            ))),
        }
    }

    fn pending_failure(&mut self, message: String) -> Check {
        self.memory.record_error(message.clone());
        self.consecutive_failures += 1;
        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES {
            Check::Stop(RunStop::Failed(format!(
                "Stopped after {} consecutive failed steps. Last error: {message}",
                self.consecutive_failures
            )))
        } else {
            self.needs_observation = true;
            Check::Replan
        }
    }

    fn execute(&mut self) -> RunStop {
        if self.cancelled() {
            return RunStop::Cancelled;
        }
        // OBSERVE: a task always starts from a real fresh desktop observation.
        if let Err(stop) = self.capture_observation("Inspecting the desktop before acting") {
            return stop;
        }
        self.memory.record_user(self.request.task.clone());

        for _ in 0..MAX_AGENT_ITERATIONS {
            if self.cancelled() {
                return RunStop::Cancelled;
            }
            // OBSERVE: re-observe after actions, failures and confirmations.
            if self.needs_observation {
                if let Err(stop) =
                    self.capture_observation("Observing the result of the previous step")
                {
                    return stop;
                }
            }

            // REASON + PLAN: provider returns a structured thought, plan and
            // the single next action.
            let request = self.build_planner_request();
            let response = match self.call_provider(&request) {
                Ok(response) => response,
                Err(RunStop::Cancelled) => return RunStop::Cancelled,
                Err(RunStop::Failed(message)) => return RunStop::Failed(message),
                Err(other) => return other,
            };
            let planned = match parse_planner_response(&response.text) {
                Ok(planned) => planned,
                Err(err) => match self.pending_failure(err.to_string()) {
                    Check::Replan => continue,
                    Check::Proceed => continue,
                    Check::Stop(stop) => return stop,
                },
            };
            self.apply_plan(&planned);
            let action = planned.action;

            // VALIDATE: typed action and central executor checks.
            match self.validate_action(&action) {
                Check::Proceed => {}
                Check::Replan => continue,
                Check::Stop(stop) => return stop,
            }

            match action {
                AgentAction::ObserveScreen => {
                    if let Err(stop) = self.capture_observation("Capturing an updated screen") {
                        return stop;
                    }
                }
                AgentAction::RequestConfirmation { prompt } => {
                    match self.request_confirmation(&prompt) {
                        Some(stop) => return stop,
                        None => {
                            if let Err(stop) =
                                self.capture_observation("Confirmation received; re-observing")
                            {
                                return stop;
                            }
                        }
                    }
                }
                AgentAction::Annotate {
                    annotations,
                    duration_ms,
                } => {
                    let description = format!("Annotate screen ({} item(s))", annotations.len());
                    self.memory.record_action_started(&description);
                    self.emit(AgentEventKind::Annotate {
                        annotations,
                        duration_ms,
                    });
                    self.memory.record_action_success(&description);
                }
                AgentAction::Speak { text } => {
                    let description = format!("Speak \"{text}\"");
                    self.memory.record_action_started(&description);
                    self.memory.record_assistant(text.clone());
                    self.emit(AgentEventKind::Speak { text });
                    self.memory.record_action_success(&description);
                    self.needs_observation = true;
                }
                AgentAction::CompleteTask { summary, evidence } => {
                    match self.verify_task(&summary, &evidence) {
                        Check::Proceed => continue,
                        Check::Replan => continue,
                        Check::Stop(stop) => return stop,
                    }
                }
                desktop_action => {
                    let Some(desktop) = desktop_action.desktop_action() else {
                        return RunStop::Failed(format!(
                            "Action `{}` has no desktop mapping.",
                            desktop_action.kind()
                        ));
                    };
                    match self.check_retry_limit(&desktop_action) {
                        Check::Proceed => {}
                        Check::Replan => continue,
                        Check::Stop(stop) => return stop,
                    }
                    if let Some(reason) = desktop_action.sensitive_reason() {
                        let signature = desktop_action.signature();
                        if self.approved_sensitive_once.as_deref() != Some(signature.as_str()) {
                            let prompt = format!(
                                "Confirmation required: {reason}. Allow `{desktop_action}`?"
                            );
                            match self.request_confirmation(&prompt) {
                                Some(stop) => return stop,
                                None => {
                                    self.approved_sensitive_once = Some(signature);
                                    if let Err(stop) = self
                                        .capture_observation("Confirmation received; re-observing")
                                    {
                                        return stop;
                                    }
                                }
                            }
                        }
                    }
                    let description = desktop_action.to_string();
                    self.emit(AgentEventKind::Acting {
                        description: description.clone(),
                    });
                    self.memory.record_action_started(&description);
                    let cancel = self.request.cancel.clone();
                    let result = match self.executor.as_mut() {
                        Some(executor) => executor.execute(&desktop, &cancel),
                        None => Err(ExecutionError::Backend(
                            crate::control::InputError::Unavailable(
                                "desktop executor was not initialized".to_string(),
                            ),
                        )),
                    };
                    self.approved_sensitive_once = None;
                    if self.cancelled() {
                        return RunStop::Cancelled;
                    }
                    match result {
                        Ok(()) => {
                            self.memory.record_action_success(&description);
                            self.consecutive_failures = 0;
                            self.failed_attempts.remove(&desktop_action.signature());
                            self.needs_observation = true;
                        }
                        Err(ExecutionError::Cancelled) => return RunStop::Cancelled,
                        Err(err) => {
                            let message = err.to_string();
                            self.memory.record_action_failure(&description, &message);
                            let signature = desktop_action.signature();
                            *self.failed_attempts.entry(signature).or_insert(0) += 1;
                            if matches!(
                                err,
                                ExecutionError::Backend(crate::control::InputError::Unavailable(_))
                            ) {
                                return RunStop::Failed(message);
                            }
                            match self.pending_failure(format!(
                                "Action `{desktop_action}` failed: {message}"
                            )) {
                                Check::Replan => {}
                                Check::Proceed => {}
                                Check::Stop(stop) => return stop,
                            }
                        }
                    }
                }
            }
        }
        RunStop::Failed(format!(
            "Task did not finish within {MAX_AGENT_ITERATIONS} planning steps; stopped to prevent an infinite loop."
        ))
    }

    fn apply_plan(&mut self, planned: &PlannedResponse) {
        self.memory.set_thought(planned.thought.clone());
        if !planned.plan.is_empty() {
            self.memory.set_plan(planned.plan.clone());
        }
    }

    fn validate_action(&mut self, action: &AgentAction) -> Check {
        if let Err(err) = action.validate() {
            return self.pending_failure(format!("Invalid action: {err}"));
        }
        if let AgentAction::Annotate { annotations, .. } = action {
            if let Err(err) = self.validate_annotation_geometry(annotations) {
                return self.pending_failure(err);
            }
        }
        let Some(desktop) = action.desktop_action() else {
            return Check::Proceed;
        };
        if self.executor.is_none() {
            let geometry = match self.geometry_from_latest_view() {
                Ok(geometry) => geometry,
                Err(err) => return self.pending_failure(err),
            };
            match (self.request.executor_factory)(geometry) {
                Ok(executor) => self.executor = Some(executor),
                Err(err) => {
                    return Check::Stop(RunStop::Failed(format!(
                        "Desktop input backend unavailable: {err}"
                    )))
                }
            }
        }
        if let Some(executor) = self.executor.as_mut() {
            executor.set_permissions(self.request.permissions);
        }
        let cancel = self.request.cancel.clone();
        let validation = match self.executor.as_ref() {
            Some(executor) => executor.validate(&desktop, &cancel),
            None => Err(ExecutionError::Backend(
                crate::control::InputError::Unavailable(
                    "desktop executor was not initialized".to_string(),
                ),
            )),
        };
        match validation {
            Ok(()) => Check::Proceed,
            Err(ExecutionError::Cancelled) => Check::Stop(RunStop::Cancelled),
            Err(err) => {
                let message = format!("Action `{action}` failed validation: {err}");
                self.memory.record_error(message.clone());
                *self.failed_attempts.entry(action.signature()).or_insert(0) += 1;
                self.pending_failure(message)
            }
        }
    }

    fn check_retry_limit(&mut self, action: &AgentAction) -> Check {
        let signature = action.signature();
        let failures = *self.failed_attempts.get(&signature).unwrap_or(&0);
        if failures < MAX_FAILED_ATTEMPTS_PER_ACTION {
            return Check::Proceed;
        }
        let message = format!(
            "Refusing to repeat failed action `{action}` after {failures} failed attempts (retry limit)."
        );
        self.pending_failure(message)
    }

    fn request_confirmation(&mut self, prompt: &str) -> Option<RunStop> {
        self.memory.set_pending_confirmation(prompt);
        self.emit(AgentEventKind::Confirmation {
            prompt: prompt.to_string(),
        });
        match self.wait_for_confirmation() {
            Decision::Confirm => {
                self.memory.clear_pending_confirmation();
                None
            }
            Decision::Reject => Some(RunStop::Declined),
            Decision::Cancelled => Some(RunStop::Cancelled),
        }
    }

    fn validate_annotation_geometry(&self, annotations: &[ScreenAnnotation]) -> Result<(), String> {
        let geometry = self.geometry_from_latest_view()?;
        for annotation in annotations {
            match annotation {
                ScreenAnnotation::Circle { x, y, .. }
                | ScreenAnnotation::Click { x, y, .. }
                | ScreenAnnotation::Label { x, y, .. } => {
                    geometry
                        .validate(crate::control::geometry::Point { x: *x, y: *y })
                        .map_err(|err| format!("annotation is outside the desktop: {err}"))?;
                }
                ScreenAnnotation::Arrow {
                    from_x,
                    from_y,
                    to_x,
                    to_y,
                    ..
                } => {
                    for (x, y) in [(*from_x, *from_y), (*to_x, *to_y)] {
                        geometry
                            .validate(crate::control::geometry::Point { x, y })
                            .map_err(|err| format!("annotation is outside the desktop: {err}"))?;
                    }
                }
                ScreenAnnotation::Region {
                    x,
                    y,
                    width,
                    height,
                    ..
                } => {
                    let right = i64::from(*x) + i64::from(*width) - 1;
                    let bottom = i64::from(*y) + i64::from(*height) - 1;
                    let right = i32::try_from(right)
                        .map_err(|_| "annotation region is outside the desktop".to_string())?;
                    let bottom = i32::try_from(bottom)
                        .map_err(|_| "annotation region is outside the desktop".to_string())?;
                    for point in [
                        crate::control::geometry::Point { x: *x, y: *y },
                        crate::control::geometry::Point {
                            x: right,
                            y: bottom,
                        },
                    ] {
                        geometry.validate(point).map_err(|err| {
                            format!("annotation region is outside the desktop: {err}")
                        })?;
                    }
                }
            }
        }
        Ok(())
    }

    fn geometry_from_latest_view(&self) -> Result<ScreenGeometry, String> {
        let view = self.latest_view.as_ref().ok_or_else(|| {
            "No screen observation is available for coordinate mapping.".to_string()
        })?;
        let monitors = &view.monitors;
        if monitors.is_empty() {
            return Err("The capture backend reported no monitors.".to_string());
        }
        let rects: Vec<Rect> = monitors.iter().map(|monitor| monitor.rect).collect();
        let primary = monitors
            .iter()
            .position(|monitor| monitor.primary)
            .unwrap_or(0);
        ScreenGeometry::new(rects, primary)
            .map_err(|err| format!("Invalid monitor geometry: {err}"))
    }

    fn build_planner_request(&self) -> ProviderRequest {
        let system = planner_system_prompt();
        let context = self.memory.build_context();
        let mut user_text = format!(
            "{context}\nChoose exactly ONE next action toward the user's task. Respond with one JSON object only."
        );
        let mut images = Vec::new();
        if let Some(frame) = self.latest_frame() {
            let metadata = &frame.frame.metadata;
            user_text.push_str(&format!(
                "\nFresh screenshot attached: frame #{} ({}x{} pixels) covers desktop rect x={}, y={}, width={}, height={}. Use absolute desktop pixel coordinates for pointer actions.",
                frame.id(),
                frame.frame.width,
                frame.frame.height,
                metadata.desktop_rect.x,
                metadata.desktop_rect.y,
                metadata.desktop_rect.width,
                metadata.desktop_rect.height
            ));
            if self.request.provider.supports_vision()
                && (!self.request.provider.is_cloud() || self.request.cloud_vision_allowed)
            {
                images.push(ProviderImage::new(
                    frame.encoded.mime_type(),
                    frame.encoded.bytes.clone(),
                ));
            } else if self.request.provider.supports_vision() {
                user_text.push_str(
                    "\nCloud screenshot transmission is disabled in privacy settings; explain that you cannot view the screen until the user enables cloud screenshots.",
                );
            } else {
                user_text.push_str(
                    "\nThe configured provider cannot receive images; explain that vision verification is unavailable instead of pretending to see the screen.",
                );
            }
        }
        ProviderRequest {
            system,
            messages: vec![ProviderMessage::user(user_text).with_images(images)],
            response_schema: Some(planner_response_schema()),
        }
    }

    fn build_verification_request(&self, summary: &str, evidence: &str) -> ProviderRequest {
        let system = verifier_system_prompt();
        let context = self.memory.build_context();
        let mut user_text = format!(
            "User task:\n{}\n\nProposed completion summary: {summary}\nProposed evidence: {evidence}\n\nSession context:\n{context}\nVerify independently from the attached FRESH screenshot whether the task is really complete. Respond with JSON only.",
            self.request.task
        );
        let mut images = Vec::new();
        if let Some(frame) = self.latest_frame() {
            user_text.push_str(&format!(
                "\nFresh verification screenshot: frame #{} ({}x{}) covers desktop rect x={}, y={}, width={}, height={}.",
                frame.id(),
                frame.frame.width,
                frame.frame.height,
                frame.frame.metadata.desktop_rect.x,
                frame.frame.metadata.desktop_rect.y,
                frame.frame.metadata.desktop_rect.width,
                frame.frame.metadata.desktop_rect.height
            ));
            if self.request.provider.supports_vision()
                && (!self.request.provider.is_cloud() || self.request.cloud_vision_allowed)
            {
                images.push(ProviderImage::new(
                    frame.encoded.mime_type(),
                    frame.encoded.bytes.clone(),
                ));
            }
        }
        ProviderRequest {
            system,
            messages: vec![ProviderMessage::user(user_text).with_images(images)],
            response_schema: Some(verification_response_schema()),
        }
    }

    fn latest_frame(&self) -> Option<Arc<ProcessedFrame>> {
        self.latest_view
            .as_ref()
            .and_then(|view| view.frame.as_ref().cloned())
    }

    fn call_provider(&mut self, request: &ProviderRequest) -> Result<ProviderResponse, RunStop> {
        if self.cancelled() {
            return Err(RunStop::Cancelled);
        }
        match self
            .request
            .provider
            .generate(request, &self.request.cancel)
        {
            Ok(response) => Ok(response),
            Err(ProviderError::Cancelled) => Err(RunStop::Cancelled),
            Err(err) => Err(RunStop::Failed(err.to_string())),
        }
    }

    fn verify_task(&mut self, summary: &str, evidence: &str) -> Check {
        if self.cancelled() {
            return Check::Stop(RunStop::Cancelled);
        }
        if !self.request.provider.supports_vision() {
            return Check::Stop(RunStop::Failed(
                "The configured AI provider cannot receive screenshots; visual verification is required before reporting completion."
                    .to_string(),
            ));
        }
        if self.request.provider.is_cloud() && !self.request.cloud_vision_allowed {
            return Check::Stop(RunStop::Failed(
                "Cloud screenshot transmission is disabled in privacy settings; enable it or use a local provider so completion can be visually verified."
                    .to_string(),
            ));
        }
        // OBSERVE + VERIFY: always capture a fresh frame after the last action.
        if let Err(stop) = self.capture_observation("Capturing a fresh screen for verification") {
            return Check::Stop(stop);
        }
        self.emit(AgentEventKind::Observing {
            detail: "Verifying the result on screen".to_string(),
        });
        let request = self.build_verification_request(summary, evidence);
        let response = match self.call_provider(&request) {
            Ok(response) => response,
            Err(stop) => return Check::Stop(stop),
        };
        let verification: VerificationResponse = match parse_verification_response(&response.text) {
            Ok(verification) => verification,
            Err(err) => return self.pending_failure(err.to_string()),
        };
        if verification.verified {
            self.memory
                .set_verified(verification.summary.clone(), verification.evidence.clone());
            Check::Stop(RunStop::Completed {
                summary: verification.summary,
                evidence: verification.evidence,
            })
        } else {
            let reason = if verification.evidence.is_empty() {
                verification.summary.clone()
            } else {
                format!("{} — {}", verification.summary, verification.evidence)
            };
            self.memory.set_verification_failed(reason.clone());
            self.pending_failure(format!("Verification failed: {reason}"))
        }
    }
}

fn planner_system_prompt() -> String {
    format!(
        "You are ENAM, a careful desktop automation agent on Linux. You receive a fresh screenshot and a bounded session context. Follow OBSERVE -> REASON -> PLAN -> VALIDATE -> ACT -> OBSERVE -> VERIFY.\n\
Respond with exactly one JSON object matching the required schema. Never output shell commands; only use the structured actions.\n\
Actions: observe_screen; move_mouse(x,y); click(x,y,button left|middle|right); double_click(x,y); right_click(x,y); scroll(delta_x,delta_y in wheel steps); type_text(text); press_key(key plus optional modifiers ctrl|alt|shift|super); wait(milliseconds); request_confirmation(prompt); annotate(annotations array of circle/arrow/region/label/click with absolute coordinates and optional label, duration_ms); speak(text); complete_task(summary,evidence).\n\
Use absolute desktop pixel coordinates within the monitor rectangles. Prefer one deliberate action at a time, then observe its result. You may use press_key with super, type_text and press_key Enter to launch an application when needed. For sensitive or irreversible operations such as permanent deletion, sending messages/emails, publishing, financial actions or system changes, use request_confirmation before acting.\n\
Only call complete_task when the screenshot clearly shows the task is done; a separate verifier will inspect a fresh screenshot. If an action failed, read the error, observe again and choose a different safe approach instead of repeating the same failing action.\n\
Schema: {}",
        planner_response_schema()
    )
}

fn verifier_system_prompt() -> String {
    format!(
        "You are an independent visual verifier for a desktop automation agent. Inspect the FRESH screenshot and decide whether the user's task is genuinely complete. Do not trust the agent's claim alone: verified=true requires clear visible evidence in the screenshot. If the result is partial, uncertain or not visible, return verified=false with what is missing. Respond with exactly one JSON object matching the schema.\nSchema: {}",
        verification_response_schema()
    )
}

impl fmt::Display for AgentOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Completed => write!(f, "completed"),
            Self::Failed => write!(f, "failed"),
            Self::Cancelled => write!(f, "cancelled"),
            Self::Declined => write!(f, "declined"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::action::DesktopAction;
    use crate::control::backend::{InputCapabilities, InputError};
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
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::sync::Mutex;
    use std::thread;
    use std::time::Instant;

    struct MockProvider {
        responses: Mutex<VecDeque<Result<ProviderResponse, ProviderError>>>,
        requests: Mutex<Vec<ProviderRequest>>,
        vision: bool,
        cloud: bool,
    }

    impl MockProvider {
        fn new(responses: Vec<Result<ProviderResponse, ProviderError>>, vision: bool) -> Arc<Self> {
            Self::build(responses, vision, false)
        }

        fn cloud(
            responses: Vec<Result<ProviderResponse, ProviderError>>,
            vision: bool,
        ) -> Arc<Self> {
            Self::build(responses, vision, true)
        }

        fn build(
            responses: Vec<Result<ProviderResponse, ProviderError>>,
            vision: bool,
            cloud: bool,
        ) -> Arc<Self> {
            Arc::new(Self {
                responses: Mutex::new(responses.into()),
                requests: Mutex::new(Vec::new()),
                vision,
                cloud,
            })
        }

        fn requests(&self) -> Vec<ProviderRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl AiProvider for MockProvider {
        fn status(&self) -> crate::app::events::ProviderStatus {
            crate::app::events::ProviderStatus {
                available: true,
                label: "mock provider".to_string(),
            }
        }

        fn supports_vision(&self) -> bool {
            self.vision
        }

        fn is_cloud(&self) -> bool {
            self.cloud
        }

        fn generate(
            &self,
            request: &ProviderRequest,
            cancel: &CancellationToken,
        ) -> Result<ProviderResponse, ProviderError> {
            if cancel.is_cancelled() {
                return Err(ProviderError::Cancelled);
            }
            self.requests.lock().unwrap().push(request.clone());
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| {
                    Err(ProviderError::InvalidResponse(
                        "no scripted response".into(),
                    ))
                })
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

    struct BlockingProvider;

    impl AiProvider for BlockingProvider {
        fn status(&self) -> crate::app::events::ProviderStatus {
            crate::app::events::ProviderStatus {
                available: true,
                label: "blocking provider".to_string(),
            }
        }

        fn supports_vision(&self) -> bool {
            true
        }

        fn generate(
            &self,
            _request: &ProviderRequest,
            cancel: &CancellationToken,
        ) -> Result<ProviderResponse, ProviderError> {
            while !cancel.is_cancelled() {
                thread::sleep(Duration::from_millis(5));
            }
            Err(ProviderError::Cancelled)
        }

        fn generate_stream(
            &self,
            request: &ProviderRequest,
            cancel: &CancellationToken,
            _on_delta: &mut dyn FnMut(&str),
        ) -> Result<ProviderResponse, ProviderError> {
            self.generate(request, cancel)
        }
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

    fn test_observation() -> (VisionService, ObservationHandle) {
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
        let mut service = VisionService::with_connector(
            ObservationConfig::for_mode(PreprocessMode::Balanced),
            connector,
        );
        let handle = service.observation_handle();
        service.set_active(true);
        (service, handle)
    }

    #[derive(Clone)]
    struct RecordingBackend {
        performed: Arc<Mutex<Vec<String>>>,
        attempts: Arc<Mutex<Vec<String>>>,
        fail_on: Option<&'static str>,
    }

    impl InputBackend for RecordingBackend {
        fn capabilities(&self) -> InputCapabilities {
            InputCapabilities {
                pointer: true,
                pointer_absolute: true,
                keyboard: true,
                text_entry: true,
                horizontal_scroll: true,
                description: "recording test backend".to_string(),
            }
        }

        fn perform(
            &mut self,
            action: &DesktopAction,
            cancel: &CancellationToken,
        ) -> Result<(), InputError> {
            cancel.check()?;
            self.attempts
                .lock()
                .unwrap()
                .push(action.kind().to_string());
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

    struct Harness {
        performed: Arc<Mutex<Vec<String>>>,
        attempts: Arc<Mutex<Vec<String>>>,
    }

    fn executor_factory(fail_on: Option<&'static str>) -> (ExecutorFactory, Harness) {
        let performed = Arc::new(Mutex::new(Vec::new()));
        let attempts = Arc::new(Mutex::new(Vec::new()));
        let backend = RecordingBackend {
            performed: Arc::clone(&performed),
            attempts: Arc::clone(&attempts),
            fail_on,
        };
        let factory: ExecutorFactory = Arc::new(move |geometry| {
            Ok(ActionExecutor::new(
                Box::new(backend.clone()),
                geometry,
                PermissionSet::all(),
            ))
        });
        (
            factory,
            Harness {
                performed,
                attempts,
            },
        )
    }

    fn response(value: Value) -> Result<ProviderResponse, ProviderError> {
        Ok(ProviderResponse {
            text: value.to_string(),
            model: "mock".to_string(),
            prompt_tokens: None,
            completion_tokens: None,
        })
    }

    fn planner_action(action: Value) -> Result<ProviderResponse, ProviderError> {
        response(json!({
            "thought": "next step",
            "plan": ["do the next step"],
            "action": action
        }))
    }

    fn verification(
        verified: bool,
        summary: &str,
        evidence: &str,
    ) -> Result<ProviderResponse, ProviderError> {
        response(json!({
            "verified": verified,
            "summary": summary,
            "evidence": evidence
        }))
    }

    fn make_request(
        task: &str,
        provider: Arc<dyn AiProvider>,
        observation: ObservationHandle,
        factory: ExecutorFactory,
        cancel: CancellationToken,
    ) -> AgentRequest {
        AgentRequest {
            run_id: 7,
            session_id: 1,
            task: task.to_string(),
            history: Vec::new(),
            correction: None,
            provider,
            observation,
            cancel,
            executor_factory: factory,
            permissions: PermissionSet::all(),
            cloud_vision_allowed: true,
        }
    }

    fn collect_until_confirmation(rx: &Receiver<AgentEvent>, timeout: Duration) -> Vec<AgentEvent> {
        let deadline = Instant::now() + timeout;
        let mut seen = Vec::new();
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(remaining.max(Duration::from_millis(1))) {
                Ok(event) => {
                    let confirmed = matches!(event.kind, AgentEventKind::Confirmation { .. });
                    seen.push(event);
                    if confirmed {
                        return seen;
                    }
                }
                Err(_) => panic!("timed out waiting for confirmation; seen {seen:?}"),
            }
        }
    }

    #[test]
    fn runs_structured_action_then_fresh_observation_and_verification() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            vec![
                planner_action(json!({"type": "click", "x": 10, "y": 10, "button": "left"})),
                planner_action(json!({
                    "type": "complete_task",
                    "summary": "Clicked the button",
                    "evidence": "Button pressed on screen"
                })),
                verification(true, "Button was clicked", "Visible pressed state"),
            ],
            true,
        );
        let (factory, harness) = executor_factory(None);
        let (tx, rx) = mpsc::channel();
        let control = mpsc::channel();
        let request = make_request(
            "Click the button",
            provider.clone(),
            observation,
            factory,
            CancellationToken::new(),
        );

        let outcome = run_agent(request, control.1, &tx);
        let events: Vec<AgentEvent> = rx.try_iter().collect();
        vision.shutdown();

        assert_eq!(outcome, AgentOutcome::Completed);
        assert_eq!(*harness.performed.lock().unwrap(), vec!["pointer_click"]);
        assert!(events
            .iter()
            .any(|event| matches!(event.kind, AgentEventKind::Acting { .. })));
        assert!(events
            .iter()
            .any(|event| matches!(event.kind, AgentEventKind::Completed { ref summary, .. } if summary == "Button was clicked")));
        assert!(events.iter().any(|event| matches!(
            event.kind,
            AgentEventKind::Finished {
                outcome: AgentOutcome::Completed
            }
        )));
        let requests = provider.requests();
        assert_eq!(requests.len(), 3);
        for request in &requests {
            assert!(request.response_schema.is_some());
            assert_eq!(request.messages[0].images.len(), 1);
        }
        assert!(requests[0].messages[0]
            .text
            .contains("Initial user request: Click the button"));
        assert!(requests[1].messages[0]
            .text
            .contains("Last action result: succeeded: Click left at (10, 10)"));
        assert!(requests[2].system.contains("independent visual verifier"));
    }

    #[test]
    fn sensitive_action_waits_for_explicit_confirmation_and_executes_after_confirm() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            vec![
                planner_action(json!({"type": "type_text", "text": "sudo rm -rf /tmp/x"})),
                planner_action(json!({
                    "type": "complete_task",
                    "summary": "Command typed",
                    "evidence": "Text visible"
                })),
                verification(true, "Command typed", "Text visible in terminal"),
            ],
            true,
        );
        let (factory, harness) = executor_factory(None);
        let (tx, rx) = mpsc::channel();
        let (control_tx, control_rx) = mpsc::channel();
        let cancel = CancellationToken::new();
        let request = make_request("Type a command", provider, observation, factory, cancel);
        let handle = thread::spawn(move || run_agent(request, control_rx, &tx));

        let mut events = collect_until_confirmation(&rx, Duration::from_secs(2));
        assert!(harness.performed.lock().unwrap().is_empty());
        assert!(events.iter().any(|event| matches!(
            &event.kind,
            AgentEventKind::Confirmation { prompt } if prompt.contains("sensitive")
        )));

        control_tx.send(AgentControl::Confirm).unwrap();
        let outcome = handle.join().unwrap();
        events.extend(rx.try_iter());
        vision.shutdown();

        assert_eq!(outcome, AgentOutcome::Completed);
        assert_eq!(*harness.performed.lock().unwrap(), vec!["type_text"]);
        assert!(events.iter().any(|event| matches!(
            event.kind,
            AgentEventKind::Finished {
                outcome: AgentOutcome::Completed
            }
        )));
    }

    #[test]
    fn sensitive_actions_are_never_remembered_and_confirm_each_time() {
        let (mut vision, observation) = test_observation();
        let sensitive = json!({"type": "type_text", "text": "sudo rm -rf /tmp/x"});
        let provider = MockProvider::new(
            vec![
                planner_action(sensitive.clone()),
                planner_action(sensitive),
                planner_action(json!({
                    "type": "complete_task",
                    "summary": "Command typed twice",
                    "evidence": "Both commands visible"
                })),
                verification(true, "Commands typed twice", "Both visible in terminal"),
            ],
            true,
        );
        let (factory, harness) = executor_factory(None);
        let (tx, rx) = mpsc::channel();
        let (control_tx, control_rx) = mpsc::channel();
        let request = make_request(
            "Type two commands",
            provider,
            observation,
            factory,
            CancellationToken::new(),
        );
        let handle = thread::spawn(move || run_agent(request, control_rx, &tx));

        let mut events = collect_until_confirmation(&rx, Duration::from_secs(2));
        assert!(harness.performed.lock().unwrap().is_empty());
        control_tx.send(AgentControl::Confirm).unwrap();

        events.extend(collect_until_confirmation(&rx, Duration::from_secs(2)));
        assert_eq!(*harness.performed.lock().unwrap(), vec!["type_text"]);
        let confirmations = events
            .iter()
            .filter(|event| matches!(event.kind, AgentEventKind::Confirmation { .. }))
            .count();
        assert_eq!(
            confirmations, 2,
            "each sensitive action needs its own confirmation"
        );
        control_tx.send(AgentControl::Confirm).unwrap();

        let outcome = handle.join().unwrap();
        events.extend(rx.try_iter());
        vision.shutdown();
        assert_eq!(outcome, AgentOutcome::Completed);
        assert_eq!(
            *harness.performed.lock().unwrap(),
            vec!["type_text", "type_text"]
        );
    }

    #[test]
    fn rejected_confirmation_declines_without_executing_input() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            vec![planner_action(
                json!({"type": "type_text", "text": "sudo rm -rf /tmp/x"}),
            )],
            true,
        );
        let (factory, harness) = executor_factory(None);
        let (tx, rx) = mpsc::channel();
        let (control_tx, control_rx) = mpsc::channel();
        let request = make_request(
            "Delete files",
            provider,
            observation,
            factory,
            CancellationToken::new(),
        );
        let handle = thread::spawn(move || run_agent(request, control_rx, &tx));

        let mut events = collect_until_confirmation(&rx, Duration::from_secs(2));
        control_tx.send(AgentControl::Reject).unwrap();
        let outcome = handle.join().unwrap();
        events.extend(rx.try_iter());
        vision.shutdown();

        assert_eq!(outcome, AgentOutcome::Declined);
        assert!(harness.performed.lock().unwrap().is_empty());
        assert!(harness.attempts.lock().unwrap().is_empty());
        assert!(events.iter().any(|event| matches!(
            event.kind,
            AgentEventKind::Finished {
                outcome: AgentOutcome::Declined
            }
        )));
    }

    #[test]
    fn retry_limit_bounds_repeated_failing_action_and_prevents_loops() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            (0..10)
                .map(|_| planner_action(json!({"type": "type_text", "text": "hello"})))
                .collect(),
            true,
        );
        let (factory, harness) = executor_factory(Some("type_text"));
        let (tx, rx) = mpsc::channel();
        let control = mpsc::channel();
        let request = make_request(
            "Type hello",
            provider.clone(),
            observation,
            factory,
            CancellationToken::new(),
        );
        let outcome = run_agent(request, control.1, &tx);
        let events: Vec<AgentEvent> = rx.try_iter().collect();
        vision.shutdown();

        assert_eq!(outcome, AgentOutcome::Failed);
        assert_eq!(
            *harness.attempts.lock().unwrap(),
            vec!["type_text", "type_text"]
        );
        assert!(harness.performed.lock().unwrap().is_empty());
        let requests = provider.requests();
        assert_eq!(requests.len(), MAX_CONSECUTIVE_FAILURES);
        assert!(requests.last().unwrap().messages[0]
            .text
            .contains("Refusing to repeat failed action"));
        assert!(events.iter().any(|event| matches!(
            event.kind,
            AgentEventKind::Failed { ref message } if message.contains("consecutive failed steps")
        )));
        assert!(events.iter().any(|event| matches!(
            event.kind,
            AgentEventKind::Finished {
                outcome: AgentOutcome::Failed
            }
        )));
    }

    #[test]
    fn invalid_model_responses_stop_after_bounded_failures() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            (0..10)
                .map(|_| {
                    Ok(ProviderResponse {
                        text: "not valid json".to_string(),
                        model: "mock".to_string(),
                        prompt_tokens: None,
                        completion_tokens: None,
                    })
                })
                .collect(),
            true,
        );
        let (factory, harness) = executor_factory(None);
        let (tx, rx) = mpsc::channel();
        let control = mpsc::channel();
        let request = make_request(
            "Do something",
            provider.clone(),
            observation,
            factory,
            CancellationToken::new(),
        );
        let outcome = run_agent(request, control.1, &tx);
        let events: Vec<AgentEvent> = rx.try_iter().collect();
        vision.shutdown();

        assert_eq!(outcome, AgentOutcome::Failed);
        assert_eq!(provider.requests().len(), MAX_CONSECUTIVE_FAILURES);
        assert!(harness.performed.lock().unwrap().is_empty());
        assert!(events.iter().any(|event| matches!(
            event.kind,
            AgentEventKind::Failed { ref message } if message.contains("not valid JSON")
        )));
    }

    #[test]
    fn verification_failure_replans_and_requires_fresh_verified_completion() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            vec![
                planner_action(json!({
                    "type": "complete_task",
                    "summary": "Done",
                    "evidence": "Claimed"
                })),
                verification(false, "Not done yet", "Missing result on screen"),
                planner_action(json!({
                    "type": "complete_task",
                    "summary": "Done",
                    "evidence": "Now visible"
                })),
                verification(true, "Done", "Visible on screen"),
            ],
            true,
        );
        let (factory, _) = executor_factory(None);
        let (tx, rx) = mpsc::channel();
        let control = mpsc::channel();
        let request = make_request(
            "Finish the task",
            provider.clone(),
            observation,
            factory,
            CancellationToken::new(),
        );
        let outcome = run_agent(request, control.1, &tx);
        let events: Vec<AgentEvent> = rx.try_iter().collect();
        vision.shutdown();

        assert_eq!(outcome, AgentOutcome::Completed);
        let requests = provider.requests();
        assert_eq!(requests.len(), 4);
        assert!(requests[2].messages[0]
            .text
            .contains("Verification failed: Not done yet"));
        assert!(events.iter().any(|event| matches!(
            event.kind,
            AgentEventKind::Finished {
                outcome: AgentOutcome::Completed
            }
        )));
    }

    #[test]
    fn provider_without_vision_cannot_claim_verified_completion() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            vec![planner_action(json!({
                "type": "complete_task",
                "summary": "Done",
                "evidence": "Trust me"
            }))],
            false,
        );
        let (factory, harness) = executor_factory(None);
        let (tx, _rx) = mpsc::channel();
        let control = mpsc::channel();
        let request = make_request(
            "Finish something",
            provider.clone(),
            observation,
            factory,
            CancellationToken::new(),
        );
        let outcome = run_agent(request, control.1, &tx);
        vision.shutdown();

        assert_eq!(outcome, AgentOutcome::Failed);
        assert_eq!(provider.requests().len(), 1);
        assert!(provider.requests()[0].messages[0].images.is_empty());
        assert!(provider.requests()[0].messages[0]
            .text
            .contains("cannot receive images"));
        assert!(harness.performed.lock().unwrap().is_empty());
    }

    #[test]
    fn request_confirmation_action_waits_for_user_without_side_effects() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            vec![
                planner_action(json!({
                    "type": "request_confirmation",
                    "prompt": "May I continue with the next step?"
                })),
                planner_action(json!({
                    "type": "complete_task",
                    "summary": "Confirmed",
                    "evidence": "User confirmed"
                })),
                verification(true, "Confirmed", "Visible result"),
            ],
            true,
        );
        let (factory, harness) = executor_factory(None);
        let (tx, rx) = mpsc::channel();
        let (control_tx, control_rx) = mpsc::channel();
        let request = make_request(
            "Ask first",
            provider,
            observation,
            factory,
            CancellationToken::new(),
        );
        let handle = thread::spawn(move || run_agent(request, control_rx, &tx));

        let events = collect_until_confirmation(&rx, Duration::from_secs(2));
        assert!(events.iter().any(|event| matches!(
            &event.kind,
            AgentEventKind::Confirmation { prompt }
                if prompt.contains("May I continue")
        )));
        assert!(harness.attempts.lock().unwrap().is_empty());
        control_tx.send(AgentControl::Confirm).unwrap();
        let outcome = handle.join().unwrap();
        vision.shutdown();

        assert_eq!(outcome, AgentOutcome::Completed);
        assert!(harness.performed.lock().unwrap().is_empty());
    }

    #[test]
    fn cancellation_interrupts_confirmation_prompt_promptly() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            vec![planner_action(
                json!({"type": "type_text", "text": "sudo rm -rf /tmp/x"}),
            )],
            true,
        );
        let (factory, harness) = executor_factory(None);
        let (tx, rx) = mpsc::channel();
        let (control_tx, control_rx) = mpsc::channel();
        let cancel = CancellationToken::new();
        let request = make_request(
            "Delete files",
            provider,
            observation,
            factory,
            cancel.clone(),
        );
        let handle = thread::spawn(move || run_agent(request, control_rx, &tx));

        let _events = collect_until_confirmation(&rx, Duration::from_secs(2));
        let started = Instant::now();
        cancel.cancel();
        let outcome = handle.join().unwrap();
        drop(control_tx);
        vision.shutdown();

        assert_eq!(outcome, AgentOutcome::Cancelled);
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(harness.performed.lock().unwrap().is_empty());
    }

    #[test]
    fn cancellation_interrupts_provider_request_promptly() {
        let (mut vision, observation) = test_observation();
        let provider: Arc<dyn AiProvider> = Arc::new(BlockingProvider);
        let (factory, _) = executor_factory(None);
        let (tx, rx) = mpsc::channel();
        let control = mpsc::channel();
        let cancel = CancellationToken::new();
        let request = make_request(
            "Wait forever",
            provider,
            observation,
            factory,
            cancel.clone(),
        );
        let handle = thread::spawn(move || run_agent(request, control.1, &tx));

        let deadline = Instant::now() + Duration::from_secs(2);
        while rx.try_recv().is_err() {
            assert!(Instant::now() < deadline, "no observation event");
            thread::sleep(Duration::from_millis(5));
        }
        thread::sleep(Duration::from_millis(20));
        let started = Instant::now();
        cancel.cancel();
        let outcome = handle.join().unwrap();
        vision.shutdown();
        assert_eq!(outcome, AgentOutcome::Cancelled);
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    struct BlockingBackend {
        started: Arc<AtomicBool>,
    }

    impl InputBackend for BlockingBackend {
        fn capabilities(&self) -> InputCapabilities {
            InputCapabilities {
                pointer: true,
                pointer_absolute: true,
                keyboard: true,
                text_entry: true,
                horizontal_scroll: true,
                description: "blocking test backend".to_string(),
            }
        }

        fn perform(
            &mut self,
            _action: &DesktopAction,
            cancel: &CancellationToken,
        ) -> Result<(), InputError> {
            self.started.store(true, Ordering::SeqCst);
            while !cancel.is_cancelled() {
                thread::sleep(Duration::from_millis(5));
            }
            Err(InputError::Cancelled)
        }
    }

    #[test]
    fn cancellation_interrupts_action_execution_promptly() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            vec![planner_action(json!({
                "type": "click",
                "x": 10,
                "y": 10,
                "button": "left"
            }))],
            true,
        );
        let started = Arc::new(AtomicBool::new(false));
        let backend_started = Arc::clone(&started);
        let factory: ExecutorFactory = Arc::new(move |geometry| {
            Ok(ActionExecutor::new(
                Box::new(BlockingBackend {
                    started: Arc::clone(&backend_started),
                }),
                geometry,
                PermissionSet::all(),
            ))
        });
        let (tx, _rx) = mpsc::channel();
        let control = mpsc::channel();
        let cancel = CancellationToken::new();
        let request = make_request(
            "Click the button",
            provider,
            observation,
            factory,
            cancel.clone(),
        );
        let handle = thread::spawn(move || run_agent(request, control.1, &tx));

        let deadline = Instant::now() + Duration::from_secs(2);
        while !started.load(Ordering::SeqCst) {
            assert!(Instant::now() < deadline, "action never started");
            thread::sleep(Duration::from_millis(5));
        }
        let stopped_at = Instant::now();
        cancel.cancel();
        let outcome = handle.join().unwrap();
        vision.shutdown();
        assert_eq!(outcome, AgentOutcome::Cancelled);
        assert!(stopped_at.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn request_permissions_are_enforced_before_any_action_runs() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::new(
            vec![
                planner_action(json!({"type": "type_text", "text": "blocked"})),
                planner_action(json!({"type": "type_text", "text": "blocked"})),
                planner_action(json!({"type": "type_text", "text": "blocked"})),
                planner_action(json!({"type": "type_text", "text": "blocked"})),
            ],
            true,
        );
        let (factory, harness) = executor_factory(None);
        let (tx, rx) = mpsc::channel();
        let control = mpsc::channel();
        let mut request = make_request(
            "Type blocked",
            provider.clone(),
            observation,
            factory,
            CancellationToken::new(),
        );
        request.permissions = PermissionSet::none();
        let outcome = run_agent(request, control.1, &tx);
        vision.shutdown();
        assert_eq!(outcome, AgentOutcome::Failed);
        assert!(harness.attempts.lock().unwrap().is_empty());
        assert!(harness.performed.lock().unwrap().is_empty());
        assert_eq!(provider.requests().len(), 4);
        let events: Vec<AgentEvent> = rx.try_iter().collect();
        assert!(events.iter().any(|event| matches!(
            event.kind,
            AgentEventKind::Failed { ref message } if message.contains("consecutive failed steps")
        )));
    }

    #[test]
    fn cloud_provider_respects_privacy_switch_and_never_receives_images() {
        let (mut vision, observation) = test_observation();
        let provider = MockProvider::cloud(
            vec![planner_action(json!({
                "type": "complete_task",
                "summary": "Done",
                "evidence": "Claimed"
            }))],
            true,
        );
        let (factory, _harness) = executor_factory(None);
        let (tx, _rx) = mpsc::channel();
        let control = mpsc::channel();
        let mut request = make_request(
            "Do work",
            provider.clone(),
            observation,
            factory,
            CancellationToken::new(),
        );
        request.cloud_vision_allowed = false;
        let outcome = run_agent(request, control.1, &tx);
        vision.shutdown();
        assert_eq!(outcome, AgentOutcome::Failed);
        let requests = provider.requests();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].messages[0].images.is_empty());
        assert!(requests[0].messages[0].text.contains("privacy settings"));
    }
}
