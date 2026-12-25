//! Application state machine for the ENAM desktop assistant.
//!
//! Every visible pill state is produced here. Completion is only accepted when
//! the caller explicitly reports a verified result; an unverified claim is
//! rejected instead of being displayed as success.

use std::fmt;

/// High-level states of the assistant. These map one-to-one to the required
/// Floating Pill states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentState {
    Idle,
    Listening,
    Processing,
    Observing,
    Acting,
    Waiting,
    Interrupted,
    Completed,
    Error,
}

impl AgentState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Listening => "Listening",
            Self::Processing => "Processing",
            Self::Observing => "Observing",
            Self::Acting => "Acting",
            Self::Waiting => "Waiting",
            Self::Interrupted => "Interrupted",
            Self::Completed => "Completed",
            Self::Error => "Error",
        }
    }

    /// Whether the assistant is currently doing work that can be stopped.
    pub fn is_active(self) -> bool {
        matches!(
            self,
            Self::Listening | Self::Processing | Self::Observing | Self::Acting | Self::Waiting
        )
    }
}

/// Reason a request is waiting for the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfirmationKind {
    /// Sensitive or irreversible action requiring explicit approval.
    SensitiveAction,
    /// The assistant needs clarification before continuing.
    Clarification,
}

/// Pending confirmation or clarification prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfirmationRequest {
    pub id: u64,
    pub prompt: String,
    pub kind: ConfirmationKind,
}

/// Immutable view of the engine state sent to the user interface.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    pub state: AgentState,
    /// Short status line shown inside the pill.
    pub status: String,
    /// Optional detail (result summary, error, question, action description).
    pub detail: Option<String>,
    /// Current user task, when there is one.
    pub task: Option<String>,
    /// Current computer action, when acting.
    pub current_action: Option<String>,
    /// Pending confirmation request, when waiting.
    pub confirmation: Option<ConfirmationRequest>,
    /// Whether an interrupted task can be resumed.
    pub resumable: bool,
}

impl Snapshot {
    pub fn can_stop(&self) -> bool {
        self.state.is_active()
    }

    fn idle() -> Self {
        Self {
            state: AgentState::Idle,
            status: "Ready".to_string(),
            detail: None,
            task: None,
            current_action: None,
            confirmation: None,
            resumable: false,
        }
    }
}

/// Explicit state-machine errors. Invalid transitions never mutate state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransitionError {
    InvalidTransition {
        from: AgentState,
        event: &'static str,
    },
    EmptyMessage(&'static str),
    UnverifiedCompletion,
    MissingTask,
}

impl fmt::Display for TransitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTransition { from, event } => {
                write!(
                    f,
                    "invalid transition: {event} is not allowed from {}",
                    from.label()
                )
            }
            Self::EmptyMessage(what) => write!(f, "{what} must not be empty"),
            Self::UnverifiedCompletion => {
                write!(f, "task completion was not independently verified")
            }
            Self::MissingTask => write!(f, "no active task"),
        }
    }
}

impl std::error::Error for TransitionError {}

/// Deterministic state machine owned by the engine.
pub struct StateMachine {
    snapshot: Snapshot,
    interrupted_from: Option<Box<Snapshot>>,
    next_confirmation_id: u64,
}

impl Default for StateMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl StateMachine {
    pub fn new() -> Self {
        Self {
            snapshot: Snapshot::idle(),
            interrupted_from: None,
            next_confirmation_id: 1,
        }
    }

    pub fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    pub fn state(&self) -> AgentState {
        self.snapshot.state
    }

    fn invalid<T>(&self, event: &'static str) -> Result<T, TransitionError> {
        Err(TransitionError::InvalidTransition {
            from: self.snapshot.state,
            event,
        })
    }

    fn replace(&mut self, snapshot: Snapshot) -> Result<Snapshot, TransitionError> {
        self.snapshot = snapshot;
        Ok(self.snapshot.clone())
    }

    /// Enter Listening after the audio backend has actually started capturing.
    pub fn start_listening(&mut self) -> Result<Snapshot, TransitionError> {
        match self.snapshot.state {
            AgentState::Idle
            | AgentState::Completed
            | AgentState::Error
            | AgentState::Interrupted => {
                let snapshot = Snapshot {
                    state: AgentState::Listening,
                    status: "Listening…".to_string(),
                    detail: Some("Speak now. Press stop to end capture.".to_string()),
                    task: self.snapshot.task.clone(),
                    current_action: None,
                    confirmation: None,
                    resumable: false,
                };
                self.interrupted_from = None;
                self.replace(snapshot)
            }
            _ => self.invalid("start_listening"),
        }
    }

    /// Leave Listening when capture was stopped without a task.
    pub fn finish_listening(&mut self) -> Result<Snapshot, TransitionError> {
        if self.snapshot.state != AgentState::Listening {
            return self.invalid("finish_listening");
        }
        let mut snapshot = Snapshot::idle();
        snapshot.task = self.snapshot.task.clone();
        self.interrupted_from = None;
        self.replace(snapshot)
    }

    /// Start processing a new user request (voice transcript or typed text).
    pub fn begin_processing(
        &mut self,
        task: impl Into<String>,
    ) -> Result<Snapshot, TransitionError> {
        let task = task.into();
        if task.trim().is_empty() {
            return Err(TransitionError::EmptyMessage("task"));
        }
        match self.snapshot.state {
            AgentState::Idle
            | AgentState::Listening
            | AgentState::Completed
            | AgentState::Error
            | AgentState::Interrupted => {
                let snapshot = Snapshot {
                    state: AgentState::Processing,
                    status: "Understanding request…".to_string(),
                    detail: None,
                    task: Some(task),
                    current_action: None,
                    confirmation: None,
                    resumable: false,
                };
                self.interrupted_from = None;
                self.replace(snapshot)
            }
            _ => self.invalid("begin_processing"),
        }
    }

    /// The agent is observing the desktop.
    pub fn begin_observing(
        &mut self,
        detail: impl Into<String>,
    ) -> Result<Snapshot, TransitionError> {
        match self.snapshot.state {
            AgentState::Processing | AgentState::Observing | AgentState::Acting => {
                let mut snapshot = self.snapshot.clone();
                snapshot.state = AgentState::Observing;
                snapshot.status = "Observing desktop…".to_string();
                snapshot.detail = Some(detail.into());
                snapshot.current_action = None;
                snapshot.confirmation = None;
                snapshot.resumable = false;
                self.replace(snapshot)
            }
            _ => self.invalid("begin_observing"),
        }
    }

    /// Execute a validated desktop action.
    pub fn begin_acting(&mut self, action: impl Into<String>) -> Result<Snapshot, TransitionError> {
        let action = action.into();
        if action.trim().is_empty() {
            return Err(TransitionError::EmptyMessage("action"));
        }
        match self.snapshot.state {
            AgentState::Processing | AgentState::Observing | AgentState::Acting => {
                let mut snapshot = self.snapshot.clone();
                snapshot.state = AgentState::Acting;
                snapshot.status = "Acting…".to_string();
                snapshot.current_action = Some(action.clone());
                snapshot.detail = Some(action);
                snapshot.confirmation = None;
                snapshot.resumable = false;
                self.replace(snapshot)
            }
            _ => self.invalid("begin_acting"),
        }
    }

    /// Ask the user to clarify or confirm before continuing.
    pub fn wait_for_confirmation(
        &mut self,
        prompt: impl Into<String>,
        kind: ConfirmationKind,
    ) -> Result<Snapshot, TransitionError> {
        let prompt = prompt.into();
        if prompt.trim().is_empty() {
            return Err(TransitionError::EmptyMessage("confirmation prompt"));
        }
        match self.snapshot.state {
            AgentState::Processing | AgentState::Observing | AgentState::Acting => {
                let request = ConfirmationRequest {
                    id: self.next_confirmation_id,
                    prompt: prompt.clone(),
                    kind,
                };
                self.next_confirmation_id += 1;
                let mut snapshot = self.snapshot.clone();
                snapshot.state = AgentState::Waiting;
                snapshot.status = "Waiting for you…".to_string();
                snapshot.detail = Some(prompt);
                snapshot.current_action = None;
                snapshot.confirmation = Some(request);
                snapshot.resumable = false;
                self.replace(snapshot)
            }
            _ => self.invalid("wait_for_confirmation"),
        }
    }

    /// Approve the pending confirmation and continue.
    pub fn confirm(&mut self) -> Result<Snapshot, TransitionError> {
        if self.snapshot.state != AgentState::Waiting || self.snapshot.confirmation.is_none() {
            return self.invalid("confirm");
        }
        let mut snapshot = self.snapshot.clone();
        snapshot.state = AgentState::Processing;
        snapshot.status = "Confirmed — continuing…".to_string();
        snapshot.detail = None;
        snapshot.confirmation = None;
        snapshot.resumable = false;
        self.replace(snapshot)
    }

    /// Decline the pending confirmation. The task is abandoned cleanly.
    pub fn reject_confirmation(&mut self) -> Result<Snapshot, TransitionError> {
        if self.snapshot.state != AgentState::Waiting || self.snapshot.confirmation.is_none() {
            return self.invalid("reject_confirmation");
        }
        let mut snapshot = Snapshot::idle();
        snapshot.status = "Operation declined".to_string();
        snapshot.detail = self.snapshot.task.clone();
        snapshot.task = self.snapshot.task.clone();
        self.interrupted_from = None;
        self.replace(snapshot)
    }

    /// Emergency stop / user interruption. Works from every active state and
    /// never depends on the AI provider.
    pub fn stop(&mut self) -> Result<Snapshot, TransitionError> {
        if !self.snapshot.state.is_active() {
            return self.invalid("stop");
        }
        let previous = self.snapshot.clone();
        let resumable = matches!(
            previous.state,
            AgentState::Listening
                | AgentState::Processing
                | AgentState::Observing
                | AgentState::Acting
                | AgentState::Waiting
        );
        let snapshot = Snapshot {
            state: AgentState::Interrupted,
            status: "Interrupted".to_string(),
            detail: Some("Stopped by user.".to_string()),
            task: previous.task.clone(),
            current_action: None,
            confirmation: None,
            resumable,
        };
        self.interrupted_from = Some(Box::new(previous));
        self.replace(snapshot)
    }

    /// Pause automated actions because the user took manual control.
    pub fn take_over(&mut self) -> Result<Snapshot, TransitionError> {
        match self.snapshot.state {
            AgentState::Processing | AgentState::Observing | AgentState::Acting => {
                let previous = self.snapshot.clone();
                let snapshot = Snapshot {
                    state: AgentState::Interrupted,
                    status: "Paused for manual control".to_string(),
                    detail: Some("Manual takeover: automated input paused.".to_string()),
                    task: previous.task.clone(),
                    current_action: None,
                    confirmation: None,
                    resumable: true,
                };
                self.interrupted_from = Some(Box::new(previous));
                self.replace(snapshot)
            }
            _ => self.invalid("take_over"),
        }
    }

    /// Resume an interrupted task from the current desktop state. The engine
    /// re-observes before acting, so resumed work never blindly replays steps.
    pub fn resume(&mut self) -> Result<Snapshot, TransitionError> {
        if self.snapshot.state != AgentState::Interrupted {
            return self.invalid("resume");
        }
        let Some(previous) = self.interrupted_from.take() else {
            return Err(TransitionError::MissingTask);
        };
        match previous.state {
            AgentState::Listening => {
                let mut snapshot = previous.as_ref().clone();
                snapshot.status = "Listening…".to_string();
                snapshot.resumable = false;
                self.replace(snapshot)
            }
            AgentState::Waiting => {
                let mut snapshot = previous.as_ref().clone();
                snapshot.resumable = false;
                self.replace(snapshot)
            }
            AgentState::Processing | AgentState::Observing | AgentState::Acting => {
                let mut snapshot = previous.as_ref().clone();
                snapshot.state = AgentState::Processing;
                snapshot.status = "Resuming — re-observing desktop…".to_string();
                snapshot.detail = None;
                snapshot.current_action = None;
                snapshot.confirmation = None;
                snapshot.resumable = false;
                self.replace(snapshot)
            }
            _ => Err(TransitionError::MissingTask),
        }
    }

    /// Cancel an interrupted task and return to Idle.
    pub fn cancel_interrupted(&mut self) -> Result<Snapshot, TransitionError> {
        if self.snapshot.state != AgentState::Interrupted {
            return self.invalid("cancel_interrupted");
        }
        self.interrupted_from = None;
        let mut snapshot = Snapshot::idle();
        snapshot.status = "Task cancelled".to_string();
        self.replace(snapshot)
    }

    /// Mark the current task completed. Only independently verified results
    /// are accepted; otherwise the transition is rejected and state is intact.
    pub fn complete(
        &mut self,
        verified: bool,
        summary: impl Into<String>,
    ) -> Result<Snapshot, TransitionError> {
        let summary = summary.into();
        if summary.trim().is_empty() {
            return Err(TransitionError::EmptyMessage("completion summary"));
        }
        if !matches!(
            self.snapshot.state,
            AgentState::Processing | AgentState::Observing | AgentState::Acting
        ) {
            return self.invalid("complete");
        }
        if !verified {
            return Err(TransitionError::UnverifiedCompletion);
        }
        if self.snapshot.task.is_none() {
            return Err(TransitionError::MissingTask);
        }
        let mut snapshot = self.snapshot.clone();
        snapshot.state = AgentState::Completed;
        snapshot.status = "Completed".to_string();
        snapshot.detail = Some(summary);
        snapshot.current_action = None;
        snapshot.confirmation = None;
        snapshot.resumable = false;
        self.interrupted_from = None;
        self.replace(snapshot)
    }

    /// Report a real error. Allowed from any state, including Idle (for
    /// example a microphone that cannot be opened).
    pub fn fail(&mut self, message: impl Into<String>) -> Result<Snapshot, TransitionError> {
        let message = message.into();
        if message.trim().is_empty() {
            return Err(TransitionError::EmptyMessage("error message"));
        }
        let snapshot = Snapshot {
            state: AgentState::Error,
            status: "Error".to_string(),
            detail: Some(message),
            task: self.snapshot.task.clone(),
            current_action: None,
            confirmation: None,
            resumable: false,
        };
        self.interrupted_from = None;
        self.replace(snapshot)
    }

    /// Dismiss an error, or close a completed result, returning to Idle.
    pub fn dismiss(&mut self) -> Result<Snapshot, TransitionError> {
        match self.snapshot.state {
            AgentState::Error | AgentState::Completed => {
                self.interrupted_from = None;
                self.replace(Snapshot::idle())
            }
            _ => self.invalid("dismiss"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn processing_task() -> StateMachine {
        let mut sm = StateMachine::new();
        sm.begin_processing("Open the text editor").unwrap();
        sm
    }

    #[test]
    fn initial_state_is_idle() {
        let sm = StateMachine::new();
        assert_eq!(sm.state(), AgentState::Idle);
        assert_eq!(sm.snapshot().status, "Ready");
        assert!(!sm.snapshot().can_stop());
        assert!(sm.snapshot().task.is_none());
    }

    #[test]
    fn listening_requires_valid_origin_and_can_finish() {
        let mut sm = StateMachine::new();
        sm.start_listening().unwrap();
        assert_eq!(sm.state(), AgentState::Listening);
        sm.finish_listening().unwrap();
        assert_eq!(sm.state(), AgentState::Idle);

        assert!(sm.finish_listening().is_err());
        let mut sm = processing_task();
        assert!(sm.start_listening().is_err());
    }

    #[test]
    fn processing_requires_non_empty_task() {
        let mut sm = StateMachine::new();
        assert!(matches!(
            sm.begin_processing("   "),
            Err(TransitionError::EmptyMessage(_))
        ));
        assert_eq!(sm.state(), AgentState::Idle);
    }

    #[test]
    fn full_agent_loop_transitions() {
        let mut sm = processing_task();
        assert_eq!(sm.state(), AgentState::Processing);

        sm.begin_observing("Captured primary monitor").unwrap();
        assert_eq!(sm.state(), AgentState::Observing);

        sm.begin_acting("Type into editor").unwrap();
        assert_eq!(sm.state(), AgentState::Acting);
        assert_eq!(
            sm.snapshot().current_action.as_deref(),
            Some("Type into editor")
        );

        sm.begin_observing("Re-captured primary monitor").unwrap();
        assert_eq!(sm.state(), AgentState::Observing);

        sm.complete(true, "File created and content verified")
            .unwrap();
        assert_eq!(sm.state(), AgentState::Completed);
        assert_eq!(
            sm.snapshot().detail.as_deref(),
            Some("File created and content verified")
        );
        assert!(!sm.snapshot().can_stop());
        assert!(!sm.snapshot().resumable);
    }

    #[test]
    fn unverified_completion_is_rejected() {
        let mut sm = processing_task();
        sm.begin_acting("Click Save").unwrap();
        let before = sm.snapshot().clone();
        let result = sm.complete(false, "The model says it is done");
        assert_eq!(result, Err(TransitionError::UnverifiedCompletion));
        assert_eq!(sm.state(), AgentState::Acting);
        assert_eq!(sm.snapshot(), &before);
    }

    #[test]
    fn completion_requires_active_task_state() {
        let mut sm = StateMachine::new();
        assert!(sm.complete(true, "Done").is_err());

        let mut sm = StateMachine::new();
        sm.start_listening().unwrap();
        assert!(sm.complete(true, "Done").is_err());
        assert_eq!(sm.state(), AgentState::Listening);
    }

    #[test]
    fn waiting_confirmation_can_be_confirmed_or_rejected() {
        let mut sm = processing_task();
        sm.wait_for_confirmation("Delete the old file?", ConfirmationKind::SensitiveAction)
            .unwrap();
        assert_eq!(sm.state(), AgentState::Waiting);
        let request = sm.snapshot().confirmation.clone().unwrap();
        assert_eq!(request.id, 1);
        assert_eq!(request.kind, ConfirmationKind::SensitiveAction);

        sm.confirm().unwrap();
        assert_eq!(sm.state(), AgentState::Processing);
        assert!(sm.snapshot().confirmation.is_none());
        assert_eq!(sm.snapshot().task.as_deref(), Some("Open the text editor"));

        let mut sm = processing_task();
        sm.wait_for_confirmation("Send the message?", ConfirmationKind::SensitiveAction)
            .unwrap();
        sm.reject_confirmation().unwrap();
        assert_eq!(sm.state(), AgentState::Idle);
        assert_eq!(sm.snapshot().status, "Operation declined");

        assert!(sm.confirm().is_err());
    }

    #[test]
    fn confirmation_ids_are_monotonic() {
        let mut sm = processing_task();
        sm.wait_for_confirmation("First?", ConfirmationKind::Clarification)
            .unwrap();
        assert_eq!(sm.snapshot().confirmation.as_ref().unwrap().id, 1);
        sm.reject_confirmation().unwrap();
        sm.begin_processing("Another task").unwrap();
        sm.wait_for_confirmation("Second?", ConfirmationKind::Clarification)
            .unwrap();
        assert_eq!(sm.snapshot().confirmation.as_ref().unwrap().id, 2);
    }

    #[test]
    fn stop_interrupts_every_active_state() {
        let cases: Vec<Box<dyn Fn() -> StateMachine>> = vec![
            Box::new(|| {
                let mut sm = StateMachine::new();
                sm.start_listening().unwrap();
                sm
            }),
            Box::new(processing_task),
            Box::new(|| {
                let mut sm = processing_task();
                sm.begin_observing("screen").unwrap();
                sm
            }),
            Box::new(|| {
                let mut sm = processing_task();
                sm.begin_acting("click").unwrap();
                sm
            }),
            Box::new(|| {
                let mut sm = processing_task();
                sm.wait_for_confirmation("Proceed?", ConfirmationKind::SensitiveAction)
                    .unwrap();
                sm
            }),
        ];

        for make in cases {
            let mut sm = make();
            assert!(sm.snapshot().can_stop());
            let snapshot = sm.stop().unwrap();
            assert_eq!(snapshot.state, AgentState::Interrupted);
            assert!(snapshot.resumable);
            assert_eq!(snapshot.status, "Interrupted");
            assert!(!snapshot.can_stop());
        }
    }

    #[test]
    fn stop_is_rejected_when_not_active() {
        for mut sm in [
            StateMachine::new(),
            {
                let mut sm = processing_task();
                sm.begin_acting("click").unwrap();
                sm.complete(true, "done").unwrap();
                sm
            },
            {
                let mut sm = StateMachine::new();
                sm.fail("boom").unwrap();
                sm
            },
        ] {
            assert!(sm.stop().is_err());
        }
    }

    #[test]
    fn stop_from_waiting_preserves_confirmation_on_resume() {
        let mut sm = processing_task();
        sm.wait_for_confirmation("Delete file?", ConfirmationKind::SensitiveAction)
            .unwrap();
        let original = sm.snapshot().confirmation.clone().unwrap();
        sm.stop().unwrap();
        assert_eq!(sm.state(), AgentState::Interrupted);
        assert!(sm.snapshot().confirmation.is_none());

        sm.resume().unwrap();
        assert_eq!(sm.state(), AgentState::Waiting);
        assert_eq!(sm.snapshot().confirmation, Some(original));
    }

    #[test]
    fn resume_from_listening_returns_to_listening() {
        let mut sm = StateMachine::new();
        sm.start_listening().unwrap();
        sm.stop().unwrap();
        assert_eq!(sm.state(), AgentState::Interrupted);
        sm.resume().unwrap();
        assert_eq!(sm.state(), AgentState::Listening);
    }

    #[test]
    fn resume_from_acting_re_enters_processing() {
        let mut sm = processing_task();
        sm.begin_acting("Type text").unwrap();
        sm.stop().unwrap();
        sm.resume().unwrap();
        assert_eq!(sm.state(), AgentState::Processing);
        assert!(sm.snapshot().current_action.is_none());
        assert_eq!(sm.snapshot().task.as_deref(), Some("Open the text editor"));
        assert_eq!(sm.snapshot().status, "Resuming — re-observing desktop…");
    }

    #[test]
    fn resume_and_cancel_require_interrupted() {
        let mut sm = StateMachine::new();
        assert!(sm.resume().is_err());
        assert!(sm.cancel_interrupted().is_err());

        let mut sm = processing_task();
        sm.begin_acting("click").unwrap();
        sm.stop().unwrap();
        sm.cancel_interrupted().unwrap();
        assert_eq!(sm.state(), AgentState::Idle);
        assert_eq!(sm.snapshot().status, "Task cancelled");
        assert!(sm.resume().is_err());
    }

    #[test]
    fn takeover_interrupts_only_working_states() {
        let mut sm = StateMachine::new();
        assert!(sm.take_over().is_err());
        sm.start_listening().unwrap();
        assert!(sm.take_over().is_err());

        let mut sm = processing_task();
        sm.begin_observing("screen").unwrap();
        let snapshot = sm.take_over().unwrap();
        assert_eq!(snapshot.state, AgentState::Interrupted);
        assert_eq!(snapshot.status, "Paused for manual control");
        assert!(snapshot.resumable);
    }

    #[test]
    fn error_can_be_raised_from_idle_and_dismissed() {
        let mut sm = StateMachine::new();
        sm.fail("Microphone unavailable").unwrap();
        assert_eq!(sm.state(), AgentState::Error);
        assert_eq!(
            sm.snapshot().detail.as_deref(),
            Some("Microphone unavailable")
        );
        sm.dismiss().unwrap();
        assert_eq!(sm.state(), AgentState::Idle);
        assert_eq!(sm.snapshot().status, "Ready");
    }

    #[test]
    fn dismiss_only_allowed_from_error_or_completed() {
        let mut sm = StateMachine::new();
        assert!(sm.dismiss().is_err());
        sm.start_listening().unwrap();
        assert!(sm.dismiss().is_err());
    }

    #[test]
    fn new_instruction_can_replace_interrupted_task() {
        let mut sm = processing_task();
        sm.begin_acting("Type").unwrap();
        sm.stop().unwrap();
        sm.begin_processing("Use the browser instead").unwrap();
        assert_eq!(sm.state(), AgentState::Processing);
        assert_eq!(
            sm.snapshot().task.as_deref(),
            Some("Use the browser instead")
        );
        assert!(!sm.snapshot().resumable);
    }

    #[test]
    fn acting_requires_non_empty_action() {
        let mut sm = processing_task();
        assert!(matches!(
            sm.begin_acting("  "),
            Err(TransitionError::EmptyMessage(_))
        ));
        assert_eq!(sm.state(), AgentState::Processing);
    }

    #[test]
    fn waiting_requires_prompt_and_active_work() {
        let mut sm = StateMachine::new();
        assert!(sm
            .wait_for_confirmation("Proceed?", ConfirmationKind::Clarification)
            .is_err());

        let mut sm = processing_task();
        assert!(sm
            .wait_for_confirmation("  ", ConfirmationKind::Clarification)
            .is_err());
        assert_eq!(sm.state(), AgentState::Processing);
    }

    #[test]
    fn completed_allows_new_request() {
        let mut sm = processing_task();
        sm.complete(true, "Verified").unwrap();
        sm.begin_processing("Next task").unwrap();
        assert_eq!(sm.state(), AgentState::Processing);
        assert_eq!(sm.snapshot().task.as_deref(), Some("Next task"));
    }
}
