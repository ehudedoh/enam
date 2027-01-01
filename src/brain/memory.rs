//! Bounded in-RAM session memory and context pruning for the agent loop.
//!
//! Session memory never grows without bound: messages, observations, errors,
//! plans, completed actions and corrections all have explicit limits. The
//! provider prompt is built from a pruned context containing only recent
//! relevant messages, the current plan, important observations and the latest
//! action/error/verification state.

use std::collections::VecDeque;

use crate::app::events::{ChatMessage, Role};
use crate::vision::queue::ProcessedFrame;

use super::plan::{MAX_PLAN_STEPS, MAX_PLAN_STEP_CHARS};

pub const MAX_MEMORY_MESSAGES: usize = 40;
pub const MAX_CONTEXT_MESSAGES: usize = 8;
pub const MAX_HISTORY_SEED: usize = 12;
pub const MAX_MESSAGE_CHARS: usize = 700;
pub const MAX_OBSERVATIONS: usize = 4;
pub const MAX_CONTEXT_OBSERVATIONS: usize = 2;
pub const MAX_ERRORS: usize = 6;
pub const MAX_CONTEXT_ERRORS: usize = 3;
pub const MAX_CORRECTIONS: usize = 4;
pub const MAX_CONTEXT_CORRECTIONS: usize = 3;
pub const MAX_COMPLETED_STEPS: usize = 12;
pub const MAX_INITIAL_REQUEST_CHARS: usize = 2000;
pub const MAX_ERROR_CHARS: usize = 500;
pub const MAX_CONTEXT_CHARS: usize = 9000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryRole {
    User,
    Assistant,
    System,
}

impl MemoryRole {
    fn label(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::System => "system",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryMessage {
    pub role: MemoryRole,
    pub text: String,
}

impl MemoryMessage {
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: MemoryRole::User,
            text: text.into(),
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: MemoryRole::Assistant,
            text: text.into(),
        }
    }

    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: MemoryRole::System,
            text: text.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ObservationRecord {
    pub frame_id: u64,
    pub width: u32,
    pub height: u32,
    pub captured_at_ms: u128,
    pub changed_ratio: f32,
    pub desktop_rect: crate::control::geometry::Rect,
}

impl ObservationRecord {
    pub fn from_frame(frame: &ProcessedFrame) -> Self {
        Self {
            frame_id: frame.id(),
            width: frame.frame.width,
            height: frame.frame.height,
            captured_at_ms: frame.timestamp_ms(),
            changed_ratio: frame.changed_ratio,
            desktop_rect: frame.frame.metadata.desktop_rect,
        }
    }

    fn summary(&self) -> String {
        format!(
            "frame #{} {}x{} at {} ms, desktop {}x{}+{}+{}, changed {:.1}%",
            self.frame_id,
            self.width,
            self.height,
            self.captured_at_ms,
            self.desktop_rect.width,
            self.desktop_rect.height,
            self.desktop_rect.x,
            self.desktop_rect.y,
            f64::from(self.changed_ratio) * 100.0
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerificationState {
    NotVerified,
    Failed(String),
    Verified { summary: String, evidence: String },
}

impl VerificationState {
    fn summary(&self) -> String {
        match self {
            Self::NotVerified => "not verified yet".to_string(),
            Self::Failed(reason) => format!("last verification failed: {reason}"),
            Self::Verified { summary, evidence } => {
                format!("verified: {summary} (evidence: {evidence})")
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SessionMemory {
    pub session_id: u64,
    initial_request: String,
    messages: VecDeque<MemoryMessage>,
    plan: Vec<String>,
    current_step: usize,
    completed_steps: VecDeque<String>,
    observations: VecDeque<ObservationRecord>,
    corrections: VecDeque<String>,
    pending_confirmation: Option<String>,
    errors: VecDeque<String>,
    verification: VerificationState,
    last_action: Option<String>,
    last_action_result: Option<String>,
    last_thought: Option<String>,
}

impl SessionMemory {
    pub fn new(
        session_id: u64,
        initial_request: impl Into<String>,
        history: &[ChatMessage],
        correction: Option<&str>,
    ) -> Self {
        let initial_request = clip(&initial_request.into(), MAX_INITIAL_REQUEST_CHARS);
        let mut messages = VecDeque::with_capacity(MAX_MEMORY_MESSAGES);
        let seed_start = history.len().saturating_sub(MAX_HISTORY_SEED);
        for (index, message) in history.iter().enumerate().skip(seed_start) {
            // Do not duplicate the current request as both task and history.
            if index + 1 == history.len()
                && message.role == Role::User
                && message.text.trim() == initial_request
            {
                continue;
            }
            push_bounded(
                &mut messages,
                MemoryMessage {
                    role: match message.role {
                        Role::User => MemoryRole::User,
                        Role::Assistant => MemoryRole::Assistant,
                        Role::System => MemoryRole::System,
                    },
                    text: clip(&message.text, MAX_MESSAGE_CHARS),
                },
                MAX_MEMORY_MESSAGES,
            );
        }
        let mut memory = Self {
            session_id,
            initial_request,
            messages,
            plan: Vec::new(),
            current_step: 0,
            completed_steps: VecDeque::with_capacity(MAX_COMPLETED_STEPS),
            observations: VecDeque::with_capacity(MAX_OBSERVATIONS),
            corrections: VecDeque::with_capacity(MAX_CORRECTIONS),
            pending_confirmation: None,
            errors: VecDeque::with_capacity(MAX_ERRORS),
            verification: VerificationState::NotVerified,
            last_action: None,
            last_action_result: None,
            last_thought: None,
        };
        if let Some(correction) = correction {
            memory.record_correction(correction);
        }
        memory
    }

    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    pub fn initial_request(&self) -> &str {
        &self.initial_request
    }

    pub fn messages(&self) -> &VecDeque<MemoryMessage> {
        &self.messages
    }

    pub fn plan(&self) -> &[String] {
        &self.plan
    }

    pub fn current_step(&self) -> Option<&str> {
        self.plan.get(self.current_step).map(String::as_str)
    }

    pub fn pending_steps(&self) -> &[String] {
        self.plan
            .get(self.current_step.min(self.plan.len())..)
            .unwrap_or(&[])
    }

    pub fn completed_steps(&self) -> &VecDeque<String> {
        &self.completed_steps
    }

    pub fn observations(&self) -> &VecDeque<ObservationRecord> {
        &self.observations
    }

    pub fn errors(&self) -> &VecDeque<String> {
        &self.errors
    }

    pub fn corrections(&self) -> &VecDeque<String> {
        &self.corrections
    }

    pub fn verification(&self) -> &VerificationState {
        &self.verification
    }

    pub fn pending_confirmation(&self) -> Option<&str> {
        self.pending_confirmation.as_deref()
    }

    pub fn record_message(&mut self, message: MemoryMessage) {
        let mut message = message;
        message.text = clip(&message.text, MAX_MESSAGE_CHARS);
        push_bounded(&mut self.messages, message, MAX_MEMORY_MESSAGES);
    }

    pub fn record_user(&mut self, text: impl Into<String>) {
        self.record_message(MemoryMessage::user(text));
    }

    pub fn record_assistant(&mut self, text: impl Into<String>) {
        self.record_message(MemoryMessage::assistant(text));
    }

    pub fn record_correction(&mut self, text: &str) {
        let text = clip(text, MAX_MESSAGE_CHARS);
        if text.is_empty() {
            return;
        }
        push_bounded(&mut self.corrections, text, MAX_CORRECTIONS);
    }

    pub fn set_plan(&mut self, steps: Vec<String>) {
        let plan: Vec<String> = steps
            .into_iter()
            .map(|step| clip(&step, MAX_PLAN_STEP_CHARS))
            .filter(|step| !step.is_empty())
            .take(MAX_PLAN_STEPS)
            .collect();
        if !plan.is_empty() {
            self.plan = plan;
            self.current_step = 0;
            self.verification = VerificationState::NotVerified;
        }
    }

    pub fn set_thought(&mut self, thought: impl Into<String>) {
        let thought = clip(&thought.into(), MAX_MESSAGE_CHARS);
        if !thought.is_empty() {
            self.last_thought = Some(thought);
        }
    }

    pub fn record_observation(&mut self, frame: &ProcessedFrame) {
        push_bounded(
            &mut self.observations,
            ObservationRecord::from_frame(frame),
            MAX_OBSERVATIONS,
        );
    }

    pub fn record_action_started(&mut self, description: impl Into<String>) {
        let description = clip(&description.into(), MAX_ERROR_CHARS);
        self.last_action = Some(description);
        self.last_action_result = None;
        self.pending_confirmation = None;
    }

    pub fn record_action_success(&mut self, description: &str) {
        let description = clip(description, MAX_ERROR_CHARS);
        self.last_action_result = Some(format!("succeeded: {description}"));
        push_bounded(&mut self.completed_steps, description, MAX_COMPLETED_STEPS);
        if self.current_step < self.plan.len() {
            self.current_step += 1;
        }
    }

    pub fn record_action_failure(&mut self, description: &str, error: &str) {
        let description = clip(description, MAX_ERROR_CHARS);
        let error = clip(error, MAX_ERROR_CHARS);
        self.last_action_result = Some(format!("failed: {description}: {error}"));
        self.record_error(format!("{description} failed: {error}"));
    }

    pub fn record_error(&mut self, error: impl Into<String>) {
        let error = clip(&error.into(), MAX_ERROR_CHARS);
        if !error.is_empty() {
            push_bounded(&mut self.errors, error, MAX_ERRORS);
        }
    }

    pub fn set_pending_confirmation(&mut self, prompt: impl Into<String>) {
        self.pending_confirmation = Some(clip(&prompt.into(), MAX_ERROR_CHARS));
    }

    pub fn clear_pending_confirmation(&mut self) {
        self.pending_confirmation = None;
    }

    pub fn set_verification_failed(&mut self, reason: impl Into<String>) {
        let reason = clip(&reason.into(), MAX_ERROR_CHARS);
        self.record_error(format!("Verification failed: {reason}"));
        self.verification = VerificationState::Failed(reason);
    }

    pub fn set_verified(&mut self, summary: impl Into<String>, evidence: impl Into<String>) {
        self.verification = VerificationState::Verified {
            summary: clip(&summary.into(), MAX_ERROR_CHARS),
            evidence: clip(&evidence.into(), MAX_ERROR_CHARS),
        };
    }

    /// Build a strictly bounded text context for the provider. It never
    /// includes the full history, all screenshots, or unbounded errors.
    pub fn build_context(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("Session: {}\n", self.session_id));
        out.push_str(&format!("Initial user request: {}\n", self.initial_request));
        if let Some(thought) = &self.last_thought {
            out.push_str(&format!("Previous reasoning: {thought}\n"));
        }
        if self.plan.is_empty() {
            out.push_str("Current plan: (none yet)\n");
        } else {
            out.push_str("Current plan:\n");
            for (index, step) in self.plan.iter().enumerate() {
                let marker = if index == self.current_step {
                    "->"
                } else if index < self.current_step {
                    "x"
                } else {
                    " "
                };
                out.push_str(&format!("  [{marker}] {}. {step}\n", index + 1));
            }
        }
        if let Some(current) = self.current_step() {
            out.push_str(&format!("Current step: {current}\n"));
        }
        if !self.pending_steps().is_empty() {
            out.push_str(&format!(
                "Pending steps: {}\n",
                self.pending_steps()
                    .iter()
                    .take(6)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" | ")
            ));
        }
        if !self.completed_steps.is_empty() {
            let completed: Vec<String> = self
                .completed_steps
                .iter()
                .rev()
                .take(6)
                .cloned()
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            out.push_str(&format!("Completed steps: {}\n", completed.join(" | ")));
        }
        if !self.observations.is_empty() {
            out.push_str("Recent screen observations:\n");
            for observation in self
                .observations
                .iter()
                .rev()
                .take(MAX_CONTEXT_OBSERVATIONS)
            {
                out.push_str(&format!("  - {}\n", observation.summary()));
            }
        }
        if let Some(action) = &self.last_action {
            out.push_str(&format!("Last action: {action}\n"));
        }
        if let Some(result) = &self.last_action_result {
            out.push_str(&format!("Last action result: {result}\n"));
        }
        if !self.errors.is_empty() {
            out.push_str("Recent errors:\n");
            for error in self.errors.iter().rev().take(MAX_CONTEXT_ERRORS) {
                out.push_str(&format!("  - {error}\n"));
            }
        }
        if !self.corrections.is_empty() {
            out.push_str("User corrections:\n");
            for correction in self.corrections.iter().rev().take(MAX_CONTEXT_CORRECTIONS) {
                out.push_str(&format!("  - {correction}\n"));
            }
        }
        if let Some(prompt) = &self.pending_confirmation {
            out.push_str(&format!("Pending confirmation: {prompt}\n"));
        }
        out.push_str(&format!(
            "Verification state: {}\n",
            self.verification.summary()
        ));
        if !self.messages.is_empty() {
            out.push_str("Recent conversation:\n");
            for message in self
                .messages
                .iter()
                .rev()
                .take(MAX_CONTEXT_MESSAGES)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
            {
                out.push_str(&format!(
                    "  [{}] {}\n",
                    message.role.label(),
                    // Messages are already clipped; keep prompt even tighter.
                    clip(&message.text, 450)
                ));
            }
        }
        clip(&out, MAX_CONTEXT_CHARS)
    }
}

fn clip(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max {
        trimmed.to_string()
    } else if max == 0 {
        String::new()
    } else {
        let mut result: String = trimmed.chars().take(max.saturating_sub(1)).collect();
        result.push('…');
        result
    }
}

fn push_bounded<T>(queue: &mut VecDeque<T>, item: T, max: usize) {
    if max == 0 {
        return;
    }
    while queue.len() >= max {
        queue.pop_front();
    }
    queue.push_back(item);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::frame::{CaptureBackendKind, FrameMetadata};
    use crate::vision::preprocess::{EncodedImage, EncodedImageFormat};
    use crate::vision::queue::ProcessedFrame;
    use std::time::Duration;

    fn frame(id: u64) -> ProcessedFrame {
        let metadata = FrameMetadata {
            sequence: id,
            captured_at: Duration::from_millis(id * 100),
            backend: CaptureBackendKind::X11,
            monitor_index: Some(0),
            desktop_rect: crate::control::geometry::Rect {
                x: 0,
                y: 0,
                width: 1280,
                height: 720,
            },
            original_width: 1280,
            original_height: 720,
        };
        let pixels = vec![0; 4 * 4 * 4];
        ProcessedFrame {
            frame: crate::vision::frame::Frame::new(4, 4, pixels, metadata).unwrap(),
            encoded: EncodedImage {
                bytes: vec![1, 2, 3],
                width: 4,
                height: 4,
                format: EncodedImageFormat::Jpeg,
                quality: 70,
            },
            changed_ratio: 0.25,
            desktop_regions: Vec::new(),
            change_signature: id,
        }
    }

    #[test]
    fn session_memory_is_bounded_across_all_collections() {
        let mut memory = SessionMemory::new(7, "Create a file", &[], None);
        for index in 0..200 {
            memory.record_user(format!("message {index}"));
            memory.record_observation(&frame(index as u64));
            memory.record_error(format!("error {index}"));
            memory.record_correction(&format!("correction {index}"));
            memory.record_action_success(&format!("action {index}"));
        }
        memory.set_plan((0..50).map(|index| format!("step {index}")).collect());
        assert_eq!(memory.session_id(), 7);
        assert_eq!(memory.messages().len(), MAX_MEMORY_MESSAGES);
        assert_eq!(memory.observations().len(), MAX_OBSERVATIONS);
        assert_eq!(memory.errors().len(), MAX_ERRORS);
        assert_eq!(memory.corrections().len(), MAX_CORRECTIONS);
        assert_eq!(memory.completed_steps().len(), MAX_COMPLETED_STEPS);
        assert_eq!(memory.plan().len(), MAX_PLAN_STEPS);
        assert_eq!(memory.current_step(), Some("step 0"));
        assert_eq!(memory.messages().back().unwrap().text, "message 199");
        assert_eq!(memory.observations().back().unwrap().frame_id, 199);
    }

    #[test]
    fn context_prunes_history_and_observations() {
        let mut memory = SessionMemory::new(3, "Open the editor", &[], None);
        for index in 0..300 {
            memory.record_user(format!("old message {index} {}", "x".repeat(3000)));
            memory.record_observation(&frame(index as u64));
        }
        memory.record_user("the most recent message");
        memory.set_plan(vec!["Find the editor".to_string(), "Open it".to_string()]);
        memory.record_action_failure("Click editor", "pointer backend failed");
        let context = memory.build_context();
        assert!(context.chars().count() <= MAX_CONTEXT_CHARS);
        assert!(context.contains("the most recent message"));
        assert!(!context.contains("old message 0 "));
        assert!(context.contains("frame #299"));
        assert!(!context.contains("frame #0 "));
        assert!(context.contains("Click editor failed"));
        assert!(context.contains("Find the editor"));
    }

    #[test]
    fn history_seed_is_bounded_and_avoids_duplicate_current_request() {
        let mut history = Vec::new();
        for index in 0..50 {
            history.push(ChatMessage::user(format!("history {index}")));
        }
        history.push(ChatMessage::user("current task"));
        let memory = SessionMemory::new(1, "current task", &history, Some("use Brave"));
        assert!(memory.messages().len() <= MAX_HISTORY_SEED);
        assert!(!memory
            .messages()
            .iter()
            .any(|message| message.text == "current task"));
        assert_eq!(memory.corrections().back().unwrap(), "use Brave");
    }

    #[test]
    fn verification_state_is_tracked() {
        let mut memory = SessionMemory::new(1, "task", &[], None);
        assert_eq!(memory.verification(), &VerificationState::NotVerified);
        memory.set_verification_failed("file is missing");
        assert!(memory.build_context().contains("last verification failed"));
        memory.set_verified("file exists", "README.md visible");
        match memory.verification() {
            VerificationState::Verified { summary, .. } => assert_eq!(summary, "file exists"),
            other => panic!("unexpected state: {other:?}"),
        }
    }
}
