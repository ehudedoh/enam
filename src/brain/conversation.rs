//! Conversation session state.
//!
//! AI provider integration arrives in its own milestone. Until a provider is
//! actually configured and available, requests are refused explicitly rather
//! than answered with a fabricated response.

use std::collections::VecDeque;
use std::fmt;

use crate::app::events::{ChatMessage, ProviderStatus};

/// Maximum number of messages retained in RAM for a session.
pub const MAX_HISTORY: usize = 200;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConversationError {
    ProviderNotConfigured,
    ResumeUnavailable,
}

impl fmt::Display for ConversationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ProviderNotConfigured => {
                write!(
                    f,
                    "No AI provider is configured. Configure a provider before sending a task."
                )
            }
            Self::ResumeUnavailable => {
                write!(f, "No active task can be resumed yet.")
            }
        }
    }
}

impl std::error::Error for ConversationError {}

pub struct Conversation {
    provider: ProviderStatus,
    history: VecDeque<ChatMessage>,
}

impl Default for Conversation {
    fn default() -> Self {
        Self::new()
    }
}

impl Conversation {
    pub fn new() -> Self {
        Self {
            provider: ProviderStatus::not_configured(),
            history: VecDeque::with_capacity(MAX_HISTORY),
        }
    }

    pub fn provider_status(&self) -> ProviderStatus {
        self.provider.clone()
    }

    pub fn history(&self) -> &VecDeque<ChatMessage> {
        &self.history
    }

    /// Record a message, keeping the session memory strictly bounded.
    pub fn record(&mut self, message: ChatMessage) {
        if self.history.len() >= MAX_HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(message);
    }

    /// Submit a new task. Without a configured provider this returns an
    /// explicit error; no synthetic assistant reply is generated.
    pub fn submit(&mut self, _task: &str) -> Result<String, ConversationError> {
        if !self.provider.available {
            return Err(ConversationError::ProviderNotConfigured);
        }
        // Provider execution will be implemented in the AI providers milestone.
        Err(ConversationError::ProviderNotConfigured)
    }

    pub fn resume(&mut self) -> Result<String, ConversationError> {
        Err(ConversationError::ResumeUnavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_conversation_reports_provider_unconfigured() {
        let conversation = Conversation::new();
        assert!(!conversation.provider_status().available);
        assert!(conversation
            .provider_status()
            .label
            .contains("No AI provider"));
    }

    #[test]
    fn history_is_bounded_to_maximum() {
        let mut conversation = Conversation::new();
        for index in 0..(MAX_HISTORY + 37) {
            conversation.record(ChatMessage::user(format!("message {index}")));
        }
        assert_eq!(conversation.history().len(), MAX_HISTORY);
        assert_eq!(conversation.history().front().unwrap().text, "message 37");
        assert_eq!(
            conversation.history().back().unwrap().text,
            format!("message {}", MAX_HISTORY + 36)
        );
    }

    #[test]
    fn submit_without_provider_is_an_explicit_error() {
        let mut conversation = Conversation::new();
        assert_eq!(
            conversation.submit("Open Firefox"),
            Err(ConversationError::ProviderNotConfigured)
        );
        assert!(conversation.history().is_empty());
    }

    #[test]
    fn resume_without_agent_is_an_explicit_error() {
        let mut conversation = Conversation::new();
        assert_eq!(
            conversation.resume(),
            Err(ConversationError::ResumeUnavailable)
        );
    }
}
