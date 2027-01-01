//! Conversation session state.
//!
//! Provider execution is performed by the agent loop; this conversation store
//! owns bounded history and reports the real provider availability. Requests
//! are refused explicitly while no provider is available rather than answered
//! with a fabricated response.

use std::collections::VecDeque;

use crate::app::events::{ChatMessage, ProviderStatus};

/// Maximum number of messages retained in RAM for a session.
pub const MAX_HISTORY: usize = 200;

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

    /// Update the provider reported to the interface after real resolution.
    pub fn set_provider_status(&mut self, status: ProviderStatus) {
        self.provider = status;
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
    fn provider_status_updates_are_reported_truthfully() {
        let mut conversation = Conversation::new();
        conversation.set_provider_status(ProviderStatus {
            available: true,
            label: "test provider".to_string(),
        });
        assert!(conversation.provider_status().available);
        assert_eq!(conversation.provider_status().label, "test provider");
    }
}
