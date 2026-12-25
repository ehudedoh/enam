//! Safety mechanisms that do not depend on the AI model.
//!
//! The emergency stop path must always be available: a global double-Escape
//! gesture, the Floating Pill stop button, and immediate cancellation of any
//! running action.

pub mod emergency_stop;
