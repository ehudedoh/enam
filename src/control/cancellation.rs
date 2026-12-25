//! Event-driven cooperative cancellation for desktop actions.
//!
//! A cancellation token is cloned into whichever worker is executing a task.
//! Long-running steps check it between input events, and waits block on a
//! condition variable so cancellation wakes them immediately.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Marker returned when work was interrupted through its cancellation token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

struct CancelInner {
    cancelled: AtomicBool,
    wait_lock: Mutex<()>,
    wait_signal: Condvar,
}

/// Cheaply cloneable cooperative cancellation handle.
#[derive(Clone)]
pub struct CancellationToken {
    inner: Arc<CancelInner>,
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancelInner {
                cancelled: AtomicBool::new(false),
                wait_lock: Mutex::new(()),
                wait_signal: Condvar::new(),
            }),
        }
    }

    /// Request cancellation and wake any thread waiting on this token.
    pub fn cancel(&self) {
        if !self.inner.cancelled.swap(true, Ordering::SeqCst) {
            let _guard = self
                .inner
                .wait_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.inner.wait_signal.notify_all();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::SeqCst)
    }

    pub fn check(&self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }

    /// Sleep for `duration` unless cancellation is requested. Returns `true`
    /// when the full duration elapsed, or `false` when cancelled.
    pub fn wait_timeout(&self, duration: Duration) -> bool {
        if self.is_cancelled() {
            return false;
        }
        let guard = self
            .inner
            .wait_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (guard, _) = self
            .inner
            .wait_signal
            .wait_timeout_while(guard, duration, |_| !self.is_cancelled())
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        drop(guard);
        !self.is_cancelled()
    }
}

impl std::fmt::Debug for CancellationToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancellationToken")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn new_token_is_not_cancelled() {
        let token = CancellationToken::new();
        assert!(!token.is_cancelled());
        assert_eq!(token.check(), Ok(()));
    }

    #[test]
    fn cancel_is_visible_to_all_clones() {
        let token = CancellationToken::new();
        let clone = token.clone();
        token.cancel();
        assert!(token.is_cancelled());
        assert!(clone.is_cancelled());
        assert_eq!(clone.check(), Err(Cancelled));
    }

    #[test]
    fn wait_timeout_elapses_when_not_cancelled() {
        let token = CancellationToken::new();
        let start = Instant::now();
        assert!(token.wait_timeout(Duration::from_millis(15)));
        assert!(start.elapsed() >= Duration::from_millis(10));
    }

    #[test]
    fn cancel_wakes_waiting_thread_immediately() {
        let token = CancellationToken::new();
        let waker = token.clone();
        let thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            waker.cancel();
        });
        let start = Instant::now();
        assert!(!token.wait_timeout(Duration::from_secs(5)));
        assert!(start.elapsed() < Duration::from_secs(2));
        thread.join().unwrap();
    }

    #[test]
    fn wait_after_cancel_returns_immediately() {
        let token = CancellationToken::new();
        token.cancel();
        assert!(!token.wait_timeout(Duration::from_secs(5)));
    }
}
