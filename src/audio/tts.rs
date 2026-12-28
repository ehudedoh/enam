//! Local interruptible speech playback through speech-dispatcher (`spd-say`).
//!
//! Playback runs as a child process on a background waiter thread so the
//! engine and GTK interface remain responsive. Starting capture, pressing Stop,
//! or shutting down calls [`SpeechPlayer::stop`], which stops speech-dispatcher
//! output, kills the waiting client if necessary, and clears the active state.
//! This enables real barge-in and prevents the microphone from being opened
//! while ENAM is still speaking.

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use super::language::SpeechLanguage;

const TTS_COMMAND: &str = "spd-say";
const WAITER_POLL: Duration = Duration::from_millis(25);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TtsError {
    EmptyText,
    Unavailable(String),
    SpawnFailed(String),
}

impl fmt::Display for TtsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyText => f.write_str("cannot speak an empty response"),
            Self::Unavailable(command) => write!(
                f,
                "local text-to-speech command `{command}` is not available"
            ),
            Self::SpawnFailed(message) => {
                write!(f, "cannot start local speech playback: {message}")
            }
        }
    }
}

impl std::error::Error for TtsError {}

struct ActiveSpeech {
    id: u64,
    child: Child,
}

struct Shared {
    active: Mutex<Option<ActiveSpeech>>,
    generation: AtomicU64,
}

pub struct SpeechPlayer {
    enabled: bool,
    language: SpeechLanguage,
    command: PathBuf,
    shared: Arc<Shared>,
}

impl SpeechPlayer {
    pub fn new(language: SpeechLanguage, enabled: bool) -> Self {
        Self::with_command(language, enabled, PathBuf::from(TTS_COMMAND))
    }

    fn with_command(language: SpeechLanguage, enabled: bool, command: PathBuf) -> Self {
        Self {
            enabled,
            language,
            command,
            shared: Arc::new(Shared {
                active: Mutex::new(None),
                generation: AtomicU64::new(0),
            }),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn language(&self) -> SpeechLanguage {
        self.language
    }

    pub fn is_speaking(&self) -> bool {
        self.shared
            .active
            .lock()
            .map(|active| active.is_some())
            .unwrap_or(false)
    }

    /// Start speaking `text`. A previous utterance is interrupted first so
    /// responses never queue behind stale speech. Returns `Ok(false)` when
    /// local playback is disabled in configuration.
    pub fn speak(&self, text: &str) -> Result<bool, TtsError> {
        let text = text.trim();
        if text.is_empty() {
            return Err(TtsError::EmptyText);
        }
        if !self.enabled {
            return Ok(false);
        }
        self.stop();
        let mut child = Command::new(&self.command)
            .arg("-w")
            .arg("-l")
            .arg(self.language.code())
            .arg("--")
            .arg(text)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| {
                if err.kind() == std::io::ErrorKind::NotFound {
                    TtsError::Unavailable(self.command.display().to_string())
                } else {
                    TtsError::SpawnFailed(err.to_string())
                }
            })?;
        if let Some(stderr) = child.stderr.take() {
            // Drain the pipe in the background so a verbose daemon error never
            // blocks the child process. Errors are only diagnostic here.
            let _ = thread::Builder::new()
                .name("enam-tts-stderr".to_string())
                .spawn(move || {
                    let mut sink = std::io::sink();
                    let _ = std::io::copy(&mut std::io::BufReader::new(stderr), &mut sink);
                });
        }
        let id = self.shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
        if let Ok(mut active) = self.shared.active.lock() {
            *active = Some(ActiveSpeech { id, child });
        }
        let shared = Arc::clone(&self.shared);
        let _ = thread::Builder::new()
            .name("enam-tts-waiter".to_string())
            .spawn(move || loop {
                thread::sleep(WAITER_POLL);
                let Ok(mut active) = shared.active.lock() else {
                    break;
                };
                let finished = match active.as_mut() {
                    Some(speech) if speech.id == id => match speech.child.try_wait() {
                        Ok(Some(_)) | Err(_) => true,
                        Ok(None) => false,
                    },
                    // Another utterance replaced this one, or playback already
                    // stopped. This waiter must not disturb newer state.
                    _ => break,
                };
                if finished {
                    *active = None;
                    break;
                }
            });
        Ok(true)
    }

    /// Interrupt any active playback and stop speech-dispatcher output.
    pub fn stop(&self) {
        let active = self
            .shared
            .active
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());
        if let Some(mut active) = active {
            // Ask speech-dispatcher to stop the queued/current message, then
            // reap the waiting client even if the daemon does not answer.
            let _ = self.send_stop_signal();
            let _ = active.child.kill();
            let _ = active.child.wait();
        }
    }

    fn send_stop_signal(&self) -> std::io::Result<()> {
        let mut command = Command::new(&self.command);
        command
            .arg("-S")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = command.spawn()?;
        // Never let an unresponsive daemon block the engine on barge-in.
        for _ in 0..20 {
            if child.try_wait()?.is_some() {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(10));
        }
        let _ = child.kill();
        let _ = child.wait();
        Ok(())
    }
}

impl Drop for SpeechPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Check whether a local speech-dispatcher client is runnable.
pub fn local_tts_available() -> Result<String, TtsError> {
    let output = Command::new(TTS_COMMAND)
        .arg("-v")
        .stdin(Stdio::null())
        .output()
        .map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                TtsError::Unavailable(TTS_COMMAND.to_string())
            } else {
                TtsError::SpawnFailed(err.to_string())
            }
        })?;
    if !output.status.success() {
        return Err(TtsError::Unavailable(format!(
            "`{TTS_COMMAND} -v` exited with {}",
            output.status
        )));
    }
    let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
    Ok(if version.is_empty() {
        TTS_COMMAND.to_string()
    } else {
        version
    })
}

/// Resolve an executable argument for tests and diagnostics without printing
/// any command output.
pub fn command_path_exists(command: &Path) -> bool {
    command.is_file()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("enam-tts-{label}-{}-{nonce}", std::process::id()))
    }

    #[cfg(unix)]
    fn write_script(dir: &Path, name: &str, content: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        fs::write(&path, content).unwrap();
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o700);
        fs::set_permissions(&path, permissions).unwrap();
        path
    }

    #[test]
    fn disabled_player_does_not_spawn_command() {
        let player = SpeechPlayer::with_command(
            SpeechLanguage::English,
            false,
            PathBuf::from("/nonexistent/spd-say"),
        );
        assert_eq!(player.speak("Hello"), Ok(false));
        assert!(!player.is_speaking());
    }

    #[test]
    fn empty_text_is_rejected() {
        let player = SpeechPlayer::new(SpeechLanguage::French, true);
        assert_eq!(player.speak("   "), Err(TtsError::EmptyText));
    }

    #[test]
    fn missing_command_reports_unavailable() {
        let player = SpeechPlayer::with_command(
            SpeechLanguage::French,
            true,
            PathBuf::from("/nonexistent/enam-spd-say"),
        );
        assert!(matches!(
            player.speak("Bonjour"),
            Err(TtsError::Unavailable(_))
        ));
        assert!(!player.is_speaking());
    }

    #[cfg(unix)]
    #[test]
    fn active_playback_can_be_interrupted_and_requests_daemon_stop() {
        let dir = temp_dir("interrupt");
        fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("stopped");
        let script = write_script(
            &dir,
            "fake-spd-say",
            &format!(
                "#!/bin/sh\nif [ \"$1\" = \"-S\" ]; then\n  echo stop > \"{}\"\n  exit 0\nfi\nexec sleep 30\n",
                marker.display()
            ),
        );
        let player = SpeechPlayer::with_command(SpeechLanguage::English, true, script);
        assert_eq!(player.speak("Hello there"), Ok(true));
        let deadline = Instant::now() + Duration::from_secs(1);
        while !player.is_speaking() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(player.is_speaking());
        let started = Instant::now();
        player.stop();
        assert!(!player.is_speaking());
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(marker.is_file());
        // Stopping again is safe.
        player.stop();
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn starting_new_speech_replaces_previous_one() {
        let dir = temp_dir("replace");
        fs::create_dir_all(&dir).unwrap();
        let script = write_script(
            &dir,
            "fake-spd-say",
            "#!/bin/sh\nif [ \"$1\" = \"-S\" ]; then exit 0; fi\nexec sleep 30\n",
        );
        let player = SpeechPlayer::with_command(SpeechLanguage::French, true, script);
        assert_eq!(player.speak("Premier"), Ok(true));
        thread::sleep(Duration::from_millis(30));
        assert_eq!(player.speak("Deuxième"), Ok(true));
        assert!(player.is_speaking());
        player.stop();
        assert!(!player.is_speaking());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn command_path_helper_checks_file_presence() {
        assert!(command_path_exists(Path::new("/bin/sh")));
        assert!(!command_path_exists(Path::new("/definitely/missing")));
    }
}
