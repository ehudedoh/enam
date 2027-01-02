//! Persistent XDG Desktop Portal restore tokens.
//!
//! Wayland RemoteDesktop and ScreenCast sessions can ask the compositor to
//! remember approval across sessions using `persist_mode = 2` together with a
//! single-use `restore_token`. ENAM stores the latest tokens in an owner-only
//! JSON file alongside its configuration so the portal permission dialogs are
//! shown once and subsequent sessions restore silently. Revoking permission in
//! the desktop privacy settings invalidates the tokens and the portal prompts
//! again.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use serde::{Deserialize, Serialize};
use zbus::zvariant::{OwnedValue, Value};

/// File name used for portal restore tokens next to `config.json`.
pub const PORTAL_PERMISSIONS_FILENAME: &str = "portal_permissions.json";
/// Portal `persist_mode` value that keeps permission until explicitly revoked.
pub const RESTORE_PERSIST_MODE: u32 = 2;

/// Restore tokens returned by portal `Start` requests.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PortalPermissionTokens {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_desktop_restore_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_cast_restore_token: Option<String>,
}

impl PortalPermissionTokens {
    pub fn sanitized(self) -> Self {
        Self {
            remote_desktop_restore_token: self
                .remote_desktop_restore_token
                .filter(|token| !token.is_empty()),
            screen_cast_restore_token: self
                .screen_cast_restore_token
                .filter(|token| !token.is_empty()),
        }
    }
}

/// Errors loading or saving portal restore tokens.
#[derive(Debug)]
pub enum PortalPermissionError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Parse {
        path: PathBuf,
        message: String,
    },
    NoHomeDirectory,
}

impl fmt::Display for PortalPermissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(
                    f,
                    "cannot access portal permission state {}: {source}",
                    path.display()
                )
            }
            Self::Parse { path, message } => write!(
                f,
                "invalid portal permission state {}: {message}",
                path.display()
            ),
            Self::NoHomeDirectory => {
                write!(f, "cannot determine portal permission directory")
            }
        }
    }
}

impl std::error::Error for PortalPermissionError {}

/// Resolve the persistent portal restore-token file alongside `config.json`.
pub fn default_portal_permissions_path() -> Result<PathBuf, PortalPermissionError> {
    if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME") {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir)
                .join("enam")
                .join(PORTAL_PERMISSIONS_FILENAME));
        }
    }
    let home = std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .ok_or(PortalPermissionError::NoHomeDirectory)?;
    Ok(PathBuf::from(home)
        .join(".config")
        .join("enam")
        .join(PORTAL_PERMISSIONS_FILENAME))
}

/// Thread-safe handle to the persisted portal restore tokens.
///
/// Clones share state so the observation worker and desktop input executor
/// always consume and rotate the same single-use tokens.
#[derive(Clone)]
pub struct PortalPermissionStore {
    inner: Arc<Mutex<PortalPermissionTokens>>,
    path: Option<PathBuf>,
}

impl PortalPermissionStore {
    /// Load tokens from `path`, treating a missing file as an empty store.
    pub fn load(path: PathBuf) -> Result<Self, PortalPermissionError> {
        let tokens = match fs::read_to_string(&path) {
            Ok(contents) => {
                let tokens: PortalPermissionTokens =
                    serde_json::from_str(&contents).map_err(|err| {
                        PortalPermissionError::Parse {
                            path: path.clone(),
                            message: err.to_string(),
                        }
                    })?;
                tokens.sanitized()
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                PortalPermissionTokens::default()
            }
            Err(source) => {
                return Err(PortalPermissionError::Io {
                    path: path.clone(),
                    source,
                })
            }
        };
        Ok(Self {
            inner: Arc::new(Mutex::new(tokens)),
            path: Some(path),
        })
    }

    /// Load tokens, falling back to an empty persistent store on error.
    pub fn load_or_default(path: PathBuf) -> Self {
        match Self::load(path.clone()) {
            Ok(store) => store,
            Err(err) => {
                eprintln!("ENAM: ignoring unreadable portal permission state: {err}");
                Self {
                    inner: Arc::new(Mutex::new(PortalPermissionTokens::default())),
                    path: Some(path),
                }
            }
        }
    }

    /// Create a process-local store for tests or when no state path exists.
    pub fn in_memory() -> Self {
        Self::in_memory_with(PortalPermissionTokens::default())
    }

    pub fn in_memory_with(tokens: PortalPermissionTokens) -> Self {
        Self {
            inner: Arc::new(Mutex::new(tokens.sanitized())),
            path: None,
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn tokens(&self) -> PortalPermissionTokens {
        self.lock().clone()
    }

    pub fn remote_desktop_token(&self) -> Option<String> {
        self.lock().remote_desktop_restore_token.clone()
    }

    pub fn screen_cast_token(&self) -> Option<String> {
        self.lock().screen_cast_restore_token.clone()
    }

    /// Replace the RemoteDesktop restore token and persist it atomically.
    pub fn set_remote_desktop_token(
        &self,
        token: Option<String>,
    ) -> Result<(), PortalPermissionError> {
        self.update(|tokens| {
            tokens.remote_desktop_restore_token = token.filter(|value| !value.is_empty());
        })
    }

    /// Replace the ScreenCast restore token and persist it atomically.
    pub fn set_screen_cast_token(
        &self,
        token: Option<String>,
    ) -> Result<(), PortalPermissionError> {
        self.update(|tokens| {
            tokens.screen_cast_restore_token = token.filter(|value| !value.is_empty());
        })
    }

    fn lock(&self) -> MutexGuard<'_, PortalPermissionTokens> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn update(
        &self,
        mutate: impl FnOnce(&mut PortalPermissionTokens),
    ) -> Result<(), PortalPermissionError> {
        let mut tokens = self.lock();
        let previous = tokens.clone();
        mutate(&mut tokens);
        if *tokens == previous {
            return Ok(());
        }
        if let Some(path) = &self.path {
            write_tokens(path, &tokens)?;
        }
        Ok(())
    }
}

/// Process-wide store shared by the observation worker and input executor.
pub fn default_store() -> PortalPermissionStore {
    static DEFAULT: OnceLock<PortalPermissionStore> = OnceLock::new();
    DEFAULT
        .get_or_init(|| match default_portal_permissions_path() {
            Ok(path) => PortalPermissionStore::load_or_default(path),
            Err(err) => {
                eprintln!("ENAM: portal permission persistence unavailable: {err}");
                PortalPermissionStore::in_memory()
            }
        })
        .clone()
}

fn write_tokens(path: &Path, tokens: &PortalPermissionTokens) -> Result<(), PortalPermissionError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| PortalPermissionError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let json =
        serde_json::to_string_pretty(tokens).map_err(|err| PortalPermissionError::Parse {
            path: path.to_path_buf(),
            message: err.to_string(),
        })?;
    let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&tmp_path)
        .map_err(|source| PortalPermissionError::Io {
            path: tmp_path.clone(),
            source,
        })?;
    file.write_all(json.as_bytes())
        .and_then(|_| file.write_all(b"\n"))
        .and_then(|_| file.sync_all())
        .map_err(|source| PortalPermissionError::Io {
            path: tmp_path.clone(),
            source,
        })?;
    drop(file);
    fs::rename(&tmp_path, path).map_err(|source| PortalPermissionError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Add persistent-session options to portal selection options.
pub fn apply_persistence_options<'a>(
    options: &mut HashMap<&'static str, Value<'a>>,
    restore_token: Option<&'a str>,
) {
    options.insert("persist_mode", Value::from(RESTORE_PERSIST_MODE));
    if let Some(token) = restore_token.filter(|token| !token.is_empty()) {
        options.insert("restore_token", Value::from(token));
    }
}

/// Extract the single-use `restore_token` returned by a portal `Start` reply.
pub fn restore_token_from_results(
    results: &HashMap<String, OwnedValue>,
) -> Result<Option<String>, String> {
    let Some(value) = results.get("restore_token") else {
        return Ok(None);
    };
    let token = String::try_from(value.clone())
        .map_err(|err| format!("portal Start returned an invalid restore_token: {err}"))?;
    Ok(if token.is_empty() { None } else { Some(token) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir()
            .join(format!(
                "enam-portal-permissions-{}-{nanos}",
                std::process::id()
            ))
            .join(name)
    }

    #[test]
    fn tokens_roundtrip_with_owner_only_permissions() {
        let path = temp_path("portal.json");
        let store = PortalPermissionStore::load(path.clone()).unwrap();
        assert_eq!(store.tokens(), PortalPermissionTokens::default());

        store
            .set_remote_desktop_token(Some("remote-token-1".to_string()))
            .unwrap();
        store
            .set_screen_cast_token(Some("screen-token-1".to_string()))
            .unwrap();

        let reloaded = PortalPermissionStore::load(path.clone()).unwrap();
        assert_eq!(
            reloaded.remote_desktop_token().as_deref(),
            Some("remote-token-1")
        );
        assert_eq!(
            reloaded.screen_cast_token().as_deref(),
            Some("screen-token-1")
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn replacing_or_clearing_tokens_persists_rotation() {
        let path = temp_path("rotate.json");
        let store = PortalPermissionStore::load(path.clone()).unwrap();
        store
            .set_screen_cast_token(Some("first".to_string()))
            .unwrap();
        store
            .set_screen_cast_token(Some("second".to_string()))
            .unwrap();
        assert_eq!(
            PortalPermissionStore::load(path.clone())
                .unwrap()
                .screen_cast_token()
                .as_deref(),
            Some("second")
        );
        store.set_screen_cast_token(None).unwrap();
        assert_eq!(
            PortalPermissionStore::load(path.clone())
                .unwrap()
                .screen_cast_token(),
            None
        );
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn empty_tokens_are_ignored() {
        let store = PortalPermissionStore::in_memory();
        store.set_remote_desktop_token(Some(String::new())).unwrap();
        assert_eq!(store.remote_desktop_token(), None);
        store
            .set_remote_desktop_token(Some("valid".to_string()))
            .unwrap();
        assert_eq!(store.remote_desktop_token().as_deref(), Some("valid"));
    }

    #[test]
    fn persistence_options_request_revocation_based_memory_and_restore() {
        let mut options = HashMap::new();
        apply_persistence_options(&mut options, Some("restore-me"));
        assert_eq!(u32::try_from(options["persist_mode"].clone()).unwrap(), 2);
        assert_eq!(
            String::try_from(options["restore_token"].clone()).unwrap(),
            "restore-me"
        );

        let mut fresh = HashMap::new();
        apply_persistence_options(&mut fresh, None);
        assert_eq!(u32::try_from(fresh["persist_mode"].clone()).unwrap(), 2);
        assert!(!fresh.contains_key("restore_token"));
    }

    #[test]
    fn restore_token_is_read_from_start_results() {
        let mut results = HashMap::new();
        assert_eq!(restore_token_from_results(&results).unwrap(), None);
        results.insert(
            "restore_token".to_string(),
            OwnedValue::from(Value::from("fresh-token")),
        );
        assert_eq!(
            restore_token_from_results(&results).unwrap().as_deref(),
            Some("fresh-token")
        );
        results.insert(
            "restore_token".to_string(),
            OwnedValue::from(Value::from("")),
        );
        assert_eq!(restore_token_from_results(&results).unwrap(), None);
    }
}
