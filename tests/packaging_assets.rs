use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

fn repo(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn temp_stage(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let id = COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "enam-packaging-{label}-{}-{nanos}-{id}",
        std::process::id()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

#[test]
fn desktop_entry_icon_and_metadata_are_consistent() {
    let desktop = fs::read_to_string(repo("packaging/io.github.ehudedoh.enam.desktop")).unwrap();
    for expected in [
        "[Desktop Entry]",
        "Type=Application",
        "Name=ENAM",
        "Exec=enam",
        "Icon=io.github.ehudedoh.enam",
        "Categories=Utility;",
        "StartupWMClass=io.github.ehudedoh.enam",
    ] {
        assert!(desktop.contains(expected), "missing {expected}");
    }

    let icon = fs::read_to_string(repo("packaging/io.github.ehudedoh.enam.svg")).unwrap();
    assert!(icon.contains("xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(icon.contains("<svg"));
    assert!(icon.contains("</svg>"));

    let metainfo =
        fs::read_to_string(repo("packaging/io.github.ehudedoh.enam.metainfo.xml")).unwrap();
    assert!(metainfo.contains("<id>io.github.ehudedoh.enam</id>"));
    assert!(metainfo
        .contains("<launchable type=\"desktop-id\">io.github.ehudedoh.enam.desktop</launchable>"));
    assert!(metainfo.contains("<binary>enam</binary>"));
}

#[test]
fn install_scripts_are_executable_and_syntactically_valid() {
    for script in ["packaging/install.sh", "packaging/uninstall.sh"] {
        let path = repo(script);
        let metadata = fs::metadata(&path).unwrap();
        assert!(
            !metadata.permissions().readonly(),
            "{script} must be writable"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_ne!(
                metadata.permissions().mode() & 0o111,
                0,
                "{script} must be executable"
            );
        }
        let status = Command::new("bash").arg("-n").arg(&path).status().unwrap();
        assert!(status.success(), "{script} has a syntax error");
    }
}

#[test]
fn install_and_uninstall_stage_expected_files() {
    let stage = temp_stage("stage");
    let fake_binary = stage.join("fake-enam");
    fs::write(&fake_binary, b"#!/bin/sh\nexit 0\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&fake_binary, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let dest = stage.join("root");

    let install = Command::new(repo("packaging/install.sh"))
        .env("SKIP_BUILD", "1")
        .env("BINARY", &fake_binary)
        .env("DESTDIR", &dest)
        .env("PREFIX", "/usr")
        .output()
        .unwrap();
    assert!(
        install.status.success(),
        "install failed: {}",
        String::from_utf8_lossy(&install.stderr)
    );

    let installed_binary = dest.join("usr/bin/enam");
    let installed_desktop = dest.join("usr/share/applications/io.github.ehudedoh.enam.desktop");
    let installed_icon =
        dest.join("usr/share/icons/hicolor/scalable/apps/io.github.ehudedoh.enam.svg");
    let installed_metadata = dest.join("usr/share/metainfo/io.github.ehudedoh.enam.metainfo.xml");
    for file in [
        &installed_binary,
        &installed_desktop,
        &installed_icon,
        &installed_metadata,
    ] {
        assert!(file.is_file(), "missing installed file {}", file.display());
    }
    assert_eq!(
        fs::read(&installed_binary).unwrap(),
        fs::read(&fake_binary).unwrap()
    );

    let uninstall = Command::new(repo("packaging/uninstall.sh"))
        .env("DESTDIR", &dest)
        .env("PREFIX", "/usr")
        .output()
        .unwrap();
    assert!(
        uninstall.status.success(),
        "uninstall failed: {}",
        String::from_utf8_lossy(&uninstall.stderr)
    );
    for file in [
        &installed_binary,
        &installed_desktop,
        &installed_icon,
        &installed_metadata,
    ] {
        assert!(!file.exists(), "file was not removed: {}", file.display());
    }

    let _ = fs::remove_dir_all(stage);
}

#[test]
fn documentation_covers_build_install_and_safety_controls() {
    let readme = fs::read_to_string(repo("README.md")).unwrap();
    for expected in [
        "## Build and test",
        "## Install",
        "--download-model",
        "--diagnostics",
        "--observe",
        "GEMINI_API_KEY",
        "Ollama",
        "Allow cloud screenshots",
        "Escape twice",
        "permissions",
        "privacy",
    ] {
        assert!(readme.contains(expected), "README is missing {expected}");
    }
    let makefile = fs::read_to_string(repo("Makefile")).unwrap();
    assert!(makefile.contains("verify: fmt check-clippy test build"));
}
