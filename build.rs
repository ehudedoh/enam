use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/platform/pipewire_shim.c");
    println!("cargo:rustc-check-cfg=cfg(enam_have_spa_shim)");

    let mut include_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(output) = Command::new("pkg-config")
        .args(["--cflags-only-I", "libpipewire-0.3"])
        .output()
    {
        if output.status.success() {
            for flag in String::from_utf8_lossy(&output.stdout).split_whitespace() {
                if let Some(dir) = flag.strip_prefix("-I") {
                    if !dir.is_empty() {
                        let path = PathBuf::from(dir);
                        if !include_dirs.contains(&path) {
                            include_dirs.push(path);
                        }
                    }
                }
            }
        }
    }
    for fallback in ["/usr/include/spa-0.2", "/usr/local/include/spa-0.2"] {
        let path = PathBuf::from(fallback);
        if path.is_dir() && !include_dirs.contains(&path) {
            include_dirs.push(path);
        }
    }

    if !include_dirs
        .iter()
        .any(|dir| dir.join("spa/param/video/raw-utils.h").is_file())
    {
        // Without SPA headers the SPA POD shim is omitted. The Wayland
        // ScreenCast backend then reports a real unavailability reason instead
        // of failing the whole build.
        return;
    }

    let mut build = cc::Build::new();
    build
        .file("src/platform/pipewire_shim.c")
        .flag_if_supported("-std=gnu11");
    for dir in &include_dirs {
        build.include(dir);
    }
    build.compile("enam_pipewire_shim");
    println!("cargo:rustc-cfg=enam_have_spa_shim");
}
