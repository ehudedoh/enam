//! ENAM desktop assistant entry point.

use anyhow::{Context, Result};
use clap::Parser;
use enam::app::config::{default_config_path, ConfigStore};
use enam::control::InputBackend;
use enam::platform::PlatformCapabilities;
use enam::ui::run_application;

#[derive(Debug, Parser)]
#[command(
    name = "enam",
    version,
    about = "ENAM — native desktop AI assistant for Linux"
)]
struct Cli {
    /// Print configuration and window-backend capabilities, then exit.
    #[arg(long)]
    diagnostics: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let config_path = default_config_path().map_err(|err| anyhow::anyhow!(err))?;

    if cli.diagnostics {
        return print_diagnostics(&config_path);
    }

    let (store, warning) = ConfigStore::load_or_default(config_path);
    if let Some(warning) = &warning {
        eprintln!("ENAM configuration warning: {warning}");
    }
    run_application(store, warning.map(|err| err.to_string()))
}

fn print_diagnostics(config_path: &std::path::Path) -> Result<()> {
    gtk4::init().context("cannot initialize GTK4 (is a graphical display available?)")?;
    let display = gtk4::gdk::Display::default().context("no display is available")?;
    let capabilities = PlatformCapabilities::detect(&display);

    println!("ENAM {}", env!("CARGO_PKG_VERSION"));
    println!("Config: {}", config_path.display());
    println!("Window backend: {:?}", capabilities.backend);
    println!("Capabilities: {}", capabilities.summary());
    println!("Can position window: {}", capabilities.can_position);
    println!("Can stay above windows: {}", capabilities.can_keep_above);
    let monitors = enam::platform::monitor_geometries(&display);
    println!("Monitors: {}", monitors.len());
    for (index, (x, y, width, height)) in monitors.iter().enumerate() {
        println!("  [{index}] {width}x{height}+{x}+{y}");
    }
    println!(
        "Can restore saved position: {}",
        capabilities.can_persist_position
    );
    println!("Wayland session: {}", enam::platform::is_wayland_session());
    match enam::platform::x11_input::X11Input::connect() {
        Ok(backend) => {
            let input = backend.capabilities();
            println!("Input backend: {}", input.description);
            println!("Can inject pointer: {}", input.pointer);
            println!(
                "Can position pointer absolutely: {}",
                input.pointer_absolute
            );
            println!("Can inject keyboard: {}", input.keyboard);
            println!("Can inject text: {}", input.text_entry);
            println!("Can scroll horizontally: {}", input.horizontal_scroll);
        }
        Err(err) => {
            println!("Input backend: unavailable ({err})");
        }
    }
    match enam::platform::wayland_input::probe_wayland_portal() {
        Ok(probe) => {
            println!(
                "Wayland portal: available (RemoteDesktop interface version {})",
                probe.version
            );
            println!(
                "Wayland portal available devices: {} ({})",
                probe.available_device_types,
                enam::platform::wayland_input::describe_device_types(probe.available_device_types)
            );
            println!(
                "Wayland portal requests: {} ({})",
                enam::platform::wayland_input::requested_device_types(),
                enam::platform::wayland_input::describe_device_types(
                    enam::platform::wayland_input::requested_device_types()
                )
            );
        }
        Err(err) => {
            println!("Wayland portal: unavailable ({err})");
        }
    }
    Ok(())
}
