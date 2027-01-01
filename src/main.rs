//! ENAM desktop assistant entry point.

use std::io::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use enam::app::config::{default_config_path, AudioConfig, ConfigStore};
use enam::audio::{
    default_model_dir, download_model, list_input_devices, local_tts_available, model_status,
    WhisperModelSize,
};
use enam::control::cancellation::CancellationToken;
use enam::control::InputBackend;
use enam::platform::PlatformCapabilities;
use enam::ui::run_application;
use enam::vision::capture::CaptureTarget;
use enam::vision::observation::{ObservationConfig, ObservationSession, ObservationStopReason};
use enam::vision::runtime::connect_preferred_source;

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
    /// Genuinely observe the desktop for this many seconds and print events.
    #[arg(long, value_name = "SECONDS", value_parser = parse_observe_seconds)]
    observe: Option<u64>,
    /// Explicitly download and validate a local Whisper model, showing progress.
    #[arg(long, value_name = "SIZE")]
    download_model: Option<WhisperModelSize>,
}

fn parse_observe_seconds(value: &str) -> std::result::Result<u64, String> {
    let seconds: u64 = value
        .parse()
        .map_err(|_| "SECONDS must be a positive integer".to_string())?;
    if !(1..=3600).contains(&seconds) {
        return Err("SECONDS must be between 1 and 3600".to_string());
    }
    Ok(seconds)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let config_path = default_config_path().map_err(|err| anyhow::anyhow!(err))?;

    if let Some(size) = cli.download_model {
        return download_whisper_model(size);
    }

    if cli.diagnostics {
        let (store, warning) = ConfigStore::load_or_default(config_path.clone());
        if let Some(warning) = warning {
            println!("Configuration warning: {warning}");
        }
        return print_diagnostics(
            &config_path,
            &store.config().audio,
            &store.config().provider,
        );
    }

    let (store, warning) = ConfigStore::load_or_default(config_path);
    if let Some(warning) = &warning {
        eprintln!("ENAM configuration warning: {warning}");
    }
    if let Some(seconds) = cli.observe {
        let observation = store.config().vision.observation_config();
        return observe_desktop(observation, seconds);
    }
    run_application(store, warning.map(|err| err.to_string()))
}

fn observe_desktop(config: ObservationConfig, seconds: u64) -> Result<()> {
    let cancel = CancellationToken::new();
    let source = connect_preferred_source(CaptureTarget::PrimaryMonitor, &cancel)
        .map_err(|err| anyhow::anyhow!("cannot start screen observation: {err}"))?;
    let mut session = ObservationSession::new(source, config)
        .map_err(|err| anyhow::anyhow!("invalid observation configuration: {err}"))?;
    let started_event = session.started_event();
    println!("{}", started_event.kind.summary());

    let started = Instant::now();
    let duration = Duration::from_secs(seconds);
    let mut capture_failed = false;
    loop {
        let elapsed = started.elapsed();
        if elapsed >= duration {
            if let Some(event) = session.stop(elapsed, ObservationStopReason::Requested) {
                println!(
                    "[{:>6.2}s] {}",
                    event.elapsed.as_secs_f64(),
                    event.kind.summary()
                );
            }
            break;
        }
        let next = session.next_capture_at();
        if elapsed < next {
            let until_due = next - elapsed;
            let until_end = duration.saturating_sub(elapsed);
            let wait = until_due
                .min(until_end)
                .min(Duration::from_millis(50))
                .max(Duration::from_millis(1));
            std::thread::sleep(wait);
            continue;
        }
        let timeout = duration
            .saturating_sub(elapsed)
            .min(Duration::from_millis(100));
        let events = session.poll_if_due(timeout, elapsed);
        for event in &events {
            println!(
                "[{:>6.2}s] {}",
                event.elapsed.as_secs_f64(),
                event.kind.summary()
            );
        }
        if session.is_stopped() {
            capture_failed = matches!(
                session.stop_reason(),
                Some(ObservationStopReason::CaptureError(_))
            );
            break;
        }
    }
    let stats = session.stats();
    println!(
        "Observation summary: captured {}, accepted {}, duplicate {}, rejected {}, encoded {} bytes, queue {} frame(s)/{} bytes",
        stats.frames_captured,
        stats.frames_accepted,
        stats.duplicate_frames,
        stats.rejected_frames,
        stats.encoded_bytes,
        stats.queue_frames,
        stats.queue_bytes
    );
    if capture_failed {
        anyhow::bail!("screen observation stopped after a capture error");
    }
    Ok(())
}

fn download_whisper_model(size: WhisperModelSize) -> Result<()> {
    let directory = default_model_dir().map_err(|err| anyhow::anyhow!(err))?;
    println!("Whisper model: {size} ({})", size.description());
    println!("Destination: {}", directory.display());
    let mut last_percent = u32::MAX;
    let mut last_megabytes = u64::MAX;
    let path = download_model(size, &directory, |progress| {
        let percent = (progress.fraction() * 100.0) as u32;
        let megabyte = 1_000_000u64;
        let downloaded_mb = progress.downloaded_bytes / megabyte;
        if percent != last_percent || downloaded_mb != last_megabytes {
            last_percent = percent;
            last_megabytes = downloaded_mb;
            print!(
                "\rDownloading: {percent:>3}% ({:.1}/{:.1} MB)",
                progress.downloaded_bytes as f64 / megabyte as f64,
                progress.estimated_total_bytes as f64 / megabyte as f64
            );
            let _ = std::io::stdout().flush();
        }
    })
    .map_err(|err| anyhow::anyhow!(err))?;
    println!("\nModel ready: {}", path.display());
    Ok(())
}

fn print_diagnostics(
    config_path: &Path,
    audio: &AudioConfig,
    provider: &enam::brain::provider::ProviderConfig,
) -> Result<()> {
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
    println!("Audio language: {}", audio.language);
    println!("Audio buffer: {} s", audio.max_buffer_seconds);
    match list_input_devices() {
        Ok(devices) => {
            println!("Audio input devices: {}", devices.len());
            for device in &devices {
                let marker = if device.is_default { " (default)" } else { "" };
                println!("  - {}{}", device.name, marker);
            }
            if let Some(selected) = &audio.input_device {
                let available = devices.iter().any(|device| device.name == *selected);
                println!(
                    "Selected input: {} ({})",
                    selected,
                    if available { "available" } else { "not found" }
                );
            } else {
                println!("Selected input: system default");
            }
        }
        Err(err) => println!("Audio input devices: unavailable ({err:#})"),
    }
    match model_status(audio.model, audio.model_path.as_deref()) {
        Ok(status) => {
            println!(
                "Whisper model: {} ({}) -> {}",
                status.size,
                status.size.description(),
                status.detail
            );
            println!("Whisper model path: {}", status.path.display());
            println!("Whisper model loading: lazy (only on first transcription)");
            println!("Whisper threads: {}", audio.whisper_threads);
        }
        Err(err) => println!("Whisper model: unavailable ({err})"),
    }
    println!("Speech recognition language: {}", audio.language);
    match local_tts_available() {
        Ok(version) => println!("Local TTS (spd-say): available ({version})"),
        Err(err) => println!("Local TTS (spd-say): unavailable ({err})"),
    }
    println!("TTS enabled: {}", audio.tts_enabled);
    println!("AI provider selection: {}", provider.provider.label());
    println!(
        "AI provider endpoint: {}",
        provider.endpoint.as_deref().unwrap_or("(default)")
    );
    println!(
        "AI provider model: {}",
        provider.model.as_deref().unwrap_or("(auto/none)")
    );
    match provider.validate() {
        Ok(()) => {
            let (_, status) = enam::brain::provider::provider_status(provider);
            println!(
                "AI provider status: {} ({})",
                if status.available {
                    "available"
                } else {
                    "unavailable"
                },
                status.label
            );
        }
        Err(err) => println!("AI provider configuration: invalid ({err})"),
    }

    match enam::platform::x11_capture::probe_x11_capture() {
        Ok(probe) => {
            println!(
                "X11 screen capture: connected ({} monitor(s), {}x{}+{}+{})",
                probe.monitors.len(),
                probe.default_rect.width,
                probe.default_rect.height,
                probe.default_rect.x,
                probe.default_rect.y
            );
            println!(
                "X11 native capture session: {}",
                if probe.real_x11_session {
                    "available"
                } else {
                    "unavailable (Wayland/XWayland; use Wayland ScreenCast)"
                }
            );
        }
        Err(err) => {
            println!("X11 screen capture: unavailable ({err})");
        }
    }
    match enam::platform::wayland_capture::probe_wayland_screencast() {
        Ok(probe) => {
            println!(
                "Wayland ScreenCast portal: available (interface version {})",
                probe.portal_version
            );
            println!(
                "Wayland ScreenCast sources: {} ({})",
                probe.available_source_types,
                enam::platform::wayland_capture::describe_screencast_source_types(
                    probe.available_source_types
                )
            );
            println!(
                "Wayland ScreenCast cursor modes: {} ({})",
                probe.available_cursor_modes,
                enam::platform::wayland_capture::describe_cursor_modes(
                    probe.available_cursor_modes
                )
            );
            println!(
                "PipeWire runtime: {} ({})",
                if probe.pipewire_available {
                    "available"
                } else {
                    "unavailable"
                },
                probe.pipewire_detail
            );
            println!(
                "SPA video POD shim: {}",
                if probe.spa_shim_available {
                    "compiled"
                } else {
                    "not compiled"
                }
            );
        }
        Err(err) => {
            println!("Wayland ScreenCast portal: unavailable ({err})");
        }
    }
    Ok(())
}
