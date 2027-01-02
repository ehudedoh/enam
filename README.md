# ENAM

ENAM is a native GTK4 desktop assistant for Linux. It combines local speech
recognition and text input with real screen observation, verified multi-step
desktop automation, and a pluggable AI provider abstraction.

The application launches without a local LLM or cloud provider. It never
downloads large models automatically and contains no telemetry.

## Features

- **Floating Pill and expanded panel**: native GTK4 interface with all required
  states (`Idle`, `Listening`, `Processing`, `Observing`, `Acting`, `Waiting`,
  `Interrupted`, `Completed`, `Error`).
- **Audio**: real microphone capture with VAD, local Whisper transcription,
  and local interruptible speech playback through `speech-dispatcher`.
- **Screen vision**: real X11 or Wayland ScreenCast/PipeWire capture, adaptive
  observation policy, frame deduplication, and bounded memory.
- **Desktop control**: mouse and keyboard input through a central
  `ActionExecutor` with typed action validation, coordinate validation,
  permissions, cancellation, and user confirmation for sensitive actions.
- **Agent loop**: `OBSERVE → REASON → PLAN → VALIDATE → ACT → OBSERVE → VERIFY`
  with fresh-screen verification by an independent verifier prompt, bounded
  retries, bounded session memory, and context pruning.
- **Collaboration**: live voice and text steering, manual takeover/pause,
  emergency stop, safe resumption after re-observation, and temporary
  click-through visual annotations.
- **Providers**: Google Gemini cloud REST is the default provider, with local
  Ollama kept as an optional fallback. Both support structured JSON output,
  vision requests, streaming, explicit quota and connection errors, and prompt
  cancellation.
- **Privacy**: pointer/keyboard/text permissions and cloud screenshot consent
  are configurable in the expanded panel and stored in `config.json`. API keys
  are read only from environment variables, never stored in the config file.

## Requirements (Ubuntu 24.04 / Debian-based)

Runtime packages:

```bash
sudo apt install libgtk-4-1 libasound2t64 speech-dispatcher curl
```

Build packages:

```bash
sudo apt install build-essential pkg-config libgtk-4-dev libasound2-dev \
    libpipewire-0.3-dev libspa-0.2-dev
```

When `libpipewire-0.3-dev` and SPA headers are absent, the build still succeeds
and Wayland ScreenCast reports an explicit unavailability reason.

## Build and test

```bash
cargo fmt --check
cargo clippy --offline --all-targets --all-features -- -D warnings
cargo test --offline
cargo build --offline
```

The same checks are available through `make verify`. Release build:
`make release` or `cargo build --release`.

## Install

Per-user installation (default `~/.local`):

```bash
./packaging/install.sh
```

The script builds the release binary, installs `enam`, and adds a desktop
entry and icon under `~/.local/share`. Make sure `~/.local/bin` is on your
`PATH`, then launch `enam` from a terminal or your application launcher.

System-wide installation:

```bash
PREFIX=/usr/local sudo -E ./packaging/install.sh
```

With `PREFIX=/usr/local`, `sudo -E` preserves your Cargo environment; build as
your normal user and use `SKIP_BUILD=1` if needed. Uninstall with
`./packaging/uninstall.sh` (or the same `PREFIX`). Configuration and downloaded
models are kept.

## Local speech model

The application starts without a speech model; microphone transcription
reports a clear error until one is installed. Download explicitly:

```bash
enam --download-model base
```

Supported models: `tiny`, `base`, `small`, `tiny-q5_1`, `base-q5_1`,
`small-q5_1`. Models are stored in `$XDG_DATA_HOME/enam/models` or
`~/.local/share/enam/models`. A custom path can be set with
`audio.model_path` in the config file. Speech playback uses `spd-say`.

## AI providers

Configuration is stored at `$XDG_CONFIG_HOME/enam/config.json` or
`~/.config/enam/config.json` (owner-only permissions; secrets are not stored).
Run `enam --diagnostics` to inspect display, capture, audio, input, and provider
capabilities.

Provider settings under `"provider"` in `config.json`:

```json
{
  "provider": "gemini",
  "model": "gemini-3.5-flash-lite",
  "endpoint": null,
  "api_key_env": null,
  "temperature": 0.0,
  "max_output_tokens": 1024,
  "timeout_seconds": 120
}
```

- `"gemini"` is the default and uses the Gemini cloud API. Set `"model"` to a
  model available to your account, `"api_key_env"` to the environment variable
  containing your key (default `GEMINI_API_KEY`), and optionally `"endpoint"`.
  ENAM does not start or load local models in this mode.
- `"none"` disables AI reasoning.
- `"ollama"` is optional and uses a local Ollama server (default
  `http://127.0.0.1:11434`). Set `"model"` to an already installed model;
  ENAM checks `/api/tags` and refuses missing models instead of downloading
  them.
- `"auto"` prefers Gemini when a model and API key environment variable are
  configured, otherwise falls back to local Ollama.

Example:

```bash
export GEMINI_API_KEY="your-key-here"
enam --diagnostics
enam
```

With the default configuration, no `config.json` provider section is required
once `GEMINI_API_KEY` is exported. Keep the key in the environment only; it is
never written to the configuration file.

No credentials are written to disk or printed in logs or diagnostics.

## Controls and safety

- Drag the Floating Pill to move it; click the body to open the conversation
  panel. On Wayland, positioning is managed by the compositor.
- Push-to-talk: hold the microphone button, or click it in the panel to start
  and stop capture. Voice/text input during a running task steers the agent by
  cancelling the current run and re-planning from the new instruction.
- **Pause** (manual takeover) cancels automated input and leaves the task
  resumable. **Stop** interrupts the task immediately.
- **Resume** re-observes the desktop and starts a fresh run; old actions are
  never replayed.
- Pointer, keyboard and text-entry permissions default to granted and are
  remembered in `config.json`; sensitive or irreversible actions still always
  require explicit **Confirm** or **Decline** in the panel and are never
  blanket-approved.
- Emergency stop: press **Escape twice** within the configured interval
  (`emergency_stop.double_escape_ms`, default 600 ms) or press **Stop** in the
  Floating Pill. Emergency stop is independent of the AI provider.
- The panel exposes pointer, keyboard, and text-entry permission switches and
  the **Allow cloud screenshots** privacy switch. Changing these during a task
  pauses automation so the next run uses the new settings. With cloud
  screenshots disabled, Gemini receives no screen images and visual
  verification clearly reports that it is unavailable.

Temporary visual annotations drawn by the agent use real desktop coordinates,
cover the relevant monitors, pass pointer input through, and expire after a
bounded duration or when the task is stopped/dismissed.

## Configuration overview

`config.json` fields (all optional with defaults):

- `window`: `x`, `y`, `always_on_top`.
- `emergency_stop`: `double_escape_ms`.
- `vision`: `mode` (`low_resource`, `balanced`, `high_detail`),
  `max_frames`, `max_bytes`.
- `audio`: `input_device`, `language` (`english`, `french`), `model`,
  `model_path`, `max_buffer_seconds`, `whisper_threads`, `tts_enabled`.
- `provider`: see above.
- `permissions`: `pointer`, `keyboard`, `text_entry` booleans.
- `privacy`: `allow_cloud_vision` boolean.

## Troubleshooting

- `enam --diagnostics` prints the active window backend, monitors, input and
  capture backends, audio devices, and provider status.
- `enam --observe 5` performs a real observation session and prints frame
  statistics for diagnostics.
- Screen capture and input on Wayland use the XDG Desktop Portal. The first
  ScreenCast and RemoteDesktop use shows the system permission dialog; after
  acceptance, ENAM stores owner-only restore tokens in
  `portal_permissions.json` next to `config.json` and silently restores that
  authorization on later runs until you revoke it in the desktop privacy
  settings. On X11, capture uses `XGetImage`/XRandR and input uses XTEST.
