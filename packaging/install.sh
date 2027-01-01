#!/usr/bin/env bash
# Build and install ENAM for the current user (default prefix ~/.local).
# For a system-wide install use: PREFIX=/usr/local sudo -E ./packaging/install.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
DESTDIR="${DESTDIR:-}"
BINDIR="${BINDIR:-$PREFIX/bin}"
APPDIR="${APPDIR:-$PREFIX/share/applications}"
ICONDIR="${ICONDIR:-$PREFIX/share/icons/hicolor/scalable/apps}"
METADATADIR="${METADATADIR:-$PREFIX/share/metainfo}"

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
    echo "Building ENAM release binary…"
    (cd "$ROOT" && cargo build --release ${CARGO_FLAGS:-})
fi

TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
BINARY="${BINARY:-$TARGET_DIR/release/enam}"
if [[ ! -x "$BINARY" ]]; then
    echo "error: release binary not found at $BINARY (run without SKIP_BUILD=1 first)" >&2
    exit 1
fi

install -d "$DESTDIR$BINDIR" "$DESTDIR$APPDIR" "$DESTDIR$ICONDIR" \
    "$DESTDIR$METADATADIR"
install -m 0755 "$BINARY" "$DESTDIR$BINDIR/enam"
install -m 0644 "$ROOT/packaging/io.github.ehudedoh.enam.desktop" \
    "$DESTDIR$APPDIR/io.github.ehudedoh.enam.desktop"
install -m 0644 "$ROOT/packaging/io.github.ehudedoh.enam.svg" \
    "$DESTDIR$ICONDIR/io.github.ehudedoh.enam.svg"
install -m 0644 "$ROOT/packaging/io.github.ehudedoh.enam.metainfo.xml" \
    "$DESTDIR$METADATADIR/io.github.ehudedoh.enam.metainfo.xml"

if [[ -z "$DESTDIR" ]]; then
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "$APPDIR" >/dev/null 2>&1 || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache "$PREFIX/share/icons/hicolor" >/dev/null 2>&1 || true
    fi
    if command -v appstreamcli >/dev/null 2>&1; then
        appstreamcli refresh-cache --force >/dev/null 2>&1 || true
    fi
fi

echo "Installed ENAM:"
echo "  binary:   $DESTDIR$BINDIR/enam"
echo "  desktop:  $DESTDIR$APPDIR/io.github.ehudedoh.enam.desktop"
echo "  icon:     $DESTDIR$ICONDIR/io.github.ehudedoh.enam.svg"
echo "  metadata: $DESTDIR$METADATADIR/io.github.ehudedoh.enam.metainfo.xml"
if [[ "$PREFIX" == "$HOME/.local" && ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
    echo "Add ~/.local/bin to PATH to launch 'enam' from a terminal."
fi
echo "Optionally download a local speech model: enam --download-model base"
