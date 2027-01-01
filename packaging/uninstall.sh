#!/usr/bin/env bash
# Remove a per-user (or PREFIX-selected) ENAM installation. Configuration and
# downloaded Whisper models are preserved; remove ~/.config/enam and
# ~/.local/share/enam manually if desired.
set -euo pipefail

PREFIX="${PREFIX:-$HOME/.local}"
DESTDIR="${DESTDIR:-}"
BINDIR="${BINDIR:-$PREFIX/bin}"
APPDIR="${APPDIR:-$PREFIX/share/applications}"
ICONDIR="${ICONDIR:-$PREFIX/share/icons/hicolor/scalable/apps}"
METADATADIR="${METADATADIR:-$PREFIX/share/metainfo}"

rm -f "$DESTDIR$BINDIR/enam" \
      "$DESTDIR$APPDIR/io.github.ehudedoh.enam.desktop" \
      "$DESTDIR$ICONDIR/io.github.ehudedoh.enam.svg" \
      "$DESTDIR$METADATADIR/io.github.ehudedoh.enam.metainfo.xml"
echo "Removed ENAM binaries and desktop entry."
