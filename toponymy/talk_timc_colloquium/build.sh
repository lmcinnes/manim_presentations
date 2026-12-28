#!/usr/bin/env bash
# Render this talk's scenes and export the deck into this folder.
# Usage: ./build.sh [-ql|-qm|-qh]   (default -qm). Needs the toponymy/ environment: cd toponymy && uv sync
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BASE="$(dirname "$HERE")"
VENV="${VENV:-$BASE/.venv}"
Q="${1:--qm}"
DECK="$HERE/toponymy_colloquium_720p.pptx"
cd "$BASE"  # renders share toponymy/media and toponymy/slides
"$VENV/bin/manim" "$Q" --progress_bar none "$HERE/colloquium_slides.py" $(cat "$HERE/scene_order.txt")
"$VENV/bin/manim-slides" convert --to pptx $(cat "$HERE/scene_order.txt") "$DECK"
echo "wrote $DECK (optional: python ../shrink_pptx.py \"$DECK\" for a smaller copy)"
