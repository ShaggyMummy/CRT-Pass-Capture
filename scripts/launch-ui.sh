#!/usr/bin/env bash
# One-tap launcher for the 7-inch DSI touchscreen.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-wayland}"
# SDL set_fullscreen covers wf-panel-pi on DSI-1. labwc rules only MoveToOutput.
export SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS="${SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS:-0}"
# squeekboard is a layer-shell surface; labwc window rules cannot move it.
pkill -x squeekboard >/dev/null 2>&1 || true
mkdir -p work
exec python -m crtpass ui -c config.pi.example.yaml --display labwc >> work/ui.log 2>&1
