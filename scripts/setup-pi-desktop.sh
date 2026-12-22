#!/usr/bin/env bash
# One-time Pi desktop setup: DSI-1 primary, CRT secondary, touchscreen launcher.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
python -m crtpass ui --install-desktop
echo "Reload the session (or reboot) so kanshi, wf-panel-pi and labwc pick up the new layout."
echo "Then tap CRT-Pass Capture on the touchscreen desktop or start menu."
