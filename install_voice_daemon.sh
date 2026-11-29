#!/bin/bash
# Install a user systemd service that keeps only the wake-word mic running.
# Interactive testing is still:  streamlit run app.py
set -euo pipefail
cd "$(dirname "$0")"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
PY="$(pwd)/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "Missing $PY — create the venv first."
  exit 1
fi
cat > "$UNIT_DIR/air-mouse-voice.service" <<EOF
[Unit]
Description=Air Mouse wake-word daemon
After=default.target

[Service]
Type=simple
WorkingDirectory=$(pwd)
ExecStart=$PY $(pwd)/voice_daemon.py
Restart=on-failure
RestartSec=3
Environment=DISPLAY=${DISPLAY:-:0}
Environment=XDG_RUNTIME_DIR=/run/user/$(id -u)
Environment=WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-wayland-0}

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now air-mouse-voice.service
echo "Voice daemon enabled. Say wake / wake up buddy to start control, sleep to stop."
echo "Status: systemctl --user status air-mouse-voice.service"
echo "Logs:   tail -f \"$(pwd)/os-control.log\""
echo "UI test remains: streamlit run app.py"
