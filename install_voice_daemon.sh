#!/bin/bash
# Install a user service so the wake-word mic starts at login/boot.
# Interactive testing is still:  streamlit run app.py
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
PY="$ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "Missing $PY — create the venv first."
  exit 1
fi

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
AUTO_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/autostart"
mkdir -p "$UNIT_DIR" "$AUTO_DIR"

# WorkingDirectory must not be quoted (systemd treats quotes as part of the path).
# ExecStart must quote each argv when the path contains spaces (else 203/EXEC).
cat > "$UNIT_DIR/air-mouse-voice.service" <<EOF
[Unit]
Description=Air Mouse wake-word daemon
After=graphical-session.target pipewire.service
Wants=pipewire.service

[Service]
Type=simple
WorkingDirectory=$ROOT
ExecStart="$PY" "$ROOT/voice_daemon.py"
Restart=always
RestartSec=5
Environment=DISPLAY=${DISPLAY:-:0}
Environment=XDG_RUNTIME_DIR=/run/user/$(id -u)
Environment=WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-wayland-0}
# Optional phone camera, e.g. Environment=AIR_MOUSE_CAMERA=http://192.168.1.20:8080/video
# Environment=AIR_MOUSE_CAMERA=0

[Install]
WantedBy=default.target
EOF

cat > "$AUTO_DIR/air-mouse-voice.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Air Mouse Voice Daemon
Comment=Listen for wake/sleep and start hands-free mouse control
Exec="$PY" "$ROOT/voice_daemon.py"
X-GNOME-Autostart-enabled=true
Terminal=false
EOF

loginctl enable-linger "$USER" >/dev/null 2>&1 || true
systemctl --user daemon-reload
systemctl --user enable air-mouse-voice.service
systemctl --user restart air-mouse-voice.service
sleep 1
systemctl --user --no-pager --full status air-mouse-voice.service || true
echo
echo "Voice daemon is set to start whenever you log in (and at boot if linger is on)."
echo "Say wake / wake up buddy to start control, sleep to stop."
echo "Logs: tail -f \"$ROOT/os-control.log\""
echo "UI test remains: streamlit run app.py"
