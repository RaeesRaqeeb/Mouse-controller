#!/bin/bash
# Air Mouse launcher (macOS): double-click in Finder.
# Creates .venv, installs requirements, runs the unit tests, checks Camera and
# Accessibility permissions, then starts Streamlit at http://localhost:8501.
# Output is mirrored to setup.log.

cd "$(dirname "$0")" || exit 1
exec > >(tee setup.log) 2>&1
set -e
trap 'echo; echo "!! Setup failed - see setup.log"; read -r -p "Press Enter to close..."' ERR

echo "== Air Mouse setup ($(date)) =="

PY=""
for c in python3.12 python3.11 python3.13 python3.10 /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    v=$("$c" -c 'import sys; print("%d%02d" % sys.version_info[:2])' 2>/dev/null || echo 0)
    if [ "$v" -ge 309 ] && [ "$v" -le 313 ]; then PY="$c"; break; fi
  fi
done
if [ -z "$PY" ]; then
  echo "No Python 3.9-3.13 found. Install one with: brew install python@3.12"
  read -r -p "Press Enter to close..."
  exit 1
fi
echo "Using $PY -> $("$PY" --version)"

[ -x .venv/bin/python ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "== Installing dependencies =="
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt pytest -q

echo "== Import check =="
python -c "import streamlit, cv2, mediapipe, pyautogui, numpy; print('imports OK | streamlit', streamlit.__version__, '| opencv', cv2.__version__, '| mediapipe', mediapipe.__version__, '| numpy', numpy.__version__)"

echo "== Unit tests =="
python -m pytest -q -p no:cacheprovider tests

echo "== Camera permission check =="
echo "If macOS asks whether Terminal may use the camera, click Allow."
trap - ERR
set +e
python tools_camera_check.py
CAM_STATUS=$?
set -e
if [ "$CAM_STATUS" -ne 0 ]; then
  echo
  echo "!! Terminal still cannot read the camera."
  echo "   Opening System Settings > Privacy & Security > Camera."
  echo "   Switch Terminal ON (choose 'Quit & Reopen' if asked), then double-click run_air_mouse.command again."
  echo "   If Terminal is not listed, run:  tccutil reset Camera com.apple.Terminal   and re-run this launcher."
  open "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera" || true
  read -r -p "Press Enter to close..."
  exit 1
fi

echo "== Accessibility check (needed to move the real cursor) =="
if python -c "import ctypes,sys; l=ctypes.cdll.LoadLibrary('/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices'); l.AXIsProcessTrusted.restype=ctypes.c_bool; sys.exit(0 if l.AXIsProcessTrusted() else 1)"; then
  echo "Accessibility OK"
else
  echo "!! Terminal does not have Accessibility access: the app will run but cannot move or click the cursor."
  echo "   Opening System Settings > Privacy & Security > Accessibility: switch Terminal ON, then re-run this launcher."
  open "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility" || true
fi

echo "== Starting Streamlit: http://localhost:8501  (Ctrl+C in this window to stop) =="
(sleep 4; open "http://localhost:8501") &
exec streamlit run app.py --server.port 8501 --server.headless true
