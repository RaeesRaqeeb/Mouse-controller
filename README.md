# Air Mouse · Gesture HCI

Control your computer's real cursor with one hand in front of a webcam.
Streamlit dashboard + OpenCV + MediaPipe Hands + a geometric gesture state machine + a 1€ filter.

Video demonstration : https://youtu.be/qNiediH1QSU
## Setup

Python 3.9 – 3.13 (whatever MediaPipe ships wheels for).

```bash
cd air-mouse
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py               # opens http://localhost:8501
```

Run the tests (no camera needed):

```bash
pip install pytest
python -m pytest -q
```

On first launch with MediaPipe ≥ 0.10.30 (Tasks API only), the app downloads the
7.8 MB `hand_landmarker.task` model into `models/`. If your network blocks it:

```bash
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## Permissions

### macOS
Permissions are granted to the **app that runs the server** (Terminal, iTerm, VS Code…), not to Python.

1. **Camera** — System Settings → Privacy & Security → Camera → enable your terminal.
   Streamlit opens the camera from a worker thread, which can't show the macOS prompt. If the feed
   stays black, trigger the prompt once from the main thread, then restart the server:
   `python -c "import cv2; cv2.VideoCapture(0).read()"`
2. **Accessibility** — System Settings → Privacy & Security → Accessibility → add/enable your terminal.
   Without it macOS silently ignores `pyautogui` moves and clicks; the sidebar shows a warning.
   Restart the terminal after toggling it.

### Windows
Settings → Privacy & security → Camera → allow desktop apps. No extra permission is needed for
`pyautogui`, but it can't control windows of apps running as Administrator unless the terminal is
also elevated.

### Linux
`pyautogui` needs an X11 session (pure Wayland is not supported) and `python3-tk`/`python3-dev`.
On GNOME XWayland the app rewrites the mutter xauth cookie onto `:0` so python-xlib can connect.
Click **Arm controls** or gestures stay visual-only (DISARMED).

## Phone camera (Linux)

Laptop webcam **index 0** stays the default. To use a phone instead, prefer a same-Wi‑Fi MJPEG/HTTP
stream (simplest on this setup). Device-path mode still works if you already run DroidCam or
scrcpy → v4l2loopback.

### Streamlit

1. Phone and PC on the **same Wi‑Fi** (avoid guest/client-isolation SSIDs).
2. On **Android**, install **IP Webcam** (or DroidCam):
   - IP Webcam → start the server → note the URL (often `http://192.168.x.x:8080`).
   - Open `/video` for the MJPEG feed: `http://PHONE_IP:8080/video`.
   - Use the rear or front camera in the phone app as you prefer.
3. Run the app: `streamlit run app.py`
4. Sidebar → **Camera source** → **Phone URL** → paste `http://PHONE_IP:8080/video`.
5. Leave **Laptop webcam** selected (index 0) to go back to the built-in camera.

**iOS (cheap path):** apps that expose an MJPEG/HTTP webcam URL (e.g. *IP Camera* / similar) work
the same way — paste that URL under **Phone URL**. Continuity Camera / USB tethering is OS-specific
and not required here.

### Headless / voice daemon

```bash
# one-shot headless session
AIR_MOUSE_CAMERA='http://PHONE_IP:8080/video' python headless_session.py
# or
python headless_session.py --camera 'http://PHONE_IP:8080/video'

# voice daemon inherits the env when it starts the session
export AIR_MOUSE_CAMERA='http://PHONE_IP:8080/video'
python voice_daemon.py
```

For the systemd user service from `./install_voice_daemon.sh`, add the same variable under
`[Service]`, then `systemctl --user daemon-reload && systemctl --user restart air-mouse-voice.service`.

### Optional: phone as `/dev/videoN`

If you already use **DroidCam** (creates a V4L2 device) or **scrcpy** + **v4l2loopback**:

1. Confirm the node: `ls /dev/video*`
2. Streamlit → **Camera source** → **Device path** → `/dev/video2` (example), **or**
   `python headless_session.py --camera /dev/video2`

## Gestures

| # | Hand pose | Action |
|---|-----------|--------|
| 1 | Index up, others curled | Move cursor |
| 2 | Quick index + thumb pinch | Left click (on release) |
| 3 | Index + thumb pinch held > 2.5 s | Click & drag (mouseDown → mouseUp on release) |
| 4 | Middle + thumb pinch with index up | Right click (0.6 s cooldown) |
| 5 | Peace sign (index + middle up) | Continuous vertical scroll: move hand up/down from where the pose started (further = faster) |
| 6 | All five fingers open | Pause: freeze cursor and drop any drag; pointing again glides the cursor to your hand |

### Knowing where your hand is while using other apps

- **Floating mini HUD** — a small always-on-top window (top-right of the screen) shows the camera
  view with a coloured border: state colour while tracking, **orange = out of box**, **red = no hand**.
  Close it with Esc, or turn it off in the sidebar.
- **Sound cues** — a "tink" when your index tip leaves the box, a "pop" when the hand is lost.
- The box maps 1:1 onto the screen; a small tolerance around it pins the cursor to the screen
  edge. Further out (or with the hand cut off by the camera frame) the FSM enters `OUT_OF_BOX`:
  the cursor freezes, unfinished pinches are cancelled and a drag is dropped after 0.5 s.

Tip: point with the thumb held out to the side (an "L" shape). Clicks are edge-triggered, so a
pinch only arms after the fingers have been clearly apart.

## Two-Hand v1

- Right hand controls mouse behavior:
  - Open hand -> move cursor
  - Thumb + index quick pinch -> left click; two quick separate pinches -> double-click
  - Thumb + index pinch held ~2.5 s -> drag / text select
  - Thumb + middle pinch -> right click
  - Thumb + ring pinch -> middle click
  - Index + middle close -> scroll
  - Closed fist -> pause

- Left hand controls system behavior:
  - Closed fist held ~1 s -> minimize focused window (Super+H); was previously unused on the left
  - OK sign -> toggle launcher
  - Peace sign -> unlock/lock volume slider
  - Shaka sign -> lock all hand controls
  - OK / circle then move left/right -> Super overview, then GNOME workspaces
  - Thumb + middle pinch with index up, then flick: index left → Ctrl+Tab (next tab); index right → Ctrl+Shift+Tab (previous). Vertical flick: up = previous, down = next
  - Open left hand, move left/right -> switch applications (Super+Tab held)
  - Both index fingers held in a clear X (~0.35 s) -> close current tab/window (Ctrl+W); open dual-hand use should not trigger this
  - Open hand after unlock -> adjust volume by thumb-index distance

### Current demo limitations

- The app starts **DISARMED**. Arm and disarm from the Streamlit sidebar (**Arm controls** / **Disarm controls**), which call `ControlGate.handle_voice(VOICE_ACTIVATE / VOICE_DEACTIVATE)`.
- **Voice is UI-arm + parse stub, not live speech.** `parse_voice_command` maps `Wake up buddy` / `sleep time buddy` to activate/deactivate. `VoiceCommandListener` only drains a deque that the camera loop never fills; there is no microphone thread and no offline grammar recognizer. Do not expect spoken wake/sleep to arm the live demo.
- `_debug_force_*` remain test-only overrides. Live frames classify poses from palm-normalised landmarks (`extract_features` / `FingerStateDetector`) with pinch hysteresis and discrete-gesture cooldowns.
- Linux system actions need X11 (`xdotool`) and PulseAudio (`pactl`). Missing tools are logged, not raised into the UI. Shaka lock is sticky until Disarm.

## Performance / Rust port

This repo is the **Python + MediaPipe / Streamlit** lab. A production-oriented rewrite lives in **[gesture-os-control-rs](https://github.com/RaeesRaqeeb/gesture-os-control-rs)** (headless daemon, Vosk wake/sleep, Wayland `uinput`, YOLO26 ONNX via ORT).

What actually improved speed vs quality (Precision 5540 / Quadro T2000 measurements):

- Most speed win is **YOLO + smaller input + CUDA ORT**, not “Rust vs Python” as a language.
- Fine-tuning (**4k+** frames) mainly improved **gesture quality / detect rate**, not FPS.
- Rust’s role: production plumbing (daemon, voice, Wayland uinput) and **in-process ONNX** without a Python landmarker subprocess.

| Change | What it fixed | Rough effect |
|--------|---------------|--------------|
| Rust shell (V4L2, engine, uinput) | Dropped Streamlit/UI; cleaner loop | Small overhead win; gesture math ~0 ms |
| MediaPipe still via Python worker | Same TFLite CPU path as here | No real FPS gain (~10–15) |
| YOLO26 + `ort` in-process | No Python IPC | Big when paired with imgsz/EP |
| imgsz 640 → 416/320 | Less compute | ~6 FPS → ~15–18 FPS (CPU) |
| Fine-tune 4k+ frames | Better tips/detect | Quality up; FPS ≈ same architecture |
| CUDA ORT (T2000) | Real GPU EP | ~40 ms CPU → ~12–15 ms GPU (~30 FPS live) |

Python+MediaPipe baseline on this laptop stays in the **~10–15 FPS** landmarker-bound range. For CUDA build/run and offline ORT benches, see the [Rust README](https://github.com/RaeesRaqeeb/gesture-os-control-rs#performance-what-actually-made-it-faster).

## Technical summary

```
webcam / phone URL /dev/videoN ─► flip ─► MediaPipe Hands (2 hands) ─► RoleAssigner
        ─► TwoHandGestureEngine (palm-normalised poses, 1€, ROI→screen)
        ─► ControlGate ─► OSController / LinuxSystemRouter
HUD/status use that same two-hand action stream (not the one-hand FSM).
```

- **Depth-invariant normalisation** — every pinch distance is divided by the palm scale
  `|wrist(0) − middle MCP(9)|`, a rigid bone segment, so a threshold of 0.26 means the same
  thing at 30 cm and at 1 m from the camera.
- **Topological finger states** — long fingers are open when `|wrist→tip| / |wrist→PIP| > 1.18`
  (closed below 1.06, hysteresis in between), which is rotation invariant. The thumb is open
  when its tip is more than 1.05 palm-lengths from the pinky MCP.
- **FSM** — `NO_HAND, OUT_OF_BOX, IDLE, TRACKING, PRE_CLICK, PINCH, DRAGGING, RIGHT_CLICK, SCROLLING, CLUTCH`.
  Priorities: clutch › active pinch › active right-click › new right-click › new pinch › scroll › tracking.
  A 0.2 s hand-loss grace keeps a drag alive through single dropped frames; a fist can't click
  because the index tip must reach ≥ 1 palm length from the wrist.
- **Anti-Heisenberg stabilisation** — while `pinch_ratio < threshold × 1.25` the cursor is frozen,
  so the finger flexion that makes the click never drags the pointer off a small button. Right
  clicks fire at the cursor position from 100 ms before the pinch.
- **Absolute mapping with glide** — after any freeze (pre-click, scroll, pause, leaving the box,
  losing the hand) the cursor resumes where it stopped and glides back onto the hand's absolute
  position (time constant 0.1 s) instead of jumping.
- **Pose debouncing** — a finger-pose change must persist 80 ms before it counts.
- **Scrolling** — rate control around the palm centroid where the peace sign started; displacement
  is measured in palm-lengths at the anchor, so moving closer to the camera doesn't scroll. On
  macOS scroll events are posted in pixels through Quartz for smooth scrolling.
- **1€ filter** (Casiez et al., CHI 2012) — `cutoff = min_cutoff + β·|ẋ|` on screen-pixel
  coordinates: heavy smoothing when the hand is still (no jitter), almost none during fast
  motion (no lag). Tune with the two sidebar sliders.
- **Fail-safe OS layer** — `pyautogui.FAILSAFE = False`, `PAUSE = 0`, every OS call is wrapped in
  `try/except`, and any Streamlit rerun or stop releases a held mouse button.

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI, camera loop, MediaPipe wrapper, HUD, OS controller |
| `camera_source.py` | Parse camera index / phone URL / `/dev/videoN` for UI and headless |
| `headless_session.py` | Voice-daemon session; `--camera` / `AIR_MOUSE_CAMERA` |
| `gestures.py` | Feature extraction, finger-state detector, gesture FSM (pure, testable) |
| `filters.py` | `LowPassFilter`, `OneEuroFilter` |
| `hud_window.py` | Floating always-on-top mini preview (separate process) |
| `run_air_mouse.command` | macOS launcher: venv, install, tests, permission checks, start |
| `tests/test_core.py` | 39 unit tests for filters and the FSM using synthetic hands |
| `.streamlit/config.toml` | Dark theme |
