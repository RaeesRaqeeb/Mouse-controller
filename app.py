"""
Air Mouse · Gesture HCI — Streamlit front-end and live CV pipeline.

Pipeline per frame:
    camera (index / phone URL / /dev/videoN) -> horizontal flip -> MediaPipe Hands (up to 2 hands)
           -> RoleAssigner -> TwoHandGestureEngine (palm-normalised poses + ROI map)
           -> ControlGate -> OSController / LinuxSystemRouter
           -> HUD overlay follows the same two-hand action stream

    Run:  streamlit run app.py
"""

from __future__ import annotations

import os
import platform
import queue
import shutil
from collections import deque
from datetime import datetime
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

# Streamlit runs this script on a worker thread. On macOS, OpenCV's AVFoundation
# backend tries to show the Camera permission prompt from that thread, which
# cannot work and can hang the capture. Skip that request here: the permission
# has to be granted once from the main thread (run_air_mouse.command does this).
os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")

import cv2  # noqa: E402
import numpy as np
import streamlit as st

from camera_source import (
    CameraSource,
    format_camera_source,
    is_network_source,
    parse_camera_source,
)
from control_gate import ControlGate, VoiceCommand
from gestures import (
    FINGER_NAMES,
    HAND_CONNECTIONS,
    INDEX_TIP,
    Action,
    ActionType,
    FSMState,
    GestureConfig,
    GestureEngine,
    GestureEvent,
    GestureOutput,
)
from linux_system_router import LinuxSystemRouter
from multi_hand import HandObservation, RoleAssigner, selfie_hand_label
from two_hand_gestures import TwoHandGestureEngine
from voice_commands import VoiceCommandListener

APP_DIR = Path(__file__).resolve().parent
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = APP_DIR / "models" / "hand_landmarker.task"
CAPTURE_SIZE = (640, 480)
DISPLAY_WIDTH = 640
TELEMETRY_EVERY_N_FRAMES = 3
# Streamlit JPEG + st.image is expensive; keep gesture/OS work every frame.
PREVIEW_EVERY_N_FRAMES = 2
PREVIEW_JPEG_QUALITY = 65
FALLBACK_SCREEN = (1920, 1080)
OS_CONTROL_LOG = APP_DIR / "os-control.log"


def os_log(message: str) -> None:
    """Append one line to os-control.log (never raises into the camera loop)."""
    try:
        with OS_CONTROL_LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} {message}\n")
    except Exception:
        pass


def _xauth_mit_cookie(source: Path) -> str | None:
    try:
        listing = subprocess.check_output(["xauth", "-f", str(source), "list"], text=True, timeout=2)
    except Exception:
        return None
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) >= 3 and "MIT-MAGIC-COOKIE" in parts[-2]:
            return parts[-1]
    return None


def prepare_linux_display() -> None:
    """Make DISPLAY/:0 usable for python-xlib (pyautogui) on GNOME XWayland.

    Mutter's ``.mutter-Xwaylandauth.*`` cookies are keyed without a display
    number, so python-xlib reports "Authorization required, but no
    authorization protocol specified". Rewrite them onto ``:0``/``:1``.
    """
    if not sys.platform.startswith("linux"):
        return
    if not os.environ.get("DISPLAY"):
        os.environ["DISPLAY"] = ":0"
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    sources: list[Path] = []
    env_auth = os.environ.get("XAUTHORITY")
    if env_auth:
        sources.append(Path(env_auth))
    sources.extend(sorted(runtime.glob(".mutter-Xwaylandauth.*")))
    home_auth = Path.home() / ".Xauthority"
    if home_auth.is_file():
        sources.append(home_auth)
    cookie = None
    for src in sources:
        if src.is_file():
            cookie = _xauth_mit_cookie(src)
            if cookie:
                break
    if not cookie:
        return
    dest = runtime / "air-mouse.xauth"
    try:
        dest.unlink(missing_ok=True)
        dest.touch()
        dest.chmod(0o600)
        display = os.environ.get("DISPLAY") or ":0"
        for name in dict.fromkeys((display, ":0", ":1")):
            subprocess.run(
                ["xauth", "-f", str(dest), "add", name, ".", cookie],
                check=False,
                timeout=2,
                capture_output=True,
            )
        os.environ["XAUTHORITY"] = str(dest)
    except Exception:
        return


# BGR colours for the OpenCV HUD
MAGENTA = (255, 0, 255)
AMBER = (0, 191, 255)
RED = (60, 60, 255)
GREY = (170, 170, 170)
ROI_COLOR = (255, 210, 60)
ORANGE = (60, 146, 251)
INDICATOR_BGR = {"tracking": MAGENTA, "pre_click": AMBER, "active": RED, "out": ORANGE, "frozen": GREY}

# Hex colours for the HTML status panel (calm, non-neon)
STATE_HEX = {
    FSMState.NO_HAND: "#5B6573",
    FSMState.OUT_OF_BOX: "#C2410C",
    FSMState.IDLE: "#8B95A5",
    FSMState.TRACKING: "#1D4E89",
    FSMState.PRE_CLICK: "#A16207",
    FSMState.PINCH: "#B91C1C",
    FSMState.DRAGGING: "#B91C1C",
    FSMState.RIGHT_CLICK: "#C2410C",
    FSMState.SCROLLING: "#0F766E",
    FSMState.CLUTCH: "#0F766E",
}


# =========================================================================== #
# OS cursor control (pyautogui), degrading gracefully
# =========================================================================== #
def macos_accessibility_trusted() -> Optional[bool]:
    """True/False on macOS (is the host process trusted for Accessibility?), else None."""
    if sys.platform != "darwin":
        return None
    try:
        import ctypes

        lib = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(lib.AXIsProcessTrusted())
    except Exception:
        return None


class OSController:
    """Executes gesture actions on the real cursor. Never raises into the UI loop."""

    def __init__(self) -> None:
        self.enabled = True
        self.available = False
        self.import_error: Optional[str] = None
        self.last_error: Optional[str] = None
        self.error_count = 0
        self.mouse_held = False
        self.screen_size: Tuple[int, int] = FALLBACK_SCREEN
        self._last_pos: Optional[Tuple[int, int]] = None
        self._pg = None
        self._scroll_accum = 0.0
        self._quartz = None
        self.scroll_backend = "none"
        self._ydotool = False
        self._ydotool_pos: Optional[Tuple[int, int]] = None
        self._ydotoold_proc = None
        self._uinput = None
        self._e = None
        self._move_count = 0
        self._last_skip_log = 0.0
        self.recent_actions: deque[str] = deque(maxlen=8)
        try:
            prepare_linux_display()
            import pyautogui

            pyautogui.FAILSAFE = False
            pyautogui.PAUSE = 0
            w, h = pyautogui.size()
            self.screen_size = (int(w), int(h))
            self._pg = pyautogui
            self.available = True
            self.scroll_backend = "pyautogui"
            if sys.platform.startswith("linux"):
                if self._ensure_uinput():
                    self.scroll_backend = "uinput-abs"
                    os_log(f"pointer backend=uinput-abs screen={self.screen_size}")
                elif self._ensure_ydotool():
                    self.scroll_backend = "ydotool"
                    os_log("pointer backend=ydotool relative (no origin home)")
        except Exception as exc:  # no display, missing permissions, missing package...
            self.import_error = f"{type(exc).__name__}: {exc}"
            os_log(f"OSController init failed: {self.import_error}")
        if self.available and sys.platform == "darwin":
            try:  # pixel-precise, smooth scrolling (pyobjc Quartz ships with pyautogui on macOS)
                import Quartz

                self._quartz = Quartz
                self.scroll_backend = "Quartz pixel scroll"
            except Exception:
                self._quartz = None

    @property
    def live(self) -> bool:
        return self.enabled and self.available

    def _record(self, exc: Exception) -> None:
        self.error_count += 1
        self.last_error = f"{type(exc).__name__}: {exc}"
        os_log(f"error #{self.error_count} {self.last_error}")

    def _ensure_uinput(self) -> bool:
        try:
            from evdev import AbsInfo, UInput, ecodes as e
        except Exception as exc:
            os_log(f"evdev import failed: {exc}")
            return False
        w, h = self.screen_size
        try:
            self._uinput = UInput(
                events={
                    e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE],
                    e.EV_ABS: [
                        (e.ABS_X, AbsInfo(value=0, min=0, max=max(1, w - 1), fuzz=0, flat=0, resolution=100)),
                        (e.ABS_Y, AbsInfo(value=0, min=0, max=max(1, h - 1), fuzz=0, flat=0, resolution=100)),
                    ],
                    e.EV_REL: [code for code in (e.REL_WHEEL, getattr(e, "REL_WHEEL_HI_RES", None)) if code is not None],
                },
                name="Air Mouse",
                vendor=0x0001,
                product=0x0001,
                input_props=[e.INPUT_PROP_POINTER],
            )
            self._e = e
            return True
        except Exception as exc:
            os_log(f"uinput open failed: {type(exc).__name__}: {exc}")
            self._uinput = None
            return False

    def _ensure_ydotool(self) -> bool:
        if self._ydotool:
            return True
        ydotool = shutil.which("ydotool")
        if not ydotool:
            return False
        os.environ.setdefault("YDOTOOL_SOCKET", "/tmp/.ydotool_socket")
        if self._ydotool_ping(ydotool):
            self._ydotool = True
            return True
        daemon = shutil.which("ydotoold") or str(Path.home() / ".local/bin/ydotoold")
        if not Path(daemon).is_file():
            return False
        try:
            self._ydotoold_proc = subprocess.Popen(
                [daemon],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(0.35)
        except Exception:
            return False
        if self._ydotool_ping(ydotool):
            self._ydotool = True
            return True
        return False

    @staticmethod
    def _ydotool_ping(binary: str) -> bool:
        try:
            r = subprocess.run(
                [binary, "mousemove", "--delay", "0", "--", "0", "0"],
                capture_output=True,
                timeout=1.5,
                check=False,
            )
            return r.returncode == 0 and b"backend unavailable" not in (r.stderr or b"")
        except Exception:
            return False

    def _ydotool_run(self, args: List[str]) -> None:
        subprocess.run(["ydotool", *args], check=True, timeout=1.5, capture_output=True)

    def _note(self, message: str) -> None:
        self.recent_actions.appendleft(message)
        os_log(message)

    def _uinput_button(self, code: int, down: bool) -> None:
        self._uinput.write(self._e.EV_KEY, code, 1 if down else 0)
        self._uinput.syn()

    def _uinput_click(self, code: int) -> None:
        self._uinput_button(code, True)
        time.sleep(0.02)
        self._uinput_button(code, False)

    def _move_pointer(self, x: int, y: int) -> None:
        x, y = int(x), int(y)
        w, h = self.screen_size
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        self._move_count += 1
        if self._uinput is not None:
            try:
                e = self._e
                self._uinput.write(e.EV_ABS, e.ABS_X, x)
                self._uinput.write(e.EV_ABS, e.ABS_Y, y)
                self._uinput.syn()
            except Exception as exc:
                os_log(f"uinput write failed: {exc}; reopening")
                try:
                    self._uinput.close()
                except Exception:
                    pass
                self._uinput = None
                if self._ensure_uinput():
                    e = self._e
                    self._uinput.write(e.EV_ABS, e.ABS_X, x)
                    self._uinput.write(e.EV_ABS, e.ABS_Y, y)
                    self._uinput.syn()
                else:
                    raise
            if self._move_count <= 5 or self._move_count % 30 == 0:
                os_log(f"uinput abs move #{self._move_count} -> ({x},{y})")
            return
        if self._ydotool:
            if self._ydotool_pos is None:
                self._ydotool_pos = (x, y)
                os_log(f"ydotool adopt pos ({x},{y}) without homing")
                return
            dx = x - self._ydotool_pos[0]
            dy = y - self._ydotool_pos[1]
            if dx or dy:
                self._ydotool_run(["mousemove", "--delay", "0", "--", str(dx), str(dy)])
                self._ydotool_pos = (x, y)
                if self._move_count <= 5 or self._move_count % 30 == 0:
                    os_log(f"ydotool rel #{self._move_count} d=({dx},{dy}) -> ({x},{y})")
            return
        self._pg.moveTo(x, y)

    def execute(self, actions: List[Action]) -> None:
        if not self.available:
            return
        pg = self._pg
        for a in actions:
            # A held button must always be released, even when control is paused.
            if not self.enabled and not (a.type == ActionType.MOUSE_UP and self.mouse_held):
                continue
            try:
                if a.type == ActionType.MOVE:
                    pos = (a.x, a.y)
                    if pos == self._last_pos:
                        continue
                    if self.mouse_held and self._uinput is None and not self._ydotool:
                        try:
                            pg.dragTo(a.x, a.y, duration=0, button="left", mouseDownUp=False)
                        except TypeError:
                            pg.moveTo(a.x, a.y)
                    else:
                        self._move_pointer(int(a.x or 0), int(a.y or 0))
                    self._last_pos = pos
                elif a.type == ActionType.CLICK:
                    self._move_pointer(int(a.x or 0), int(a.y or 0))
                    if self._uinput is not None:
                        self._uinput_click(self._e.BTN_LEFT)
                    elif self._ydotool:
                        self._ydotool_run(["click", "--delay", "0", "1"])
                    else:
                        pg.click(a.x, a.y)
                    self._note(f"LEFT_CLICK @ ({a.x},{a.y})")
                elif a.type == ActionType.DOUBLE_CLICK:
                    self._move_pointer(int(a.x or 0), int(a.y or 0))
                    if self._uinput is not None:
                        self._uinput_click(self._e.BTN_LEFT)
                        time.sleep(0.04)
                        self._uinput_click(self._e.BTN_LEFT)
                    elif self._ydotool:
                        self._ydotool_run(["click", "--delay", "40", "1"])
                        self._ydotool_run(["click", "--delay", "0", "1"])
                    else:
                        pg.doubleClick(a.x, a.y)
                    self._note(f"DOUBLE_CLICK @ ({a.x},{a.y})")
                elif a.type == ActionType.MOUSE_DOWN:
                    self._move_pointer(int(a.x or 0), int(a.y or 0))
                    if self._uinput is not None:
                        self._uinput_button(self._e.BTN_LEFT, True)
                    elif self._ydotool:
                        self._ydotool_run(["click", "--delay", "0", "1"])
                    else:
                        pg.mouseDown(a.x, a.y, button="left")
                    self.mouse_held = True
                    self._note(f"MOUSE_DOWN @ ({a.x},{a.y})")
                elif a.type == ActionType.MOUSE_UP:
                    if self._uinput is not None:
                        self._uinput_button(self._e.BTN_LEFT, False)
                    elif not self._ydotool:
                        pg.mouseUp(a.x, a.y, button="left")
                    self.mouse_held = False
                    self._note("MOUSE_UP")
                elif a.type == ActionType.RIGHT_CLICK:
                    self._move_pointer(int(a.x or 0), int(a.y or 0))
                    if self._uinput is not None:
                        self._uinput_click(self._e.BTN_RIGHT)
                    elif self._ydotool:
                        self._ydotool_run(["click", "--delay", "0", "2"])
                    else:
                        pg.rightClick(a.x, a.y)
                    self._note(f"RIGHT_CLICK @ ({a.x},{a.y})")
                elif a.type == ActionType.MIDDLE_CLICK:
                    self._move_pointer(int(a.x or 0), int(a.y or 0))
                    if self._uinput is not None:
                        self._uinput_click(self._e.BTN_MIDDLE)
                    elif self._ydotool:
                        self._ydotool_run(["click", "--delay", "0", "3"])
                    else:
                        pg.middleClick(a.x, a.y)
                    self._note(f"MIDDLE_CLICK @ ({a.x},{a.y})")
                elif a.type == ActionType.SCROLL:
                    self._scroll(float(a.amount))
                    self._note(f"SCROLL {a.amount:.3f}")
            except Exception as exc:
                if a.type == ActionType.MOUSE_UP:
                    self.mouse_held = False
                self._record(exc)

    # one "line" of gesture scroll in each backend's native unit
    _UNITS_PER_LINE = {"darwin": 10.0, "win32": 40.0}

    def _scroll(self, lines: float) -> None:
        """Accumulate fractional lines and emit whole native units (smooth on macOS)."""
        if self._quartz is not None:
            self._scroll_accum += lines * self._UNITS_PER_LINE["darwin"]
            px = int(self._scroll_accum)
            if px:
                q = self._quartz
                ev = q.CGEventCreateScrollWheelEvent(None, q.kCGScrollEventUnitPixel, 1, px)
                q.CGEventPost(q.kCGHIDEventTap, ev)
                self._scroll_accum -= px
            return
        per_line = 1.0 if self._uinput is not None else self._UNITS_PER_LINE.get(sys.platform, 1.0)
        self._scroll_accum += lines * per_line
        n = int(self._scroll_accum)
        if n:
            if self._uinput is not None:
                e = self._e
                self._uinput.write(e.EV_REL, e.REL_WHEEL, n)
                hi = getattr(e, "REL_WHEEL_HI_RES", None)
                if hi is not None:
                    self._uinput.write(e.EV_REL, hi, n * 120)
                self._uinput.syn()
            else:
                self._pg.scroll(n)
            self._scroll_accum -= n

    def release_all(self) -> None:
        if self.available and self.mouse_held:
            try:
                self._pg.mouseUp(button="left")
            except Exception as exc:
                self._record(exc)
        self.mouse_held = False


# =========================================================================== #
# Feedback while you work in other apps: sound cues + floating mini HUD
# =========================================================================== #
class SoundCues:
    """Short system sounds when the hand leaves the box or is lost (non-blocking)."""

    MAC_SOUNDS = {
        GestureEvent.LEFT_BOX: "/System/Library/Sounds/Tink.aiff",
        GestureEvent.HAND_LOST: "/System/Library/Sounds/Pop.aiff",
    }
    MIN_GAP_S = 0.4

    def __init__(self) -> None:
        self.enabled = True
        self._last = 0.0

    def handle(self, events: List[GestureEvent]) -> None:
        if not self.enabled:
            return
        for ev in events:
            if ev in self.MAC_SOUNDS:
                self._play(ev)

    def _play(self, ev: GestureEvent) -> None:
        now = time.monotonic()
        if now - self._last < self.MIN_GAP_S:
            return
        self._last = now
        try:
            if sys.platform == "darwin":
                subprocess.Popen(
                    ["afplay", "-v", "0.7", self.MAC_SOUNDS[ev]],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            elif sys.platform.startswith("win"):
                import winsound

                flag = winsound.MB_ICONASTERISK if ev == GestureEvent.LEFT_BOX else winsound.MB_OK
                threading.Thread(target=winsound.MessageBeep, args=(flag,), daemon=True).start()
        except Exception:
            pass  # sound is a nicety, never break tracking for it


HUD_SIZE = (320, 180)
HUD_BORDER = 8


class FloatingHUD:
    """Always-on-top mini preview window, run as a separate process (hud_window.py).

    OpenCV windows need a process main thread; Streamlit scripts run on worker
    threads, so the window lives in its own process and receives JPEG frames over
    stdin. A writer thread with a one-slot queue drops stale frames, so a slow
    window can never stall the tracking loop.
    """

    def __init__(self, screen_size: Tuple[int, int]) -> None:
        self.screen_size = screen_size
        self.proc: Optional[subprocess.Popen] = None
        self.error: Optional[str] = None
        self._q: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=1)
        self._writer: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        if self.running:
            return
        self.error = None
        script = APP_DIR / "hud_window.py"
        right = int(self.screen_size[0]) - 16
        top = 48
        try:
            if self.proc is not None:
                try:
                    self.stop()
                except Exception:
                    pass
            log = open(APP_DIR / "hud.log", "ab")
            self.proc = subprocess.Popen(
                [sys.executable, str(script), str(right), str(top)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
            )
        except (BrokenPipeError, OSError, Exception) as exc:
            self.proc = None
            self.error = f"{type(exc).__name__}: {exc}"
            return
        self._q = queue.Queue(maxsize=1)
        self._writer = threading.Thread(target=self._write_loop, args=(self.proc, self._q), daemon=True)
        self._writer.start()

    @staticmethod
    def _write_loop(proc: subprocess.Popen, q: "queue.Queue[Optional[bytes]]") -> None:
        try:
            while True:
                data = q.get()
                if data is None or proc.poll() is not None:
                    break
                proc.stdin.write(struct.pack(">I", len(data)) + data)
                proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    def send(self, jpeg: bytes) -> None:
        if not self.running:
            return
        try:
            self._q.put_nowait(jpeg)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(jpeg)
            except queue.Full:
                pass

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if proc is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
            except Exception:
                proc.terminate()


def hud_frame(view: np.ndarray, out: GestureOutput) -> bytes:
    """Small preview with a thick status border you can catch in peripheral vision."""
    small = cv2.resize(view, HUD_SIZE, interpolation=cv2.INTER_AREA)
    if out.state == FSMState.NO_HAND:
        color, label = RED, "NO HAND"
    elif not out.in_box:
        color, label = ORANGE, "OUT OF BOX"
    else:
        hexcol = STATE_HEX.get(out.state, "#22c55e").lstrip("#")
        r, g, b = (int(hexcol[i:i + 2], 16) for i in (0, 2, 4))
        color, label = (b, g, r), out.state.value
    small = cv2.copyMakeBorder(small, HUD_BORDER, HUD_BORDER, HUD_BORDER, HUD_BORDER, cv2.BORDER_CONSTANT, value=color)
    h = small.shape[0]
    cv2.rectangle(small, (HUD_BORDER, h - HUD_BORDER - 26), (small.shape[1] - HUD_BORDER, h - HUD_BORDER), (0, 0, 0), -1)
    _text(small, label, (HUD_BORDER + 8, h - HUD_BORDER - 8), 0.55, color, 2)
    ok, jpeg = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY])
    return jpeg.tobytes() if ok else b""


# =========================================================================== #
# MediaPipe Hands wrapper (legacy Solutions API or the newer Tasks API)
# =========================================================================== #
def ensure_hand_model(path: Path = MODEL_PATH) -> Path:
    """Download the MediaPipe hand_landmarker.task model once (Tasks API only)."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    tmp = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(MODEL_URL, context=ctx, timeout=60) as resp, open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                fh.write(chunk)
        os.replace(tmp, path)
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(
            "Could not download the MediaPipe hand model. Download it manually:\n"
            f'  curl -L -o "{path}" "{MODEL_URL}"\n'
            f"Original error: {exc}"
        ) from exc
    return path


class HandTracker:
    """Multi-hand landmark tracker returning up to two HandObservation results."""

    def __init__(
        self,
        max_num_hands: int = 2,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self._hands = None
        self._landmarker = None
        self._last_ts_ms = -1
        solutions = getattr(mp, "solutions", None)
        if solutions is not None and hasattr(solutions, "hands"):
            self._hands = solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                model_complexity=model_complexity,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.backend = f"MediaPipe Hands (Solutions, complexity={model_complexity})"
        else:
            # mediapipe >= 0.10.30 ships only the Tasks API; its bundled model is
            # the full landmark network (equivalent to model_complexity=1).
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions

            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(ensure_hand_model())),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_tracking_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self.backend = "MediaPipe Hand Landmarker (Tasks, full model)"

    def process(self, rgb: np.ndarray, frame_size: tuple[int, int]) -> list[HandObservation]:
        width, height = frame_size
        if self._hands is not None:
            rgb.flags.writeable = False
            res = self._hands.process(rgb)
            rgb.flags.writeable = True
            handedness_items = res.multi_handedness or []
            landmarks_items = res.multi_hand_landmarks or []
            return self._observations_from_pairs(
                [
                    (handedness.classification, hand_landmarks.landmark)
                    for handedness, hand_landmarks in zip(handedness_items, landmarks_items)
                ],
                width,
                height,
            )

        ts = max(int(time.monotonic() * 1000), self._last_ts_ms + 1)  # strictly increasing
        self._last_ts_ms = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._landmarker.detect_for_video(image, ts)
        handedness_items = res.handedness or []
        landmarks_items = res.hand_landmarks or []
        return self._observations_from_pairs(
            list(zip(handedness_items, landmarks_items)),
            width,
            height,
        )

    @staticmethod
    def _observations_from_pairs(pairs, width: int, height: int) -> list[HandObservation]:
        observations: list[HandObservation] = []
        for handedness, hand_landmarks in pairs:
            norm = np.array([[p.x, p.y, p.z] for p in hand_landmarks], dtype=np.float64)
            px = norm[:, :2] * np.array([width, height], dtype=np.float64)
            raw = handedness[0].category_name.lower()
            if raw not in ("left", "right"):
                continue
            label = selfie_hand_label(raw)
            score = float(handedness[0].score)
            observations.append(
                HandObservation(label=label, score=score, landmarks_norm=norm, landmarks_px=px)
            )
        return observations

    def close(self) -> None:
        try:
            if self._hands is not None:
                self._hands.close()
            if self._landmarker is not None:
                self._landmarker.close()
        except Exception:
            pass


# =========================================================================== #
# Camera
# =========================================================================== #
CAMERA_OPEN_TIMEOUT_S = 8.0


def open_camera_checked(
    source: CameraSource,
    timeout: float = CAMERA_OPEN_TIMEOUT_S,
) -> Tuple[Optional[cv2.VideoCapture], str]:
    """Open the camera and read one frame on a helper thread, with a timeout.

    ``source`` may be a device index, ``/dev/videoN``, or an MJPEG/HTTP/RTSP URL.

    Returns (capture, "") on success or (None, reason) on failure, so a camera
    that is blocked by permissions can never freeze the UI.
    """
    result: dict = {}
    abandoned = threading.Event()

    def worker() -> None:
        cap = None
        try:
            cap = open_camera(source)
            if abandoned.is_set():
                cap.release()
                return
            if not cap.isOpened():
                cap.release()
                result["error"] = "not_opened"
                return
            # Network streams can take longer for the first decoded frame.
            attempts = 50 if is_network_source(source) else 25
            for _ in range(attempts):
                if abandoned.is_set():
                    cap.release()
                    return
                ok, frame = cap.read()
                if ok and frame is not None:
                    if abandoned.is_set():
                        cap.release()
                        return
                    result["cap"] = cap
                    return
                time.sleep(0.08)
            cap.release()
            result["error"] = "no_frames"
        except Exception as exc:  # pragma: no cover - hardware specific
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            result["error"] = f"{type(exc).__name__}: {exc}"

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        abandoned.set()
        return None, "timeout"
    if "cap" in result:
        return result["cap"], ""
    return None, result.get("error", "unknown")


CAMERA_HELP_MAC = (
    "**macOS has not given Camera access to Terminal.**\n\n"
    "1. Stop the server (Ctrl+C in Terminal).\n"
    "2. Open *System Settings → Privacy & Security → Camera* and switch **Terminal** on "
    "(if macOS asks, choose *Quit & Reopen*).\n"
    "3. If Terminal is not in that list, run `tccutil reset Camera com.apple.Terminal` in Terminal, "
    "then double-click `run_air_mouse.command` again and click **Allow** on the prompt.\n"
    "4. Also make sure no other app (FaceTime, Zoom, Photo Booth…) is using the camera."
)

CAMERA_HELP_PHONE = (
    "Phone stream tips: phone and PC on the same Wi‑Fi, start the phone app's video server, "
    "paste the MJPEG URL (often `http://PHONE_IP:8080/video`), and allow the app through any "
    "phone firewall prompt. Laptop webcam remains index **0**."
)


def open_camera(source: CameraSource) -> cv2.VideoCapture:
    """Open a local webcam index/path or a network phone camera URL."""
    if is_network_source(source):
        cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(str(source))
        # Prefer the freshest frame; width/height are often ignored on MJPEG URLs.
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    if isinstance(source, str):
        # Non-network path such as an explicit device node OpenCV accepts as a string.
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        # Fall through if the path was actually "/dev/videoN" style that parse already
        # normalised to an int — callers should pass ints for those.

    index = int(source)
    cap = None
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    elif sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # much faster start-up than MSMF
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def release_camera() -> None:
    cap = st.session_state.pop("cap", None)
    st.session_state.pop("cap_index", None)
    st.session_state.pop("cap_source", None)
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass


# =========================================================================== #
# HUD rendering (OpenCV)
# =========================================================================== #
def _text(img, txt, org, scale=0.6, color=(255, 255, 255), thick=1) -> None:
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _draw_roi_box(
    frame: np.ndarray,
    roi: Tuple[int, int, int, int],
    label: str,
    color: Tuple[int, int, int],
    thick: int = 1,
) -> None:
    x0, y0, x1, y1 = roi
    if x1 <= x0 or y1 <= y0:
        return
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, thick, cv2.LINE_AA)
    k = max(14, (x1 - x0) // 12)
    for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + dx * k, cy), color, 3, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * k), color, 3, cv2.LINE_AA)
    _text(frame, label, (x0 + 8, y1 - 10), 0.5, color)


def draw_roi(
    frame: np.ndarray,
    roi: Tuple[int, int, int, int],
    out_of_box: bool = False,
    left_roi: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """Dim outside the trackpad(s). Dual mode draws LEFT + RIGHT fixed pads."""
    dimmed = (frame * 0.55).astype(np.uint8)
    pads: List[Tuple[int, int, int, int]] = []
    if left_roi is not None and left_roi[2] > left_roi[0] and left_roi[3] > left_roi[1]:
        pads.append(left_roi)
    if roi[2] > roi[0] and roi[3] > roi[1]:
        pads.append(roi)
    for x0, y0, x1, y1 in pads:
        dimmed[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
    frame[:] = dimmed
    if left_roi is not None and left_roi[2] > left_roi[0]:
        _draw_roi_box(frame, left_roi, "LEFT TRACKPAD", (120, 200, 255), 1)
        right_color = ORANGE if out_of_box else ROI_COLOR
        _draw_roi_box(frame, roi, "RIGHT TRACKPAD", right_color, 2 if out_of_box else 1)
    else:
        color = ORANGE if out_of_box else ROI_COLOR
        _draw_roi_box(frame, roi, "ACTIVE TRACKPAD", color, 2 if out_of_box else 1)


def draw_skeleton(frame: np.ndarray, lm_px: np.ndarray, fingers: Optional[Tuple[bool, ...]]) -> None:
    pts = [(int(x), int(y)) for x, y in lm_px]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (20, 20, 20), 5, cv2.LINE_AA)
        cv2.line(frame, pts[a], pts[b], (235, 235, 235), 2, cv2.LINE_AA)
    tips = (4, 8, 12, 16, 20)
    for i, p in enumerate(pts):
        color = (0, 220, 120)
        if i in tips and fingers is not None:
            color = (0, 230, 0) if fingers[tips.index(i)] else (90, 90, 90)
        cv2.circle(frame, p, 5 if i in tips else 4, color, -1, cv2.LINE_AA)
        cv2.circle(frame, p, 5 if i in tips else 4, (20, 20, 20), 1, cv2.LINE_AA)


def draw_cursor_indicator(frame: np.ndarray, out: GestureOutput) -> None:
    if out.tip_px is None:
        return
    color = INDICATOR_BGR.get(out.indicator, GREY)
    overlay = frame.copy()
    cv2.circle(overlay, out.tip_px, 16, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, dst=frame)
    cv2.circle(frame, out.tip_px, 16, color, 2, cv2.LINE_AA)
    cv2.circle(frame, out.tip_px, 3, color, -1, cv2.LINE_AA)
    if out.hold_progress is not None:
        cv2.ellipse(frame, out.tip_px, (24, 24), -90, 0, 360 * out.hold_progress, RED, 3, cv2.LINE_AA)


def draw_top_bar(frame: np.ndarray, state: FSMState, fps: float, os_live: bool, armed: bool = False) -> None:
    h, w = frame.shape[:2]
    bar_h = 42
    region = frame[0:bar_h, :]
    frame[0:bar_h, :] = (region * 0.35).astype(np.uint8)
    hexcol = STATE_HEX.get(state, "#ffffff").lstrip("#")
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (0, 2, 4))
    _text(frame, "FSM STATE:", (14, 28), 0.62, (200, 200, 200))
    _text(frame, state.value, (128, 28), 0.66, (b, g, r), 2)
    os_txt, os_col = ("OS: LIVE", (90, 230, 90)) if os_live else ("OS: PAUSED", AMBER)
    _text(frame, os_txt, (w - 300, 28), 0.58, os_col, 1)
    arm_txt, arm_col = ("ARMED", (90, 230, 90)) if armed else ("DISARMED", AMBER)
    _text(frame, arm_txt, (w - 430, 28), 0.58, arm_col, 1)
    _text(frame, f"FPS: {fps:5.1f}", (w - 140, 28), 0.62, (255, 255, 255), 2)


def render_frame(
    frame: np.ndarray,
    out: GestureOutput,
    lm_px: Optional[np.ndarray],
    fps: float,
    os_live: bool,
    assigned=None,
    armed: bool = False,
    action_log: Optional[List[str]] = None,
) -> np.ndarray:
    out_of_box = out.state == FSMState.OUT_OF_BOX
    left_roi = out.left_roi_px if out.left_roi_px != (0, 0, 0, 0) else None
    draw_roi(frame, out.roi_px, out_of_box, left_roi=left_roi)
    drawn = False
    if assigned is not None:
        for tag, hand in (("L", assigned.left), ("R", assigned.right)):
            if hand is None:
                continue
            fingers = out.features.fingers if (out.features is not None and tag == "R") else None
            draw_skeleton(frame, hand.landmarks_px, fingers)
            wx, wy = int(hand.landmarks_px[0, 0]), int(hand.landmarks_px[0, 1])
            _text(frame, tag, (wx + 8, wy - 8), 0.7, MAGENTA, 2)
            drawn = True
    if not drawn and lm_px is not None:
        draw_skeleton(frame, lm_px, out.features.fingers if out.features else None)
    if lm_px is not None:
        draw_cursor_indicator(frame, out)
    draw_top_bar(frame, out.state, fps, os_live, armed=armed)
    if action_log:
        y = 58
        for line in list(action_log)[:6]:
            _text(frame, line[:72], (14, y), 0.48, (180, 255, 180), 1)
            y += 18
    if out_of_box:
        h, w = frame.shape[:2]
        msg = "OUT OF BOX - cursor frozen, move your hand back inside"
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, ((w - tw) // 2 - 14, h - 62), ((w + tw) // 2 + 14, h - 22), (0, 0, 0), -1)
        _text(frame, msg, ((w - tw) // 2, h - 33), 0.8, ORANGE, 2)
    h, w = frame.shape[:2]
    if w > DISPLAY_WIDTH:
        frame = cv2.resize(frame, (DISPLAY_WIDTH, int(h * DISPLAY_WIDTH / w)), interpolation=cv2.INTER_AREA)
    return frame


# =========================================================================== #
# Streamlit helpers
# =========================================================================== #
CSS = """
<style>
/* Calm, flat chrome — camera stays the visual center */
.am-title {
  font-size: 1.55rem; font-weight: 600; letter-spacing: -0.01em;
  color: #1A1D23; margin: 0 0 0.15rem 0; line-height: 1.25;
}
.am-sub {
  color: #5B6573; margin: 0 0 1.1rem 0; font-size: 0.92rem; line-height: 1.4;
}
.am-card {
  background: #FFFFFF; border: 1px solid #D8DEE6; border-radius: 6px;
  padding: 12px 14px; margin-bottom: 10px; color: #1A1D23;
}
.am-card h4 {
  margin: 0 0 8px 0; font-size: 0.72rem; letter-spacing: 0.06em;
  text-transform: uppercase; color: #5B6573; font-weight: 600;
}
.am-metric {display: flex; justify-content: space-between; align-items: flex-end; gap: 10px;}
.am-state {font-size: 1.25rem; font-weight: 600; line-height: 1.15;}
.am-fps {font-size: 1.25rem; font-weight: 600; font-variant-numeric: tabular-nums; color: #1A1D23;}
.am-label {font-size: 0.7rem; color: #5B6573; text-transform: uppercase; letter-spacing: 0.05em;}
.am-row {
  display: flex; justify-content: space-between; padding: 5px 0;
  border-bottom: 1px solid #EEF1F5; font-size: 0.88rem; color: #1A1D23;
}
.am-row:last-of-type {border-bottom: none;}
.am-val {font-family: 'IBM Plex Mono', ui-monospace, monospace; color: #1A1D23; font-size: 0.84rem;}
.am-bar {
  height: 4px; background: #EEF1F5; border-radius: 2px;
  margin: 2px 0 6px 0; position: relative; overflow: hidden;
}
.am-bar > span {position: absolute; left: 0; top: 0; bottom: 0; border-radius: 2px;}
.am-chips {display: flex; gap: 4px; margin-top: 6px;}
.am-chip {
  flex: 1; text-align: center; font-size: 0.7rem; padding: 3px 0;
  border-radius: 4px; font-weight: 600; border: 1px solid #D8DEE6;
}
.am-on {background: #E8F3F1; color: #0F766E; border-color: #B7D9D3;}
.am-off {background: #F7F8FA; color: #8B95A5; border-color: #E4E9F0;}
.am-g {
  display: grid; grid-template-columns: 28px 1fr; gap: 4px 10px;
  align-items: start; font-size: 0.86rem;
}
.am-g .n {
  background: #EEF1F5; color: #1D4E89; border-radius: 4px;
  text-align: center; font-weight: 600; padding: 2px 0; font-size: 0.75rem;
}
.am-g .a {color: #5B6573; line-height: 1.35;}
.am-g b {color: #1A1D23; font-weight: 600;}
.am-foot {color: #5B6573; font-size: 0.75rem; margin-top: 8px; line-height: 1.4;}
/* Soft frame around the camera image without wrapping widgets in HTML */
div[data-testid="stImage"] img {
  border: 1px solid #D8DEE6; border-radius: 6px; background: #FFFFFF;
}
</style>
"""

GESTURE_GUIDE = """
<div class="am-g">
  <div class="n">R</div><div class="a"><b>Right · open hand</b><br>Move the cursor</div>
  <div class="n">R</div><div class="a"><b>Right · thumb + index quick pinch</b><br>Left click; two quick pinches = double-click</div>
  <div class="n">R</div><div class="a"><b>Right · thumb + index pinch held ~2.5 s</b><br>Then move to select text or drag; open the hand to drop</div>
  <div class="n">R</div><div class="a"><b>Right · thumb + middle pinch</b><br>Right click</div>
  <div class="n">R</div><div class="a"><b>Right · thumb + ring pinch</b><br>Middle click</div>
  <div class="n">R</div><div class="a"><b>Right · peace (index + middle up)</b><br>Scroll mode — raise hand to scroll up, lower hand to scroll down</div>
  <div class="n">R</div><div class="a"><b>Right · closed fist</b><br>Pause</div>
  <div class="n">L</div><div class="a"><b>Left · closed fist held ~1 s</b><br>Minimize the focused window (Super+H)</div>
  <div class="n">L</div><div class="a"><b>Left · OK / circle then move left/right</b><br>Super opens Overview; swipe to change GNOME workspaces</div>
  <div class="n">L</div><div class="a"><b>Left · thumb + middle pinch, index up, flick</b><br>Tabs: flick index left → Ctrl+Tab (next); right → Ctrl+Shift+Tab (prev)</div>
  <div class="n">L</div><div class="a"><b>Left · open hand, move left/right</b><br>Switch applications (Cursor, browser, …)</div>
  <div class="n">L</div><div class="a"><b>Left · peace sign</b><br>Unlock / lock volume slider (lock rolls volume back)</div>
  <div class="n">L</div><div class="a"><b>Left · shaka</b><br>Lock all hand controls</div>
  <div class="n">L</div><div class="a"><b>Both · index fingers crossed as an X</b><br>Close the current tab or window (Ctrl+W)</div>
  <div class="n">L</div><div class="a"><b>Left · open hand after volume unlock</b><br>Adjust volume by thumb–index distance</div>
</div>
<div class="am-foot">Starts <b>DISARMED</b> until you say <b>wake</b> or press Arm.
The mic only transcribes while you are speaking. HUD follows the two-hand action stream.</div>
"""

_IMAGE_MODE: dict = {}


def show_image(placeholder, jpeg: bytes) -> None:
    """st.image across Streamlit versions (width='stretch' vs use_container_width)."""
    mode = _IMAGE_MODE.get("mode")
    if mode is None:
        try:
            placeholder.image(jpeg, width="stretch")
            _IMAGE_MODE["mode"] = "stretch"
            return
        except Exception:
            _IMAGE_MODE["mode"] = "legacy"
            mode = "legacy"
    if mode == "stretch":
        placeholder.image(jpeg, width="stretch")
    else:
        placeholder.image(jpeg, use_container_width=True)


def metric_card(state: FSMState, fps: float) -> str:
    col = STATE_HEX.get(state, "#1A1D23")
    return f"""
<div class="am-card" style="border-left: 3px solid {col};">
  <h4>Status</h4>
  <div class="am-metric">
    <div><div class="am-label">State</div><div class="am-state" style="color:{col}">{state.value}</div></div>
    <div style="text-align:right"><div class="am-label">FPS</div><div class="am-fps">{fps:.1f}</div></div>
  </div>
</div>"""


def _bar(value: Optional[float], threshold: float, vmax: float = 1.5) -> str:
    if value is None:
        return '<div class="am-bar"></div>'
    pct = max(0.0, min(value / vmax, 1.0)) * 100
    tpct = threshold / vmax * 100
    col = "#B91C1C" if value < threshold else ("#A16207" if value < threshold * 1.25 else "#1D4E89")
    return (
        f'<div class="am-bar"><span style="width:{pct:.1f}%;background:{col}"></span>'
        f'<span style="left:{tpct:.1f}%;width:2px;background:#8B95A5"></span></div>'
    )


def telemetry_card(out: GestureOutput, cfg: GestureConfig, screen: Tuple[int, int], os_ctl: OSController, backend: str) -> str:
    f = out.features
    palm = f"{f.palm_scale:6.1f} px" if f else "—"
    pi = f"{f.pinch_index:.3f}" if f else "—"
    pm = f"{f.pinch_middle:.3f}" if f else "—"
    chips = "".join(
        f'<div class="am-chip {"am-on" if (f and f.fingers[i]) else "am-off"}">{name[0]}</div>'
        for i, name in enumerate(FINGER_NAMES)
    )
    scroll = f'<div class="am-row"><span>Scroll rate</span><span class="am-val">{out.scroll_rate:+.1f} ticks/s</span></div>' if out.state == FSMState.SCROLLING else ""
    err = (
        f'<div class="am-foot" style="color:#B91C1C">OS call errors: {os_ctl.error_count} · {os_ctl.last_error}</div>'
        if os_ctl.last_error
        else ""
    )
    in_box_col = "#0F766E" if out.in_box else "#C2410C"
    return f"""
<div class="am-card">
  <h4>Telemetry</h4>
  <div class="am-row"><span>Palm scale</span><span class="am-val">{palm}</span></div>
  <div class="am-row"><span>Index–thumb pinch</span><span class="am-val">{pi}</span></div>
  {_bar(f.pinch_index if f else None, cfg.pinch_threshold)}
  <div class="am-row"><span>Middle–thumb pinch</span><span class="am-val">{pm}</span></div>
  {_bar(f.pinch_middle if f else None, cfg.pinch_threshold)}
  <div class="am-row"><span>In right trackpad</span><span class="am-val" style="color:{in_box_col}">{'YES' if out.in_box else ('NO' if out.state != FSMState.NO_HAND else '—')}</span></div>
  <div class="am-row"><span>Screen cursor</span><span class="am-val">({out.cursor[0]:4d}, {out.cursor[1]:4d})</span></div>
  <div class="am-row"><span>Resolution</span><span class="am-val">{screen[0]} × {screen[1]}</span></div>
  {scroll}
  <div class="am-label" style="margin-top:8px">Fingers (T I M R P)</div>
  <div class="am-chips">{chips}</div>
  <div class="am-foot">Tracker: {backend} · Scroll: {os_ctl.scroll_backend}</div>
  {err}
</div>"""


def mic_banner(voice: VoiceCommandListener) -> str:
    extra = f" · last “{voice.last_heard}”" if voice.last_heard else ""
    err = f" · {voice.last_error}" if voice.last_error else ""
    return f"Mic: {voice.status}{extra}{err}"


def apply_voice_commands(
    voice,
    gate,
    os_ctl,
    system_router,
    gesture_engine,
    *,
    bind_toggle: bool = False,
) -> None:
    """Arm/disarm from the mic queue. Only write the Live OS toggle before it exists."""
    for command in voice.poll():
        live = command == VoiceCommand.VOICE_ACTIVATE
        st.session_state["voice_live"] = live
        if bind_toggle:
            st.session_state["os_enabled"] = live
        os_ctl.enabled = live or bool(st.session_state.get("os_enabled"))
        if not live:
            os_ctl.execute(gesture_engine.release())
            os_ctl.release_all()
            system_router.release_held()
            system_router.adopt_volume_baseline(gate.state.volume_baseline)
            try:
                system_router.rollback_volume()
            except Exception as exc:
                os_ctl._record(exc)
        gate.handle_voice(command)
        os_ctl._note(f"VOICE {command.value}")


def get_state(key, factory):
    if key not in st.session_state:
        st.session_state[key] = factory()
    return st.session_state[key]


# =========================================================================== #
# Main app
# =========================================================================== #
def main() -> None:
    st.set_page_config(
        page_title="Gesture OS Control",
        page_icon=":material/back_hand:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    os_ctl: OSController = get_state("os_ctl", OSController)
    if not os_ctl.available:
        os_ctl = OSController()
        st.session_state["os_ctl"] = os_ctl
    engine: GestureEngine = get_state("engine", lambda: GestureEngine(os_ctl.screen_size))
    sounds: SoundCues = get_state("sounds", SoundCues)
    hud: FloatingHUD = get_state("hud", lambda: FloatingHUD(os_ctl.screen_size))
    role_assigner: RoleAssigner = get_state("role_assigner", RoleAssigner)
    gesture_engine: TwoHandGestureEngine = get_state(
        "two_hand_engine",
        lambda: TwoHandGestureEngine(os_ctl.screen_size),
    )
    gate: ControlGate = get_state("control_gate", ControlGate)
    system_router: LinuxSystemRouter = get_state("system_router", LinuxSystemRouter)
    voice: VoiceCommandListener = get_state("voice_listener", VoiceCommandListener)
    voice.start()
    for _ in range(30):
        if voice.status not in {"idle", "starting mic"} or voice.last_error:
            break
        time.sleep(0.05)
    if "os_enabled" not in st.session_state:
        st.session_state["os_enabled"] = False
    if "voice_live" not in st.session_state:
        st.session_state["voice_live"] = False
    apply_voice_commands(
        voice, gate, os_ctl, system_router, gesture_engine, bind_toggle=True
    )

    # Any rerun interrupts the loop: never leave the OS mouse button held down.
    os_ctl.release_all()
    os_ctl.execute(gesture_engine.release())
    engine.release()

    # ------------------------------------------------------------- sidebar
    with st.sidebar:
        st.header("Controls")
        run_camera = st.toggle("Camera", value=True, help="Start or stop the live preview.")
        os_enabled = st.toggle("Enable OS cursor", key="os_enabled")
        mic_ph = st.empty()
        live_ph = st.empty()
        mic_ph.info(mic_banner(voice))
        live_ph.warning("OS control paused — say wake or turn Enable OS cursor on.")

        if not os_ctl.available:
            st.error(
                "OS cursor control is unavailable — gestures are shown but not sent.\n\n"
                f"`{os_ctl.import_error}`"
            )

        st.subheader("Arming")
        if not gate.state.armed:
            st.warning("Disarmed — enable OS cursor or press Arm before anything is sent.")
        st.caption(
            "Say **wake** / **wake up buddy** to arm, **sleep** / **sleep time buddy** to disarm. "
            "Mic is quiet until you speak. Right hand = mouse; left hand = system."
        )
        arm_col, disarm_col = st.columns(2)

        def _on_arm() -> None:
            st.session_state["os_enabled"] = True

        def _on_disarm() -> None:
            st.session_state["os_enabled"] = False

        arm_col.button("Arm", on_click=_on_arm, width="stretch", type="primary")
        disarm_col.button("Disarm", on_click=_on_disarm, width="stretch")
        st.caption("State: **ARMED**" if gate.state.armed else "State: **DISARMED**")
        if voice.last_error:
            st.warning(voice.last_error)
        st.caption(f"Pointer backend: **{os_ctl.scroll_backend}**")
        with st.expander("OS input log"):
            st.caption(str(OS_CONTROL_LOG))
            try:
                st.code(OS_CONTROL_LOG.read_text(encoding="utf-8")[-4000:] or "(empty)")
            except FileNotFoundError:
                st.write("No log yet — restart the app after this update.")

        st.subheader("Tuning")
        margin = st.slider("Trackpad margin (%)", 10, 40, 28, 1)
        st.caption(
            "Two hand-sticky pads: RIGHT follows your right palm (mouse), "
            "LEFT follows your left palm (system). Higher margin = smaller pads."
        )
        with st.expander("Filter and gesture thresholds"):
            min_cutoff = st.slider("1€ min cutoff", 0.1, 3.0, 0.8, 0.05)
            beta = st.slider("1€ beta", 0.0, 0.10, 0.020, 0.001, format="%.3f")
            pinch_thr = st.slider("Pinch threshold", 0.15, 0.45, 0.26, 0.01)
            scroll_sens = st.slider("Scroll sensitivity", 5, 40, 18, 1)
            reset = st.button("Reset filters", width="stretch")

        st.subheader("Feedback")
        sound_on = st.toggle("Sound on leave / lost hand", value=True)
        hud_on = st.toggle("Floating mini HUD", value=True)
        if hud_on and hud.error:
            st.caption(f"Mini HUD could not start: {hud.error}")

        st.subheader("Camera source")
        cam_mode = st.segmented_control(
            "Camera source",
            options=["Laptop webcam", "Phone URL", "Device path"],
            default="Laptop webcam",
            key="camera_source_mode",
            label_visibility="collapsed",
        )
        if cam_mode is None:
            cam_mode = "Laptop webcam"
        cam_source: CameraSource = 0
        cam_source_error: Optional[str] = None
        if cam_mode == "Laptop webcam":
            cam_index = int(
                st.number_input(
                    "Webcam index",
                    min_value=0,
                    max_value=8,
                    value=0,
                    step=1,
                    key="camera_index_input",
                    help="Default laptop camera is 0. Raise only if you have multiple webcams.",
                )
            )
            cam_source = cam_index
            st.caption("Default: laptop webcam at index 0.")
        elif cam_mode == "Phone URL":
            cam_url = st.text_input(
                "Phone stream URL",
                value="http://192.168.1.20:8080/video",
                key="camera_url_input",
                help="IP Webcam / DroidCam MJPEG URL, e.g. http://PHONE_IP:8080/video",
                placeholder="http://192.168.1.20:8080/video",
            )
            try:
                parsed = parse_camera_source(cam_url)
                if not is_network_source(parsed):
                    raise ValueError("enter an http(s) or rtsp URL")
                cam_source = parsed
            except ValueError as exc:
                cam_source_error = str(exc)
                st.warning(f"Invalid phone URL: {exc}")
            st.caption(CAMERA_HELP_PHONE)
        else:
            cam_device = st.text_input(
                "Device path or index",
                value="/dev/video0",
                key="camera_device_input",
                help="Use /dev/videoN after DroidCam/scrcpy+v4l2loopback, or a numeric index.",
            )
            try:
                cam_source = parse_camera_source(cam_device)
            except ValueError as exc:
                cam_source_error = str(exc)
                st.warning(f"Invalid device: {exc}")
            st.caption("For virtual cameras from DroidCam or scrcpy → v4l2loopback.")

        with st.expander("Advanced"):
            st.caption(
                f"Active source: `{format_camera_source(cam_source) if cam_source_error is None else '—'}`"
            )
            st.caption(f"Python {platform.python_version()} · {platform.system()} {platform.machine()}")

    want_live = bool(os_enabled or st.session_state.get("voice_live"))
    os_ctl.enabled = want_live
    if want_live and os_ctl.available:
        if not gate.state.armed:
            gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    elif gate.state.armed:
        os_ctl.execute(gesture_engine.release())
        os_ctl.release_all()
        gate.handle_voice(VoiceCommand.VOICE_DEACTIVATE)
    sounds.enabled = sound_on
    engine.set_screen_size(os_ctl.screen_size)
    gesture_engine.screen_size = os_ctl.screen_size
    engine.update_config(
        roi_margin=margin / 100.0,
        roi_placement="dual",
        hold_time=2.5,
        min_cutoff=float(min_cutoff),
        beta=float(beta),
        pinch_threshold=float(pinch_thr),
        scroll_sensitivity=float(scroll_sens),
    )
    gesture_engine.update_config(
        roi_margin=margin / 100.0,
        roi_placement="dual",
        hold_time=2.5,
        min_cutoff=float(min_cutoff),
        beta=float(beta),
        pinch_threshold=float(pinch_thr),
        scroll_sensitivity=float(scroll_sens),
    )
    if reset:
        os_ctl.execute(engine.reset())
        os_ctl.release_all()
        st.session_state["fps"] = 0.0
        st.toast("1€ filters, cursor glide and FSM reset.")

    # ---------------------------------------------------------- main stage
    st.markdown('<div class="am-title">Gesture OS Control</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="am-sub">Laptop webcam by default. Arm to send cursor and system actions.</div>',
        unsafe_allow_html=True,
    )
    col_feed, col_side = st.columns([2.6, 1], gap="large")
    with col_feed:
        frame_ph = st.empty()
        status_ph = st.empty()
        gate_ph = st.empty()
    gate_state = gate.state
    gate_ph.caption(
        "Voice: {voice} · Launcher: {launcher} · Lock: {lock} · Volume: {volume} · Pointer: {pointer}".format(
            voice="ARMED" if gate_state.armed else "DISARMED",
            launcher="ON" if gate_state.launcher_mode else "OFF",
            lock="ON" if gate_state.controls_locked else "OFF",
            volume="ON" if gate_state.volume_unlocked else "OFF",
            pointer=gate_state.pointer_owner,
        )
    )
    with col_side:
        metric_ph = st.empty()
        tele_ph = st.empty()
        with st.expander("Gesture reference", expanded=False):
            st.markdown(GESTURE_GUIDE, unsafe_allow_html=True)

    idle_out = GestureOutput(state=FSMState.NO_HAND, cursor=engine.cursor)
    metric_ph.markdown(metric_card(FSMState.NO_HAND, 0.0), unsafe_allow_html=True)

    if not run_camera:
        voice.stop()
        release_camera()
        hud.stop()
        frame_ph.info("Camera is stopped. Turn **Camera** on in the sidebar to begin.")
        tele_ph.markdown(telemetry_card(idle_out, engine.config, os_ctl.screen_size, os_ctl, "—"), unsafe_allow_html=True)
        return

    # tracker
    try:
        tracker: HandTracker = get_state("tracker", HandTracker)
    except Exception as exc:
        frame_ph.error(f"Failed to initialise MediaPipe hand tracking:\n\n```\n{exc}\n```")
        return
    tele_ph.markdown(telemetry_card(idle_out, engine.config, os_ctl.screen_size, os_ctl, tracker.backend), unsafe_allow_html=True)

    # camera (index, /dev/videoN, or phone MJPEG/HTTP URL)
    if cam_source_error is not None:
        release_camera()
        frame_ph.error(f"Fix the camera source setting: {cam_source_error}")
        return

    if st.session_state.get("cap_source") != cam_source:
        release_camera()
    cap = st.session_state.get("cap")
    source_label = format_camera_source(cam_source)
    if cap is None or not cap.isOpened():
        with st.spinner(f"Opening camera {source_label}…"):
            open_timeout = 12.0 if is_network_source(cam_source) else CAMERA_OPEN_TIMEOUT_S
            cap, reason = open_camera_checked(cam_source, timeout=open_timeout)
        if cap is None:
            if is_network_source(cam_source):
                frame_ph.error(
                    f"Could not read phone stream `{source_label}` ({reason}).\n\n{CAMERA_HELP_PHONE}"
                )
            elif sys.platform == "darwin":
                frame_ph.error(f"Could not read from camera {source_label} ({reason}).\n\n{CAMERA_HELP_MAC}")
            else:
                frame_ph.error(
                    f"Could not read from camera {source_label} ({reason}). "
                    "Stop every other `streamlit run app.py` (Ctrl+C in that terminal) — "
                    "a leftover process often still holds `/dev/video0`. "
                    "Then retry, or switch Camera source / Device path."
                )
            return
        st.session_state["cap"] = cap
        st.session_state["cap_source"] = cam_source
        st.session_state["cap_index"] = cam_source if isinstance(cam_source, int) else source_label

    if hud_on:
        hud.start()
    else:
        hud.stop()

    fps = float(st.session_state.get("fps", 0.0))
    t_prev = time.perf_counter()
    frame_i = 0
    misses = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                misses += 1
                if misses > 60:
                    frame_ph.error(
                        "The camera opened but returned no frames. On macOS grant Camera access to your terminal "
                        "(run `python -c \"import cv2; cv2.VideoCapture(0).read()\"` once to trigger the prompt), "
                        "then restart `streamlit run app.py`."
                    )
                    release_camera()
                    break
                time.sleep(0.03)
                continue
            misses = 0

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            now = time.perf_counter()
            try:
                apply_voice_commands(voice, gate, os_ctl, system_router, gesture_engine)

                observations = tracker.process(rgb, (w, h))
                assigned = role_assigner.assign(observations, (w, h))
                frame_out = gesture_engine.process(
                    assigned,
                    now,
                    pointer_owner=gate.state.pointer_owner,
                    frame_size=(w, h),
                    volume_unlocked=gate.state.volume_unlocked,
                )
                mouse_actions, system_actions, gate_state = gate.route(frame_out)
                os_ctl.execute(mouse_actions)
                if not mouse_actions:
                    now_m = time.monotonic()
                    if now_m - os_ctl._last_skip_log > 2.0:
                        os_ctl._last_skip_log = now_m
                        why = frame_out.debug_state.get("right_pose", "-")
                        if assigned.right is None:
                            why = "no-right-hand"
                        elif gate_state.controls_locked:
                            why = "controls-locked"
                        elif not gate_state.armed:
                            why = "disarmed"
                        os_ctl._note(f"no MOVE ({why})")
                try:
                    system_router.adopt_volume_baseline(gate_state.volume_baseline)
                    system_router.execute(system_actions)
                    for sa in system_actions:
                        os_ctl._note(
                            f"SYSTEM {sa.type.value}"
                            + (f"={sa.value:.0f}" if sa.value is not None else "")
                        )
                except Exception as exc:
                    os_ctl._record(exc)
                if system_router.volume_baseline is not None:
                    gate.state.volume_baseline = system_router.volume_baseline

                if gate_state.pointer_owner == "left":
                    pointer = assigned.left
                else:
                    pointer = assigned.right or assigned.left
                lm_px = pointer.landmarks_px if pointer is not None else None
                out = frame_out.to_overlay()
                sounds.handle(out.events)

                dt = now - t_prev
                t_prev = now
                if dt > 0:
                    inst = 1.0 / dt
                    fps = inst if fps <= 0 else 0.9 * fps + 0.1 * inst
                st.session_state["fps"] = fps

                if frame_i % PREVIEW_EVERY_N_FRAMES == 0:
                    view = render_frame(
                        frame,
                        out,
                        lm_px,
                        fps,
                        os_ctl.live,
                        assigned=assigned,
                        armed=gate_state.armed,
                        action_log=[f"MIC {voice.status}"] + list(os_ctl.recent_actions),
                    )
                    ok_enc, jpeg = cv2.imencode(
                        ".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY]
                    )
                    if ok_enc:
                        show_image(frame_ph, jpeg.tobytes())
                    if hud_on and hud.running:
                        hud.send(hud_frame(view, out))

                if frame_i % TELEMETRY_EVERY_N_FRAMES == 0:
                    mic_ph.info(mic_banner(voice))
                    if os_ctl.enabled:
                        live_ph.success("OS cursor is live.")
                    else:
                        live_ph.warning("OS control paused — say wake or turn Enable OS cursor on.")
                    metric_ph.markdown(metric_card(out.state, fps), unsafe_allow_html=True)
                    tele_ph.markdown(
                        telemetry_card(out, engine.config, os_ctl.screen_size, os_ctl, tracker.backend),
                        unsafe_allow_html=True,
                    )
                    gate_ph.caption(
                        "Voice: {voice} · Launcher: {launcher} · Lock: {lock} · Volume: {volume} · Pointer: {pointer}".format(
                            voice="ARMED" if gate_state.armed else "DISARMED",
                            launcher="ON" if gate_state.launcher_mode else "OFF",
                            lock="ON" if gate_state.controls_locked else "OFF",
                            volume="ON" if gate_state.volume_unlocked else "OFF",
                            pointer=gate_state.pointer_owner,
                        )
                    )
                    if out.state == FSMState.NO_HAND:
                        status_ph.caption("No hand detected — raise a hand in view.")
                    elif out.state == FSMState.OUT_OF_BOX:
                        status_ph.caption("Right hand cut off / out of track — cursor frozen.")
                    else:
                        poses = frame_out.debug_state
                        roles = []
                        if assigned.left is not None:
                            roles.append("left")
                        if assigned.right is not None:
                            roles.append("right")
                        status_ph.caption(
                            f"Roles {roles or ['none']} · pointer {frame_out.pointer_owner} · {poses} · cursor {out.cursor} · tip {out.tip_px}"
                        )
            except Exception as exc:
                # Keep the camera loop alive: MediaPipe / gesture glitches must not
                # tear down Streamlit (which feels like the app "suddenly closed").
                os_ctl._record(exc)
                status_ph.error(f"Frame error (continuing): {exc}")
                time.sleep(0.05)
            frame_i += 1
    finally:
        # Runs on Streamlit reruns/stops too: drop any held button.
        os_ctl.execute(gesture_engine.release())
        os_ctl.execute(engine.release())
        os_ctl.release_all()
        system_router.release_held()


if __name__ == "__main__":
    main()
