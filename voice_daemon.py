"""Always-on wake/sleep listener.

Keeps only the microphone recognizer running. On ``wake`` / ``wake up buddy``
it starts ``headless_session.py`` (camera + gestures + OS). On ``sleep`` it
stops that session. Streamlit ``app.py`` stays for interactive testing.

  python voice_daemon.py
  ./install_voice_daemon.sh   # optional systemd --user service
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from control_gate import VoiceCommand
from voice_commands import VoiceCommandListener

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "os-control.log"
PID = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "air-mouse-voice.pid"


def _log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} daemon {msg}\n"
    try:
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(line)
    except Exception:
        pass
    print(line, end="", flush=True)


def _write_pid() -> None:
    PID.write_text(str(os.getpid()), encoding="utf-8")


def _start_session() -> subprocess.Popen:
    env = os.environ.copy()
    env.setdefault("DISPLAY", ":0")
    # Optional phone/webcam override for the headless session:
    #   AIR_MOUSE_CAMERA=http://PHONE_IP:8080/video
    #   AIR_MOUSE_CAMERA=/dev/video2
    #   AIR_MOUSE_CAMERA=0
    python = sys.executable
    cmd = [python, str(ROOT / "headless_session.py")]
    camera = env.get("AIR_MOUSE_CAMERA")
    if camera and camera.strip():
        cmd.extend(["--camera", camera.strip()])
    return subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _stop_session(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    _write_pid()
    voice = VoiceCommandListener()
    voice.start()
    _log(f"listening pid={os.getpid()} status={voice.status}")
    session: subprocess.Popen | None = None
    running = True

    def _quit(_s=None, _f=None) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _quit)
    signal.signal(signal.SIGINT, _quit)

    while running:
        if session is not None and session.poll() is not None:
            _log(f"session exited code={session.returncode}")
            session = None
        for command in voice.poll():
            _log(f"command {command.value} heard={voice.last_heard!r}")
            if command == VoiceCommand.VOICE_ACTIVATE:
                if session is None:
                    session = _start_session()
                    _log(f"started headless session pid={session.pid}")
            elif command == VoiceCommand.VOICE_DEACTIVATE:
                _stop_session(session)
                session = None
                _log("stopped headless session")
        time.sleep(0.15)

    _stop_session(session)
    voice.stop()
    try:
        PID.unlink()
    except FileNotFoundError:
        pass
    _log("exit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
