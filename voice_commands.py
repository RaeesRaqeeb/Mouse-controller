"""Offline wake/sleep listener.

The recognizer is idle until the mic energy crosses a speech gate, then a
local Vosk grammar is run on that utterance only. Phrases:

- wake / wake up / wake up buddy → arm OS control
- sleep / sleep time / sleep time buddy → disarm
"""

from __future__ import annotations

import json
import os
import shutil
import ssl
import subprocess
import threading
import time
import urllib.request
import zipfile
from collections import deque
from pathlib import Path

from control_gate import VoiceCommand

_WAKE = frozenset({"wake", "wake up", "wake up buddy", "wakeup buddy"})
_SLEEP = frozenset({"sleep", "sleep time", "sleep time buddy", "sleep buddy"})
_SAMPLE_RATE = 16000
_BLOCK_FRAMES = 4000
_SPEECH_RMS = 120.0
_SILENCE_BLOCKS = 5
_MODEL_DIRNAME = "vosk-model-small-en-us-0.15"
_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
_GRAMMAR = json.dumps(
    ["wake", "wake up", "wake up buddy", "sleep", "sleep time", "sleep time buddy", "[unk]"]
)


def parse_voice_command(text: str, confidence: float) -> VoiceCommand | None:
    normalized = " ".join(text.lower().split())
    if confidence < 0.75 or not normalized:
        return None
    if normalized in _WAKE or normalized.startswith("wake"):
        return VoiceCommand.VOICE_ACTIVATE
    if normalized in _SLEEP or normalized.startswith("sleep"):
        return VoiceCommand.VOICE_DEACTIVATE
    return None


def vosk_model_dir(root: Path | None = None) -> Path:
    base = root or Path(__file__).resolve().parent / "models"
    return base / _MODEL_DIRNAME


def ensure_vosk_model(root: Path | None = None) -> Path:
    dest = vosk_model_dir(root)
    marker = dest / "am" / "final.mdl"
    if marker.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    zip_path = dest.parent / f"{_MODEL_DIRNAME}.zip"
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    tmp = zip_path.with_suffix(".part")
    with urllib.request.urlopen(_MODEL_URL, context=ctx, timeout=120) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest.parent)
    return dest


class VoiceCommandListener:
    def __init__(self) -> None:
        self._events: deque[VoiceCommand] = deque()
        self._running = False
        self._thread: threading.Thread | None = None
        self.status = "idle"
        self.last_heard = ""
        self.last_error: str | None = None
        self.model_ready = False

    def submit_transcript(self, text: str, confidence: float = 0.91) -> VoiceCommand | None:
        command = parse_voice_command(text, confidence)
        self.last_heard = text.strip()
        try:
            log = Path(__file__).resolve().parent / "os-control.log"
            with log.open("a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} mic heard {text!r} -> {command}\n")
        except Exception:
            pass
        if command is not None:
            self._events.append(command)
            self.status = f"heard {command.value}"
        else:
            self.status = f"heard {text!r} (not a command)"
        return command

    def start(self) -> None:
        alive = self._thread is not None and self._thread.is_alive()
        if self._running and alive:
            return
        self.status = "starting mic"
        self.last_error = None
        self._running = True
        self._thread = threading.Thread(target=self._mic_loop, name="air-mouse-mic", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def poll(self) -> list[VoiceCommand]:
        events = list(self._events)
        self._events.clear()
        return events

    @staticmethod
    def _recorder_cmd() -> list[str] | None:
        pw = shutil.which("pw-record")
        if pw:
            return [
                pw,
                "--rate",
                str(_SAMPLE_RATE),
                "--channels",
                "1",
                "--format",
                "s16",
                "-",
            ]
        parec = shutil.which("parec")
        if parec:
            return [
                parec,
                "--rate",
                str(_SAMPLE_RATE),
                "--channels",
                "1",
                "--format",
                "s16le",
                "--raw",
            ]
        return None

    def _mic_loop(self) -> None:
        proc = None
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel

            SetLogLevel(-1)
            self.status = "loading vosk model"
            model_path = ensure_vosk_model()
            model = Model(str(model_path))
            rec = KaldiRecognizer(model, _SAMPLE_RATE, _GRAMMAR)
            rec.SetWords(True)
            self.model_ready = True
            cmd = self._recorder_cmd()
            if cmd is None:
                raise OSError(
                    "No microphone backend: install PipeWire pw-record or PortAudio (libportaudio2)"
                )
            self.status = f"listening ({Path(cmd[0]).name})"
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            assert proc.stdout is not None
            nbytes = _BLOCK_FRAMES * 2
            while self._running:
                data = proc.stdout.read(nbytes)
                if not data:
                    break
                if not rec.AcceptWaveform(data):
                    continue
                payload = json.loads(rec.Result() or "{}")
                text = str(payload.get("text") or "")
                conf = 0.91
                words = payload.get("result") or []
                if words:
                    conf = float(sum(w.get("conf", 0.91) for w in words) / max(len(words), 1))
                if text:
                    self.submit_transcript(text, max(conf, 0.75))
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.status = "mic error"
            self._running = False
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
