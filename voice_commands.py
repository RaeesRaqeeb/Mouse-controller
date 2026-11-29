"""Offline wake/sleep listener.

The recognizer is idle until the mic energy crosses a speech gate, then a
local Vosk grammar is run on that utterance only. Phrases:

- wake / wake up / wake up buddy → arm OS control
- sleep / sleep time / sleep time buddy → disarm
"""

from __future__ import annotations

import json
import os
import ssl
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
_SPEECH_RMS = 350.0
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
        if command is not None:
            self._events.append(command)
            self.status = f"heard {command.value}"
        return command

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._mic_loop, name="air-mouse-mic", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def poll(self) -> list[VoiceCommand]:
        events = list(self._events)
        self._events.clear()
        return events

    def _mic_loop(self) -> None:
        try:
            import numpy as np
            import sounddevice as sd
            from vosk import KaldiRecognizer, Model, SetLogLevel

            SetLogLevel(-1)
            self.status = "loading vosk model"
            model_path = ensure_vosk_model()
            model = Model(str(model_path))
            rec = KaldiRecognizer(model, _SAMPLE_RATE, _GRAMMAR)
            rec.SetWords(True)
            self.model_ready = True
            self.status = "listening (speech-gated)"
            with sd.RawInputStream(
                samplerate=_SAMPLE_RATE,
                blocksize=_BLOCK_FRAMES,
                dtype="int16",
                channels=1,
            ) as stream:
                speaking = False
                silent = 0
                while self._running:
                    data, _overflow = stream.read(_BLOCK_FRAMES)
                    pcm = np.frombuffer(bytes(data), dtype=np.int16)
                    if pcm.size == 0:
                        continue
                    rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
                    if not speaking:
                        if rms < _SPEECH_RMS:
                            time.sleep(0.01)
                            continue
                        speaking = True
                        silent = 0
                    rec.AcceptWaveform(bytes(data))
                    if rms < _SPEECH_RMS:
                        silent += 1
                    else:
                        silent = 0
                    if silent < _SILENCE_BLOCKS:
                        continue
                    speaking = False
                    payload = json.loads(rec.FinalResult() or "{}")
                    rec = KaldiRecognizer(model, _SAMPLE_RATE, _GRAMMAR)
                    rec.SetWords(True)
                    text = str(payload.get("text") or "")
                    conf = 0.91
                    words = payload.get("result") or []
                    if words:
                        conf = float(sum(w.get("conf", 0.91) for w in words) / max(len(words), 1))
                    if text:
                        self.submit_transcript(text, conf)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.status = "mic error"
            self._running = False
