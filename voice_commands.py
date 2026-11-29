from __future__ import annotations

from collections import deque

from control_gate import VoiceCommand


def parse_voice_command(text: str, confidence: float) -> VoiceCommand | None:
    normalized = " ".join(text.lower().split())
    if confidence < 0.75:
        return None
    if normalized == "wake up buddy":
        return VoiceCommand.VOICE_ACTIVATE
    if normalized == "sleep time buddy":
        return VoiceCommand.VOICE_DEACTIVATE
    return None


class VoiceCommandListener:
    def __init__(self) -> None:
        self._events: deque[VoiceCommand] = deque()
        self._running = False

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def poll(self) -> list[VoiceCommand]:
        events = list(self._events)
        self._events.clear()
        return events
