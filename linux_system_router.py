from __future__ import annotations

import subprocess

from two_hand_gestures import SystemAction, SystemActionType


class LinuxSystemRouter:
    def __init__(self) -> None:
        self._volume_baseline: int | None = None

    def current_volume_percent(self) -> int:
        raw = subprocess.check_output(
            ["pactl", "get-sink-volume", "@DEFAULT_SINK@"],
            text=True,
        )
        if isinstance(raw, bytes):
            raw = raw.decode()
        tokens = raw.replace("/", " ").split()
        for token in tokens:
            if token.endswith("%") and token[:-1].isdigit():
                return int(token[:-1])
        for token in tokens:
            if token.isdigit():
                return int(token)
        raise RuntimeError(f"Could not parse volume percent from: {raw!r}")

    def execute(self, actions: list[SystemAction]) -> None:
        for action in actions:
            if action.type == SystemActionType.TOGGLE_LAUNCHER:
                subprocess.run(["xdotool", "key", "Super_L"], check=True)
            elif action.type == SystemActionType.WORKSPACE_SWITCH:
                subprocess.run(["xdotool", "key", "Super_L+Tab"], check=True)
            elif action.type == SystemActionType.SET_VOLUME and action.value is not None:
                subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{int(action.value)}%"], check=True)
            elif action.type == SystemActionType.ROLLBACK_VOLUME:
                self.rollback_volume()

    def rollback_volume(self) -> None:
        if self._volume_baseline is None:
            return
        subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{self._volume_baseline}%"], check=True)
