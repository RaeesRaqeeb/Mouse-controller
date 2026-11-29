from __future__ import annotations

import subprocess

from two_hand_gestures import SystemAction, SystemActionType


class LinuxSystemRouter:
    def __init__(self) -> None:
        self._volume_baseline: int | None = None

    @property
    def volume_baseline(self) -> int | None:
        return self._volume_baseline

    def adopt_volume_baseline(self, baseline: int | None) -> None:
        if baseline is not None:
            self._volume_baseline = baseline

    def current_volume_percent(self) -> int:
        raw = subprocess.check_output(
            ["pactl", "get-sink-volume", "@DEFAULT_SINK@"],
            text=True,
        )
        if isinstance(raw, bytes):
            raw = raw.decode()
        for token in raw.replace("/", " ").split():
            if token.endswith("%") and token[:-1].isdigit():
                return int(token[:-1])
        raise RuntimeError(f"Could not parse volume percent from: {raw!r}")

    def execute(self, actions: list[SystemAction]) -> None:
        for action in actions:
            if action.type == SystemActionType.TOGGLE_LAUNCHER:
                subprocess.run(["xdotool", "key", "Super_L"], check=True)
            elif action.type == SystemActionType.WORKSPACE_SWITCH:
                subprocess.run(["xdotool", "key", "Super_L+Tab"], check=True)
            elif action.type == SystemActionType.SET_VOLUME and action.value is not None:
                if self._volume_baseline is None:
                    self._volume_baseline = self.current_volume_percent()
                subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{int(action.value)}%"], check=True)
            elif action.type == SystemActionType.ROLLBACK_VOLUME:
                self.rollback_volume()

    def rollback_volume(self) -> None:
        if self._volume_baseline is None:
            return
        subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{self._volume_baseline}%"], check=True)
