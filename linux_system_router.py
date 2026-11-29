from __future__ import annotations

import shutil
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

    def _volume_tool(self) -> str:
        if shutil.which("wpctl"):
            return "wpctl"
        if shutil.which("pactl"):
            return "pactl"
        raise FileNotFoundError("No volume tool (install wireplumber wpctl or pulseaudio-utils pactl)")

    def current_volume_percent(self) -> int:
        tool = self._volume_tool()
        if tool == "wpctl":
            raw = subprocess.check_output(
                ["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"],
                text=True,
            )
            if isinstance(raw, bytes):
                raw = raw.decode()
            for token in raw.replace("[MUTED]", " ").split():
                try:
                    value = float(token)
                except ValueError:
                    continue
                if 0.0 <= value <= 2.5:
                    return int(round(value * 100))
            raise RuntimeError(f"Could not parse wpctl volume from: {raw!r}")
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

    def _set_volume_percent(self, percent: int) -> None:
        tool = self._volume_tool()
        percent = max(0, min(150, int(percent)))
        if tool == "wpctl":
            subprocess.run(
                ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{percent / 100.0:.2f}"],
                check=True,
            )
            return
        subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"], check=True)

    def _press_super(self, with_tab: bool = False) -> None:
        if shutil.which("ydotool"):
            seq = "super+tab" if with_tab else "super"
            subprocess.run(["ydotool", "key", "--delay", "0", seq], check=True)
            return
        combo = "Super_L+Tab" if with_tab else "Super_L"
        subprocess.run(["xdotool", "key", combo], check=True)

    def execute(self, actions: list[SystemAction]) -> None:
        for action in actions:
            if action.type == SystemActionType.TOGGLE_LAUNCHER:
                self._press_super(False)
            elif action.type == SystemActionType.WORKSPACE_SWITCH:
                self._press_super(True)
            elif action.type == SystemActionType.SET_VOLUME and action.value is not None:
                if self._volume_baseline is None:
                    self._volume_baseline = self.current_volume_percent()
                self._set_volume_percent(int(action.value))
            elif action.type == SystemActionType.ROLLBACK_VOLUME:
                self.rollback_volume()

    def rollback_volume(self) -> None:
        if self._volume_baseline is None:
            return
        self._set_volume_percent(self._volume_baseline)
