from __future__ import annotations

import shutil
import subprocess
import time

from two_hand_gestures import SystemAction, SystemActionType


class LinuxSystemRouter:
    def __init__(self) -> None:
        self._volume_baseline: int | None = None
        self._key_ui = None
        self._e = None
        try:
            from evdev import UInput, ecodes as e

            self._key_ui = UInput(
                events={
                    e.EV_KEY: [
                        e.KEY_LEFTMETA,
                        e.KEY_TAB,
                        e.KEY_LEFTSHIFT,
                        e.KEY_LEFTCTRL,
                        e.KEY_PAGEDOWN,
                        e.KEY_PAGEUP,
                        e.KEY_W,
                        e.KEY_H,
                    ]
                },
                name="Air Mouse Keys",
            )
            self._e = e
        except Exception:
            self._key_ui = None
        self._super_held = False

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

    def _press_combo(self, xdotool_combo: str, ydotool_seq: str, *key_codes: int) -> None:
        if self._emit_uinput_keys(*key_codes):
            return
        if shutil.which("ydotool"):
            subprocess.run(
                ["ydotool", "key", "--delay", "0", ydotool_seq],
                check=True,
                capture_output=True,
            )
            return
        subprocess.run(["xdotool", "key", xdotool_combo], check=True)

    def _emit_uinput_keys(self, *codes: int) -> bool:
        if self._key_ui is None or self._e is None or not codes:
            return False
        e = self._e
        for code in codes:
            self._key_ui.write(e.EV_KEY, code, 1)
        self._key_ui.syn()
        time.sleep(0.03)
        for code in reversed(codes):
            self._key_ui.write(e.EV_KEY, code, 0)
        self._key_ui.syn()
        return True

    def _xdotool(self, *args: str) -> None:
        subprocess.run(["xdotool", *args], check=True)

    def _hold_super(self, down: bool) -> None:
        if down == self._super_held:
            return
        if self._key_ui is not None and self._e is not None:
            self._key_ui.write(self._e.EV_KEY, self._e.KEY_LEFTMETA, 1 if down else 0)
            self._key_ui.syn()
        elif shutil.which("ydotool"):
            subprocess.run(
                ["ydotool", "key", "--delay", "0", "super:1" if down else "super:0"],
                check=True,
                capture_output=True,
            )
        else:
            self._xdotool("keydown" if down else "keyup", "Super_L")
        self._super_held = down

    def _tap_tab(self, reverse: bool = False) -> None:
        if self._key_ui is not None and self._e is not None:
            e = self._e
            if reverse:
                self._key_ui.write(e.EV_KEY, e.KEY_LEFTSHIFT, 1)
            self._key_ui.write(e.EV_KEY, e.KEY_TAB, 1)
            self._key_ui.syn()
            time.sleep(0.03)
            self._key_ui.write(e.EV_KEY, e.KEY_TAB, 0)
            if reverse:
                self._key_ui.write(e.EV_KEY, e.KEY_LEFTSHIFT, 0)
            self._key_ui.syn()
            return
        if shutil.which("ydotool"):
            seq = "shift+tab" if reverse else "tab"
            subprocess.run(
                ["ydotool", "key", "--delay", "0", seq],
                check=True,
                capture_output=True,
            )
            return
        self._xdotool("key", "shift+Tab" if reverse else "Tab")

    def release_held(self) -> None:
        self._hold_super(False)

    def _press_super(self, with_tab: bool = False) -> None:
        if self._emit_uinput_super(with_tab):
            return
        if shutil.which("ydotool"):
            seq = "super+tab" if with_tab else "super"
            subprocess.run(
                ["ydotool", "key", "--delay", "0", seq],
                check=True,
                capture_output=True,
            )
            return
        combo = "Super_L+Tab" if with_tab else "Super_L"
        subprocess.run(["xdotool", "key", combo], check=True)

    def _emit_uinput_super(self, with_tab: bool) -> bool:
        if self._key_ui is None or self._e is None:
            return False
        e = self._e
        self._key_ui.write(e.EV_KEY, e.KEY_LEFTMETA, 1)
        if with_tab:
            self._key_ui.write(e.EV_KEY, e.KEY_TAB, 1)
            self._key_ui.syn()
            time.sleep(0.03)
            self._key_ui.write(e.EV_KEY, e.KEY_TAB, 0)
        self._key_ui.syn()
        time.sleep(0.03)
        self._key_ui.write(e.EV_KEY, e.KEY_LEFTMETA, 0)
        self._key_ui.syn()
        return True

    def execute(self, actions: list[SystemAction]) -> None:
        for action in actions:
            if action.type == SystemActionType.TOGGLE_LAUNCHER:
                self._press_super(False)
            elif action.type == SystemActionType.APP_SWITCH_HOLD:
                was_held = self._super_held
                self._hold_super(True)
                if not was_held:
                    time.sleep(0.22)
            elif action.type == SystemActionType.APP_SWITCH:
                was_held = self._super_held
                self._hold_super(True)
                if not was_held:
                    time.sleep(0.22)
                self._tap_tab(False)
            elif action.type == SystemActionType.APP_SWITCH_PREV:
                was_held = self._super_held
                self._hold_super(True)
                if not was_held:
                    time.sleep(0.22)
                self._tap_tab(True)
            elif action.type == SystemActionType.APP_SWITCH_END:
                self._hold_super(False)
            elif action.type == SystemActionType.WORKSPACE_SWITCH:
                e = self._e
                if e is not None:
                    self._press_combo("ctrl+Tab", "ctrl+tab", e.KEY_LEFTCTRL, e.KEY_TAB)
                else:
                    self._press_combo("ctrl+Tab", "ctrl+tab")
            elif action.type == SystemActionType.TAB_PREV:
                e = self._e
                if e is not None:
                    self._press_combo(
                        "ctrl+shift+Tab",
                        "ctrl+shift+tab",
                        e.KEY_LEFTCTRL,
                        e.KEY_LEFTSHIFT,
                        e.KEY_TAB,
                    )
                else:
                    self._press_combo("ctrl+shift+Tab", "ctrl+shift+tab")
            elif action.type == SystemActionType.GNOME_WORKSPACE_NEXT:
                e = self._e
                if e is not None:
                    self._press_combo("Super_L+Next", "super+pagedown", e.KEY_LEFTMETA, e.KEY_PAGEDOWN)
                else:
                    self._press_combo("Super_L+Next", "super+pagedown")
            elif action.type == SystemActionType.GNOME_WORKSPACE_PREV:
                e = self._e
                if e is not None:
                    self._press_combo("Super_L+Prior", "super+pageup", e.KEY_LEFTMETA, e.KEY_PAGEUP)
                else:
                    self._press_combo("Super_L+Prior", "super+pageup")
            elif action.type == SystemActionType.CLOSE_TAB:
                e = self._e
                if e is not None:
                    self._press_combo("ctrl+w", "ctrl+w", e.KEY_LEFTCTRL, e.KEY_W)
                else:
                    self._press_combo("ctrl+w", "ctrl+w")
            elif action.type == SystemActionType.MINIMIZE_WINDOW:
                # GNOME default: Super+H minimizes the focused window.
                e = self._e
                if e is not None:
                    self._press_combo("Super_L+h", "super+h", e.KEY_LEFTMETA, e.KEY_H)
                else:
                    self._press_combo("Super_L+h", "super+h")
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
