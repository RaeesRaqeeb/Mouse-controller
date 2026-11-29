from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from gestures import Action
from two_hand_gestures import SystemAction, SystemActionType, TwoHandFrameOutput


class VoiceCommand(str, Enum):
    VOICE_ACTIVATE = "voice_activate"
    VOICE_DEACTIVATE = "voice_deactivate"


@dataclass
class GateState:
    armed: bool = False
    controls_locked: bool = False
    launcher_mode: bool = False
    volume_unlocked: bool = False
    pointer_owner: str = "none"
    volume_baseline: int | None = None


class ControlGate:
    def __init__(self) -> None:
        self.state = GateState()

    def handle_voice(self, command: VoiceCommand) -> GateState:
        if command == VoiceCommand.VOICE_ACTIVATE:
            self.state.armed = True
            self.state.pointer_owner = "right"
        elif command == VoiceCommand.VOICE_DEACTIVATE:
            self.state = GateState()
        return self.state

    def route(self, frame: TwoHandFrameOutput) -> tuple[list[Action], list[SystemAction], GateState]:
        system_actions = list(frame.system_actions)
        if any(a.type == SystemActionType.TOGGLE_LAUNCHER for a in system_actions):
            self.state.launcher_mode = not self.state.launcher_mode
            self.state.pointer_owner = "left" if self.state.launcher_mode else "right"
        for action in system_actions:
            if action.type == SystemActionType.LOCK_ALL_CONTROLS:
                self.state.controls_locked = True
            elif action.type == SystemActionType.TOGGLE_VOLUME_UNLOCK:
                self.state.volume_unlocked = not self.state.volume_unlocked
            elif action.type == SystemActionType.SET_VOLUME:
                if self.state.volume_unlocked and self.state.volume_baseline is None and action.value is not None:
                    self.state.volume_baseline = int(action.value)
            elif action.type == SystemActionType.ROLLBACK_VOLUME:
                self.state.volume_baseline = None
        if not self.state.armed or self.state.controls_locked:
            return [], system_actions, self.state
        mouse_actions = list(frame.mouse_actions)
        if self.state.launcher_mode:
            self.state.pointer_owner = "left"
            if frame.pointer_owner != "left":
                mouse_actions = []
        return mouse_actions, system_actions, self.state
