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
            if not self.state.launcher_mode:
                self.state.pointer_owner = "right"
        elif command == VoiceCommand.VOICE_DEACTIVATE:
            self.state = GateState()
        return self.state

    def route(self, frame: TwoHandFrameOutput) -> tuple[list[Action], list[SystemAction], GateState]:
        if not self.state.armed:
            return [], [], self.state

        inbound = list(frame.system_actions)
        outbound = list(inbound)
        if any(a.type == SystemActionType.TOGGLE_LAUNCHER for a in inbound):
            self.state.launcher_mode = not self.state.launcher_mode
            self.state.pointer_owner = "left" if self.state.launcher_mode else "right"
        for action in inbound:
            if action.type == SystemActionType.LOCK_ALL_CONTROLS:
                self.state.controls_locked = True
            elif action.type == SystemActionType.TOGGLE_VOLUME_UNLOCK:
                self.state.volume_unlocked = not self.state.volume_unlocked
                if not self.state.volume_unlocked:
                    outbound.append(SystemAction(SystemActionType.ROLLBACK_VOLUME))
                    self.state.volume_baseline = None
            elif action.type == SystemActionType.ROLLBACK_VOLUME:
                self.state.volume_baseline = None

        if not self.state.volume_unlocked:
            outbound = [a for a in outbound if a.type != SystemActionType.SET_VOLUME]

        if self.state.controls_locked:
            return [], [], self.state

        mouse_actions = list(frame.mouse_actions)
        if self.state.launcher_mode:
            self.state.pointer_owner = "left"
            if frame.pointer_owner != "left":
                mouse_actions = []
        return mouse_actions, outbound, self.state
