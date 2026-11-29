from control_gate import ControlGate, GateState, VoiceCommand
from gestures import Action, ActionType
from two_hand_gestures import SystemAction, SystemActionType, TwoHandFrameOutput


def test_voice_activate_arms_the_gate():
    gate = ControlGate()
    state = gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    assert state.armed is True


def test_launcher_mode_transfers_pointer_to_left_hand():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    frame = TwoHandFrameOutput(
        mouse_actions=[Action(ActionType.MOVE, 100, 100)],
        system_actions=[SystemAction(SystemActionType.TOGGLE_LAUNCHER)],
        pointer_owner="right",
        debug_state={},
    )
    _, system_actions, state = gate.route(frame)
    assert state.launcher_mode is True
    assert state.pointer_owner == "left"
    assert system_actions[0].type == SystemActionType.TOGGLE_LAUNCHER


def test_shaka_locks_all_controls():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    frame = TwoHandFrameOutput(
        mouse_actions=[],
        system_actions=[SystemAction(SystemActionType.LOCK_ALL_CONTROLS)],
        pointer_owner="right",
        debug_state={},
    )
    _, _, state = gate.route(frame)
    assert state.controls_locked is True


def test_toggle_volume_unlock_sets_flag():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    frame = TwoHandFrameOutput(
        mouse_actions=[],
        system_actions=[SystemAction(SystemActionType.TOGGLE_VOLUME_UNLOCK)],
        pointer_owner="right",
        debug_state={},
    )
    _, _, state = gate.route(frame)
    assert state.volume_unlocked is True
