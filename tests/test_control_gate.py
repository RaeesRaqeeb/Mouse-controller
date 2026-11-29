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


def test_launcher_mode_does_not_forward_right_hand_mouse_move():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.TOGGLE_LAUNCHER)],
            pointer_owner="right",
            debug_state={},
        )
    )
    mouse_actions, _, state = gate.route(
        TwoHandFrameOutput(
            mouse_actions=[Action(ActionType.MOVE, 100, 100)],
            system_actions=[],
            pointer_owner="right",
            debug_state={},
        )
    )
    assert state.launcher_mode is True
    assert state.pointer_owner == "left"
    assert mouse_actions == []


def test_launcher_mode_forwards_left_hand_mouse_move():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.TOGGLE_LAUNCHER)],
            pointer_owner="right",
            debug_state={},
        )
    )
    mouse_actions, _, state = gate.route(
        TwoHandFrameOutput(
            mouse_actions=[Action(ActionType.MOVE, 200, 200)],
            system_actions=[],
            pointer_owner="left",
            debug_state={},
        )
    )
    assert state.launcher_mode is True
    assert [a.type for a in mouse_actions] == [ActionType.MOVE]


def test_set_volume_does_not_use_target_as_gate_baseline():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.TOGGLE_VOLUME_UNLOCK)],
            pointer_owner="right",
            debug_state={},
        )
    )
    _, _, state = gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.SET_VOLUME, value=40.0)],
            pointer_owner="right",
            debug_state={},
        )
    )
    assert state.volume_unlocked is True
    assert state.volume_baseline is None


def test_disarmed_route_drops_system_actions():
    gate = ControlGate()
    mouse, system, state = gate.route(
        TwoHandFrameOutput(
            mouse_actions=[Action(ActionType.MOVE, 1, 1)],
            system_actions=[SystemAction(SystemActionType.TOGGLE_LAUNCHER)],
            pointer_owner="right",
            debug_state={},
        )
    )
    assert state.armed is False
    assert mouse == []
    assert system == []
    assert state.launcher_mode is False


def test_controls_locked_drops_system_actions():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.LOCK_ALL_CONTROLS)],
            pointer_owner="right",
            debug_state={},
        )
    )
    mouse, system, state = gate.route(
        TwoHandFrameOutput(
            mouse_actions=[Action(ActionType.MOVE, 1, 1)],
            system_actions=[SystemAction(SystemActionType.WORKSPACE_SWITCH)],
            pointer_owner="right",
            debug_state={},
        )
    )
    assert state.controls_locked is True
    assert mouse == []
    assert system == []


def test_volume_unlock_cancel_emits_rollback():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.TOGGLE_VOLUME_UNLOCK)],
            pointer_owner="right",
            debug_state={},
        )
    )
    _, system, state = gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.TOGGLE_VOLUME_UNLOCK)],
            pointer_owner="right",
            debug_state={},
        )
    )
    assert state.volume_unlocked is False
    assert any(a.type == SystemActionType.ROLLBACK_VOLUME for a in system)


def test_voice_deactivate_clears_launcher_and_pointer_owner():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    gate.state.launcher_mode = True
    gate.state.pointer_owner = "left"
    state = gate.handle_voice(VoiceCommand.VOICE_DEACTIVATE)
    assert state.armed is False
    assert state.launcher_mode is False
    assert state.pointer_owner == "none"


def test_set_volume_suppressed_until_volume_unlocked():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    mouse, system, state = gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.SET_VOLUME, value=40.0)],
            pointer_owner="right",
            debug_state={},
        )
    )
    assert state.volume_unlocked is False
    assert system == []
    assert mouse == []


def test_rollback_volume_clears_baseline():
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.TOGGLE_VOLUME_UNLOCK)],
            pointer_owner="right",
            debug_state={},
        )
    )
    gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.SET_VOLUME, value=40.0)],
            pointer_owner="right",
            debug_state={},
        )
    )
    _, system_actions, state = gate.route(
        TwoHandFrameOutput(
            mouse_actions=[],
            system_actions=[SystemAction(SystemActionType.ROLLBACK_VOLUME)],
            pointer_owner="right",
            debug_state={},
        )
    )
    assert any(a.type == SystemActionType.ROLLBACK_VOLUME for a in system_actions)
    assert state.volume_baseline is None

