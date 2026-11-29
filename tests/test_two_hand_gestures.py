import numpy as np

from multi_hand import AssignedHands, HandObservation
from two_hand_gestures import TwoHandGestureEngine
from gestures import ActionType


def _obs(label: str, center_x: float, center_y: float) -> HandObservation:
    norm = np.zeros((21, 3), dtype=float)
    norm[:, 0] = center_x
    norm[:, 1] = center_y
    px = np.zeros((21, 2), dtype=float)
    px[:, 0] = center_x * 1280
    px[:, 1] = center_y * 720
    return HandObservation(label=label, score=0.99, landmarks_norm=norm, landmarks_px=px)


def test_right_open_hand_moves_cursor():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    out = engine.process(AssignedHands(left=None, right=_obs("right", 0.75, 0.40), rejected=[]), 0.0)
    assert any(a.type == ActionType.MOVE for a in out.mouse_actions)
    assert out.pointer_owner == "right"


def test_right_hand_pause_emits_no_move_when_fist_detected():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_right_pose("fist")
    out = engine.process(AssignedHands(left=None, right=_obs("right", 0.75, 0.40), rejected=[]), 0.0)
    assert out.mouse_actions == []


def test_right_index_thumb_pinch_emits_mouse_down_then_hold():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_right_pose("drag_start")
    out = engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.40), rejected=[]), 0.5)
    assert [a.type for a in out.mouse_actions] == [ActionType.MOUSE_DOWN]
    engine._debug_force_right_pose("drag_hold")
    hold = engine.process(AssignedHands(left=None, right=_obs("right", 0.71, 0.41), rejected=[]), 0.6)
    assert ActionType.MOVE not in [a.type for a in hold.mouse_actions]
    assert ActionType.MOUSE_UP not in [a.type for a in hold.mouse_actions]
    assert hold.debug_state.get("right_pose") == "drag_hold"


def test_right_middle_pinch_emits_single_right_click():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_right_pose("right_click")
    out = engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.40), rejected=[]), 0.5)
    assert [a.type for a in out.mouse_actions] == [ActionType.RIGHT_CLICK]


def test_right_thumb_ring_pinch_emits_middle_click():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_right_pose("middle_click")
    out = engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.40), rejected=[]), 0.5)
    assert [a.type for a in out.mouse_actions] == [ActionType.MIDDLE_CLICK]
    assert ActionType.MOVE not in [a.type for a in out.mouse_actions]


def test_right_index_middle_close_emits_scroll():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_right_pose("scroll_up")
    up = engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.40), rejected=[]), 0.5)
    assert [a.type for a in up.mouse_actions] == [ActionType.SCROLL]
    assert up.mouse_actions[0].amount > 0
    engine._debug_force_right_pose("scroll_down")
    down = engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.50), rejected=[]), 0.6)
    assert [a.type for a in down.mouse_actions] == [ActionType.SCROLL]
    assert down.mouse_actions[0].amount < 0


def test_freeze_on_pinch_does_not_emit_move():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_right_pose("pinch")
    out = engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.40), rejected=[]), 0.5)
    assert not any(a.type == ActionType.MOVE for a in out.mouse_actions)
    assert out.pointer_owner == "right"
