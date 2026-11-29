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


def test_right_middle_pinch_emits_single_right_click():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_right_pose("right_click")
    out = engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.40), rejected=[]), 0.5)
    assert [a.type for a in out.mouse_actions] == [ActionType.RIGHT_CLICK]
