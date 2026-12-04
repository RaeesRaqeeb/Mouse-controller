from dataclasses import replace

import numpy as np

from gestures import ActionType, GestureEngine
from multi_hand import AssignedHands, HandObservation
from test_core import make_hand
from two_hand_gestures import SystemActionType, TwoHandGestureEngine

FRAME = (1280, 720)
SCREEN = (1920, 1080)


def _obs(label: str, center_x: float, center_y: float) -> HandObservation:
    norm = np.zeros((21, 3), dtype=float)
    norm[:, 0] = center_x
    norm[:, 1] = center_y
    px = np.zeros((21, 2), dtype=float)
    px[:, 0] = center_x * 1280
    px[:, 1] = center_y * 720
    return HandObservation(label=label, score=0.99, landmarks_norm=norm, landmarks_px=px)


def _pose_obs(label: str, pose: str, center=(640.0, 400.0), L=100.0) -> HandObservation:
    if pose == "ok":
        lm = make_hand("open", center=center, L=L)
        lm[4] = lm[8].copy()
    elif pose == "shaka":
        lm = make_hand("fist", center=center, L=L)
        open_pinky = make_hand("open", center=center, L=L)
        lm[17:21] = open_pinky[17:21]
        lm[1:5] = open_pinky[1:5]
    elif pose == "ring_pinch":
        lm = make_hand("fist", center=center, L=L)
        lm[4] = lm[16].copy()
    elif pose == "workspace":
        lm = make_hand("point", center=center, L=L)
        lm[4] = lm[12].copy()
    elif pose == "close_peace":
        lm = make_hand("peace", center=center, L=L)
        mid = (lm[8] + lm[12]) / 2.0
        lm[8] = mid
        lm[12] = mid
    else:
        lm = make_hand(pose, center=center, L=L)
    w, h = FRAME
    norm = np.zeros((21, 3), dtype=float)
    norm[:, 0] = lm[:, 0] / w
    norm[:, 1] = lm[:, 1] / h
    return HandObservation(label=label, score=0.99, landmarks_norm=norm, landmarks_px=lm)


def test_right_hand_pause_emits_no_move_when_fist_detected():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_right_pose("fist")
    out = engine.process(AssignedHands(left=None, right=_obs("right", 0.75, 0.40), rejected=[]), 0.0)
    assert out.mouse_actions == []


def test_right_index_thumb_pinch_emits_mouse_down_then_hold():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_right_pose("drag_start")
    out = engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.40), rejected=[]), 0.5)
    assert ActionType.MOUSE_DOWN in [a.type for a in out.mouse_actions]
    engine._debug_force_right_pose("drag_hold")
    hold = engine.process(AssignedHands(left=None, right=_obs("right", 0.71, 0.41), rejected=[]), 0.6)
    assert ActionType.MOVE in [a.type for a in hold.mouse_actions]
    assert ActionType.MOUSE_UP not in [a.type for a in hold.mouse_actions]
    assert hold.debug_state.get("right_pose") == "drag_hold"


def test_roi_box_follows_the_right_hand():
    from gestures import GestureConfig

    engine = TwoHandGestureEngine(SCREEN, GestureConfig(roi_margin=0.32, roi_placement="hand"))
    left = engine.process(
        AssignedHands(left=None, right=_obs("right", 0.30, 0.55), rejected=[]),
        0.0,
        frame_size=FRAME,
    )
    right = engine.process(
        AssignedHands(left=None, right=_obs("right", 0.75, 0.55), rejected=[]),
        0.1,
        frame_size=FRAME,
    )
    lx0, ly0, lx1, ly1 = left.roi_px
    rx0, ry0, rx1, ry1 = right.roi_px
    assert (lx0 + lx1) / 2 < (rx0 + rx1) / 2 - 100
    assert abs((ly0 + ly1) / 2 - 0.55 * FRAME[1]) < 40
    assert abs((ry0 + ry1) / 2 - 0.55 * FRAME[1]) < 40


def test_dual_rois_follow_each_hand_independently():
    from gestures import GestureConfig

    cfg = GestureConfig(roi_margin=0.28, roi_placement="dual")
    engine = TwoHandGestureEngine(SCREEN, cfg)
    a = engine.process(
        AssignedHands(
            left=_pose_obs("left", "open", center=(320.0, 400.0)),
            right=_pose_obs("right", "open", center=(900.0, 360.0)),
            rejected=[],
        ),
        0.0,
        frame_size=FRAME,
    )
    b = engine.process(
        AssignedHands(
            left=_pose_obs("left", "open", center=(400.0, 500.0)),
            right=_pose_obs("right", "open", center=(1000.0, 280.0)),
            rejected=[],
        ),
        0.1,
        frame_size=FRAME,
    )
    assert (a.roi_px[0] + a.roi_px[2]) / 2 < (b.roi_px[0] + b.roi_px[2]) / 2 - 50
    assert (a.left_roi_px[0] + a.left_roi_px[2]) / 2 < (b.left_roi_px[0] + b.left_roi_px[2]) / 2 - 40
    # Pads stick to palms: right pad rises when the right hand rises; left pad drops when left drops.
    assert (b.roi_px[1] + b.roi_px[3]) / 2 < (a.roi_px[1] + a.roi_px[3]) / 2 - 40
    assert (b.left_roi_px[1] + b.left_roi_px[3]) / 2 > (a.left_roi_px[1] + a.left_roi_px[3]) / 2 + 40


def test_dual_right_hand_pad_moves_cursor_anywhere_on_frame():
    from gestures import GestureConfig

    engine = TwoHandGestureEngine(SCREEN, GestureConfig(roi_margin=0.28, roi_placement="dual"))
    # Sticky right pad: cursor keeps moving even on the left half of the frame.
    out = engine.process(
        AssignedHands(left=None, right=_pose_obs("right", "open", center=(320.0, 360.0)), rejected=[]),
        0.0,
        frame_size=FRAME,
    )
    assert out.in_box
    assert any(a.type == ActionType.MOVE for a in out.mouse_actions)
    assert abs((out.roi_px[0] + out.roi_px[2]) / 2 - 320) < 60


def test_dual_left_hand_motion_does_not_kill_mouse():
    from gestures import GestureConfig

    engine = TwoHandGestureEngine(SCREEN, GestureConfig(roi_margin=0.28, roi_placement="dual"))
    right = _pose_obs("right", "open", center=(900.0, 360.0))
    left_a = _pose_obs("left", "open", center=(320.0, 360.0))
    left_b = _pose_obs("left", "open", center=(500.0, 200.0))
    engine.process(AssignedHands(left=left_a, right=right, rejected=[]), 0.0, frame_size=FRAME)
    out = engine.process(AssignedHands(left=left_b, right=right, rejected=[]), 0.1, frame_size=FRAME)
    assert out.in_box
    assert any(a.type == ActionType.MOVE for a in out.mouse_actions)
    assert abs((out.left_roi_px[0] + out.left_roi_px[2]) / 2 - 500) < 60


def test_quick_index_thumb_pinch_is_left_click_not_drag():
    engine = TwoHandGestureEngine(SCREEN)
    pinch = AssignedHands(left=None, right=_pose_obs("right", "pinch"), rejected=[])
    engine.process(pinch, 0.0, frame_size=FRAME)
    engine.process(pinch, 0.2, frame_size=FRAME)
    opened = engine.process(
        AssignedHands(left=None, right=_pose_obs("right", "open"), rejected=[]),
        0.4,
        frame_size=FRAME,
    )
    # First release is deferred so a second pinch can become a double-click.
    assert ActionType.CLICK not in [a.type for a in opened.mouse_actions]
    assert ActionType.MOUSE_DOWN not in [a.type for a in opened.mouse_actions]
    late = engine.process(
        AssignedHands(left=None, right=_pose_obs("right", "open"), rejected=[]),
        0.80,
        frame_size=FRAME,
    )
    types = [a.type for a in late.mouse_actions]
    assert ActionType.CLICK in types
    assert ActionType.DOUBLE_CLICK not in types
    assert ActionType.RIGHT_CLICK not in types
    assert ActionType.MOUSE_DOWN not in types
    assert ActionType.MOUSE_UP not in types


def test_two_quick_pinches_emit_double_click():
    engine = TwoHandGestureEngine(SCREEN)
    pinch = AssignedHands(left=None, right=_pose_obs("right", "pinch"), rejected=[])
    open_h = AssignedHands(left=None, right=_pose_obs("right", "open"), rejected=[])
    engine.process(pinch, 0.0, frame_size=FRAME)
    engine.process(open_h, 0.15, frame_size=FRAME)  # first release — pending
    engine.process(pinch, 0.28, frame_size=FRAME)   # second pinch
    second = engine.process(open_h, 0.40, frame_size=FRAME)
    types = [a.type for a in second.mouse_actions]
    assert ActionType.DOUBLE_CLICK in types
    assert ActionType.CLICK not in types
    assert ActionType.MOUSE_DOWN not in types
    # No stray single click after the double.
    later = engine.process(open_h, 0.90, frame_size=FRAME)
    assert ActionType.CLICK not in [a.type for a in later.mouse_actions]


def test_index_thumb_pinch_drag_only_after_hold():
    engine = TwoHandGestureEngine(SCREEN)
    pinch = AssignedHands(left=None, right=_pose_obs("right", "pinch"), rejected=[])
    early = engine.process(pinch, 0.0, frame_size=FRAME)
    assert ActionType.MOUSE_DOWN not in [a.type for a in early.mouse_actions]
    mid = engine.process(pinch, 1.0, frame_size=FRAME)
    assert ActionType.MOUSE_DOWN not in [a.type for a in mid.mouse_actions]
    armed = engine.process(pinch, 2.6, frame_size=FRAME)
    assert ActionType.MOUSE_DOWN in [a.type for a in armed.mouse_actions]
    hold = engine.process(
        AssignedHands(left=None, right=_pose_obs("right", "pinch", center=(700.0, 400.0)), rejected=[]),
        2.7,
        frame_size=FRAME,
    )
    assert ActionType.MOVE in [a.type for a in hold.mouse_actions]
    assert ActionType.MOUSE_UP not in [a.type for a in hold.mouse_actions]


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


def test_two_finger_right_hand_scrolls_up_when_raised():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    low = _pose_obs("right", "peace", center=(640.0, 480.0))
    engine.process(AssignedHands(left=None, right=low, rejected=[]), 0.0, frame_size=FRAME)
    high = _pose_obs("right", "peace", center=(640.0, 320.0))
    out = engine.process(AssignedHands(left=None, right=high, rejected=[]), 0.2, frame_size=FRAME)
    scrolls = [a for a in out.mouse_actions if a.type == ActionType.SCROLL]
    assert scrolls and scrolls[0].amount > 0
    assert out.debug_state.get("right_pose") == "scroll_up"


def test_two_finger_right_hand_scrolls_down_when_lowered():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    high = _pose_obs("right", "peace", center=(640.0, 320.0))
    engine.process(AssignedHands(left=None, right=high, rejected=[]), 0.0, frame_size=FRAME)
    low = _pose_obs("right", "peace", center=(640.0, 480.0))
    out = engine.process(AssignedHands(left=None, right=low, rejected=[]), 0.2, frame_size=FRAME)
    scrolls = [a for a in out.mouse_actions if a.type == ActionType.SCROLL]
    assert scrolls and scrolls[0].amount < 0
    assert out.debug_state.get("right_pose") == "scroll_down"


def test_pinch_drag_emits_move_while_held():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_right_pose("pinch")
    out = engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.40), rejected=[]), 0.5)
    assert ActionType.MOUSE_DOWN not in [a.type for a in out.mouse_actions]
    assert out.pointer_owner == "right"
    engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.40), rejected=[]), 3.1)
    hold = engine.process(AssignedHands(left=None, right=_obs("right", 0.71, 0.41), rejected=[]), 3.2)
    assert ActionType.MOUSE_DOWN in [a.type for a in hold.mouse_actions] or engine._dragging
    assert ActionType.MOVE in [a.type for a in hold.mouse_actions]


def test_left_ok_emits_toggle_launcher():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_left_pose("ok")
    out = engine.process(AssignedHands(left=_obs("left", 0.25, 0.40), right=None, rejected=[]), 0.0)
    assert [a.type for a in out.system_actions] == [SystemActionType.TOGGLE_LAUNCHER]


def test_left_peace_emits_toggle_volume_unlock():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_left_pose("peace")
    out = engine.process(AssignedHands(left=_obs("left", 0.25, 0.40), right=None, rejected=[]), 0.0)
    assert [a.type for a in out.system_actions] == [SystemActionType.TOGGLE_VOLUME_UNLOCK]


def test_left_shaka_emits_lock_all_controls():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_left_pose("shaka")
    out = engine.process(AssignedHands(left=_obs("left", 0.25, 0.40), right=None, rejected=[]), 0.0)
    assert [a.type for a in out.system_actions] == [SystemActionType.LOCK_ALL_CONTROLS]


def test_open_left_hand_does_not_open_overview():
    engine = TwoHandGestureEngine(SCREEN)
    hand = _pose_obs("left", "open", center=(400.0, 360.0))
    out = engine.process(AssignedHands(left=hand, right=None, rejected=[]), 0.0, frame_size=FRAME)
    types = [a.type for a in out.system_actions]
    assert SystemActionType.TOGGLE_LAUNCHER not in types
    assert types == []


def test_ok_palm_move_switches_gnome_workspace():
    engine = TwoHandGestureEngine(SCREEN)
    start = _pose_obs("left", "ok", center=(400.0, 360.0))
    first = engine.process(AssignedHands(left=start, right=None, rejected=[]), 0.0, frame_size=FRAME)
    assert SystemActionType.TOGGLE_LAUNCHER in [a.type for a in first.system_actions]
    moved = _pose_obs("left", "ok", center=(560.0, 360.0))
    out = engine.process(AssignedHands(left=moved, right=None, rejected=[]), 0.3, frame_size=FRAME)
    assert [a.type for a in out.system_actions] == [SystemActionType.GNOME_WORKSPACE_NEXT]


def test_open_left_hand_palm_move_cycles_applications():
    engine = TwoHandGestureEngine(SCREEN)
    left = _pose_obs("left", "open", center=(400.0, 360.0))
    engine.process(AssignedHands(left=left, right=None, rejected=[]), 0.0, frame_size=FRAME)
    right = _pose_obs("left", "open", center=(560.0, 360.0))
    out = engine.process(AssignedHands(left=right, right=None, rejected=[]), 0.3, frame_size=FRAME)
    assert [a.type for a in out.system_actions] == [SystemActionType.APP_SWITCH]
    left2 = _pose_obs("left", "open", center=(380.0, 360.0))
    back = engine.process(AssignedHands(left=left2, right=None, rejected=[]), 0.55, frame_size=FRAME)
    assert [a.type for a in back.system_actions] == [SystemActionType.APP_SWITCH_PREV]


def test_leaving_open_hand_releases_app_switcher():
    engine = TwoHandGestureEngine(SCREEN)
    engine.process(AssignedHands(left=_pose_obs("left", "open", center=(400.0, 360.0)), right=None, rejected=[]), 0.0, frame_size=FRAME)
    engine.process(AssignedHands(left=_pose_obs("left", "open", center=(560.0, 360.0)), right=None, rejected=[]), 0.3, frame_size=FRAME)
    out = engine.process(AssignedHands(left=_pose_obs("left", "fist"), right=None, rejected=[]), 0.5, frame_size=FRAME)
    assert SystemActionType.APP_SWITCH_END in [a.type for a in out.system_actions]


def test_workspace_index_flick_cycles_browser_tabs():
    engine = TwoHandGestureEngine(SCREEN)
    base = _pose_obs("left", "workspace", center=(400.0, 360.0))
    first = engine.process(AssignedHands(left=base, right=None, rejected=[]), 0.0, frame_size=FRAME)
    assert SystemActionType.WORKSPACE_SWITCH not in [a.type for a in first.system_actions]
    flicked = _pose_obs("left", "workspace", center=(520.0, 360.0))
    second = engine.process(AssignedHands(left=flicked, right=None, rejected=[]), 0.25, frame_size=FRAME)
    assert second.system_actions[0].type in (
        SystemActionType.WORKSPACE_SWITCH,
        SystemActionType.TAB_PREV,
    )


def test_left_fist_does_not_close_tab():
    engine = TwoHandGestureEngine(SCREEN)
    out = engine.process(
        AssignedHands(left=_pose_obs("left", "fist"), right=None, rejected=[]),
        0.0,
        frame_size=FRAME,
    )
    assert SystemActionType.CLOSE_TAB not in [a.type for a in out.system_actions]


def test_left_fist_short_hold_does_not_minimize():
    engine = TwoHandGestureEngine(SCREEN)
    hand = _pose_obs("left", "fist")
    engine.process(AssignedHands(left=hand, right=None, rejected=[]), 0.0, frame_size=FRAME)
    out = engine.process(AssignedHands(left=hand, right=None, rejected=[]), 0.9, frame_size=FRAME)
    assert SystemActionType.MINIMIZE_WINDOW not in [a.type for a in out.system_actions]


def test_left_fist_held_one_second_minimizes_once():
    engine = TwoHandGestureEngine(SCREEN)
    hand = _pose_obs("left", "fist")
    engine.process(AssignedHands(left=hand, right=None, rejected=[]), 0.0, frame_size=FRAME)
    mid = engine.process(AssignedHands(left=hand, right=None, rejected=[]), 0.5, frame_size=FRAME)
    assert SystemActionType.MINIMIZE_WINDOW not in [a.type for a in mid.system_actions]
    fired = engine.process(AssignedHands(left=hand, right=None, rejected=[]), 1.0, frame_size=FRAME)
    assert [a.type for a in fired.system_actions] == [SystemActionType.MINIMIZE_WINDOW]
    held = engine.process(AssignedHands(left=hand, right=None, rejected=[]), 1.5, frame_size=FRAME)
    assert SystemActionType.MINIMIZE_WINDOW not in [a.type for a in held.system_actions]
    assert held.debug_state.get("left_pose") == "fist"


def test_left_fist_can_minimize_again_after_release():
    engine = TwoHandGestureEngine(SCREEN)
    fist = _pose_obs("left", "fist")
    open_hand = _pose_obs("left", "open")
    engine.process(AssignedHands(left=fist, right=None, rejected=[]), 0.0, frame_size=FRAME)
    first = engine.process(AssignedHands(left=fist, right=None, rejected=[]), 1.0, frame_size=FRAME)
    assert SystemActionType.MINIMIZE_WINDOW in [a.type for a in first.system_actions]
    engine.process(AssignedHands(left=open_hand, right=None, rejected=[]), 1.2, frame_size=FRAME)
    engine.process(AssignedHands(left=fist, right=None, rejected=[]), 1.4, frame_size=FRAME)
    second = engine.process(AssignedHands(left=fist, right=None, rejected=[]), 2.4, frame_size=FRAME)
    assert [a.type for a in second.system_actions] == [SystemActionType.MINIMIZE_WINDOW]


def test_forced_left_fist_uses_same_hold_timing():
    engine = TwoHandGestureEngine(SCREEN)
    engine._debug_force_left_pose("fist")
    hand = _obs("left", 0.25, 0.40)
    engine.process(AssignedHands(left=hand, right=None, rejected=[]), 0.0)
    early = engine.process(AssignedHands(left=hand, right=None, rejected=[]), 0.9)
    assert SystemActionType.MINIMIZE_WINDOW not in [a.type for a in early.system_actions]
    late = engine.process(AssignedHands(left=hand, right=None, rejected=[]), 1.0)
    assert [a.type for a in late.system_actions] == [SystemActionType.MINIMIZE_WINDOW]


def _crossed_index_obs(label: str, mcp, tip) -> HandObservation:
    obs = _pose_obs(label, "point", center=((mcp[0] + tip[0]) / 2, (mcp[1] + tip[1]) / 2))
    px = obs.landmarks_px.copy()
    px[5] = np.array(mcp, dtype=float)
    px[6] = (np.array(mcp) + np.array(tip)) / 2.0
    px[7] = (np.array(mcp) * 0.25 + np.array(tip) * 0.75)
    px[8] = np.array(tip, dtype=float)
    return replace(obs, landmarks_px=px)


def test_both_index_fingers_forming_x_closes_tab():
    engine = TwoHandGestureEngine(SCREEN)
    left = _crossed_index_obs("left", (520.0, 360.0), (640.0, 480.0))
    right = _crossed_index_obs("right", (760.0, 360.0), (620.0, 480.0))
    hands = AssignedHands(left=left, right=right, rejected=[])
    early = engine.process(hands, 0.0, frame_size=FRAME)
    assert SystemActionType.CLOSE_TAB not in [a.type for a in early.system_actions]
    out = engine.process(hands, 0.40, frame_size=FRAME)
    assert SystemActionType.CLOSE_TAB in [a.type for a in out.system_actions]


def test_two_open_hands_do_not_close_tab():
    """Regression: dual-hand trackpad use must not fire Ctrl+W and kill the Streamlit tab."""
    engine = TwoHandGestureEngine(SCREEN)
    left = _pose_obs("left", "open", center=(400.0, 360.0))
    right = _pose_obs("right", "open", center=(900.0, 400.0))
    hands = AssignedHands(left=left, right=right, rejected=[])
    engine.process(hands, 0.0, frame_size=FRAME)
    out = engine.process(hands, 0.50, frame_size=FRAME)
    assert SystemActionType.CLOSE_TAB not in [a.type for a in out.system_actions]


def test_workspace_flick_right_is_tab_prev_left_is_next():
    """Mirrored frame: index flick right → Ctrl+Shift+Tab; left → Ctrl+Tab."""
    engine = TwoHandGestureEngine(SCREEN)
    base = _pose_obs("left", "workspace", center=(400.0, 360.0))
    engine.process(AssignedHands(left=base, right=None, rejected=[]), 0.0, frame_size=FRAME)
    rightward = _pose_obs("left", "workspace", center=(520.0, 360.0))
    prev = engine.process(AssignedHands(left=rightward, right=None, rejected=[]), 0.25, frame_size=FRAME)
    assert [a.type for a in prev.system_actions] == [SystemActionType.TAB_PREV]
    engine2 = TwoHandGestureEngine(SCREEN)
    engine2.process(AssignedHands(left=base, right=None, rejected=[]), 0.0, frame_size=FRAME)
    leftward = _pose_obs("left", "workspace", center=(280.0, 360.0))
    nxt = engine2.process(AssignedHands(left=leftward, right=None, rejected=[]), 0.25, frame_size=FRAME)
    assert [a.type for a in nxt.system_actions] == [SystemActionType.WORKSPACE_SWITCH]


def test_workspace_flick_rebound_does_not_fire_opposite_tab():
    """After next (down), returning the index up must not fire previous."""
    engine = TwoHandGestureEngine(SCREEN)
    rest = _pose_obs("left", "workspace", center=(400.0, 360.0))
    down = _pose_obs("left", "workspace", center=(400.0, 480.0))
    engine.process(AssignedHands(left=rest, right=None, rejected=[]), 0.0, frame_size=FRAME)
    nxt = engine.process(AssignedHands(left=down, right=None, rejected=[]), 0.25, frame_size=FRAME)
    assert [a.type for a in nxt.system_actions] == [SystemActionType.WORKSPACE_SWITCH]
    rebound = engine.process(AssignedHands(left=rest, right=None, rejected=[]), 0.40, frame_size=FRAME)
    assert rebound.system_actions == []
    # Same-direction again after rebound should still advance (continuous next).
    again = engine.process(AssignedHands(left=down, right=None, rejected=[]), 0.65, frame_size=FRAME)
    assert [a.type for a in again.system_actions] == [SystemActionType.WORKSPACE_SWITCH]


def test_workspace_flick_rebound_ignores_opposite_after_prev():
    """After previous (up), returning down must not fire next."""
    engine = TwoHandGestureEngine(SCREEN)
    rest = _pose_obs("left", "workspace", center=(400.0, 400.0))
    up = _pose_obs("left", "workspace", center=(400.0, 280.0))
    engine.process(AssignedHands(left=rest, right=None, rejected=[]), 0.0, frame_size=FRAME)
    prev = engine.process(AssignedHands(left=up, right=None, rejected=[]), 0.25, frame_size=FRAME)
    assert [a.type for a in prev.system_actions] == [SystemActionType.TAB_PREV]
    rebound = engine.process(AssignedHands(left=rest, right=None, rejected=[]), 0.40, frame_size=FRAME)
    assert rebound.system_actions == []


def test_left_hand_never_moves_the_cursor():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    left = _pose_obs("left", "open", center=(400.0, 360.0))
    right = _pose_obs("right", "open", center=(900.0, 400.0))
    left_only = engine.process(
        AssignedHands(left=left, right=None, rejected=[]),
        0.0,
        pointer_owner="left",
        frame_size=FRAME,
    )
    assert left_only.mouse_actions == []
    assert left_only.pointer_owner == "none"
    both = engine.process(
        AssignedHands(left=left, right=right, rejected=[]),
        0.1,
        pointer_owner="left",
        frame_size=FRAME,
    )
    moves = [a for a in both.mouse_actions if a.type == ActionType.MOVE]
    assert moves
    mapper = GestureEngine(SCREEN)
    palm = right.landmarks_px[[0, 5, 9, 13, 17]]
    ax, ay = float(palm[:, 0].mean()), float(palm[:, 1].mean())
    sx, sy = mapper.map_to_screen(ax, ay, *FRAME)
    assert abs(moves[0].x - sx) < 3
    assert abs(moves[0].y - sy) < 3


def test_right_hand_still_moves_when_left_owner_requested():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    right = _pose_obs("right", "open", center=(900.0, 400.0))
    out = engine.process(
        AssignedHands(left=None, right=right, rejected=[]),
        0.0,
        pointer_owner="left",
        frame_size=FRAME,
    )
    assert out.pointer_owner == "right"
    assert any(a.type == ActionType.MOVE for a in out.mouse_actions)


def test_left_volume_set_emits_set_volume_with_value():
    engine = TwoHandGestureEngine(screen_size=(1920, 1080))
    engine._debug_force_left_pose("volume_set")
    out = engine.process(AssignedHands(left=_obs("left", 0.25, 0.40), right=None, rejected=[]), 0.0)
    assert [a.type for a in out.system_actions] == [SystemActionType.SET_VOLUME]
    assert out.system_actions[0].value is not None


def test_right_idle_pose_still_moves_cursor():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    engine._debug_force_right_pose("idle")
    out = engine.process(AssignedHands(left=None, right=_pose_obs("right", "open"), rejected=[]), 0.0, frame_size=FRAME)
    assert any(a.type == ActionType.MOVE for a in out.mouse_actions)


def test_right_open_hand_moves_cursor():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    out = engine.process(AssignedHands(left=None, right=_pose_obs("right", "open"), rejected=[]), 0.0, frame_size=FRAME)
    assert any(a.type == ActionType.MOVE for a in out.mouse_actions)
    assert out.pointer_owner == "right"


def test_pointer_maps_palm_not_index_tip():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    hand = _pose_obs("right", "open", center=(640.0, 400.0))
    out = engine.process(AssignedHands(left=None, right=hand, rejected=[]), 0.0, frame_size=FRAME)
    moves = [a for a in out.mouse_actions if a.type == ActionType.MOVE]
    mapper = GestureEngine(SCREEN)
    tip = hand.landmarks_px[8]
    sx, sy = mapper.map_to_screen(float(tip[0]), float(tip[1]), *FRAME)
    assert moves
    assert abs(moves[0].x - sx) > 2 or abs(moves[0].y - sy) > 2


def test_open_hand_move_uses_roi_screen_mapping_not_wrist_pixels():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    hand = _pose_obs("right", "open", center=(640.0, 400.0))
    out = engine.process(AssignedHands(left=None, right=hand, rejected=[]), 0.0, frame_size=FRAME)
    moves = [a for a in out.mouse_actions if a.type == ActionType.MOVE]
    assert moves
    wrist_x, wrist_y = int(hand.landmarks_px[0, 0]), int(hand.landmarks_px[0, 1])
    assert (moves[0].x, moves[0].y) != (wrist_x, wrist_y)
    assert 0 <= moves[0].x < SCREEN[0]
    assert 0 <= moves[0].y < SCREEN[1]


def test_landmark_pinch_does_not_mouse_down_immediately():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    assigned = AssignedHands(left=None, right=_pose_obs("right", "pinch"), rejected=[])
    out = engine.process(assigned, 0.0, frame_size=FRAME)
    types = [a.type for a in out.mouse_actions]
    assert ActionType.MOUSE_DOWN not in types


def test_landmark_fist_emits_no_move():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    out = engine.process(AssignedHands(left=None, right=_pose_obs("right", "fist"), rejected=[]), 0.0, frame_size=FRAME)
    assert out.mouse_actions == []


def test_landmark_ok_emits_toggle_launcher_once():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    assigned = AssignedHands(left=_pose_obs("left", "ok"), right=None, rejected=[])
    first = engine.process(assigned, 0.0, frame_size=FRAME)
    second = engine.process(assigned, 0.05, frame_size=FRAME)
    assert [a.type for a in first.system_actions] == [SystemActionType.TOGGLE_LAUNCHER]
    assert second.system_actions == []


def test_landmark_open_volume_requires_unlock():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    assigned = AssignedHands(left=_pose_obs("left", "open"), right=None, rejected=[])
    locked = engine.process(assigned, 0.0, frame_size=FRAME, volume_unlocked=False)
    assert not any(a.type == SystemActionType.SET_VOLUME for a in locked.system_actions)
    unlocked = engine.process(assigned, 0.2, frame_size=FRAME, volume_unlocked=True)
    vols = [a for a in unlocked.system_actions if a.type == SystemActionType.SET_VOLUME]
    assert vols and vols[0].value is not None


def test_release_emits_mouse_up_after_drag():
    engine = TwoHandGestureEngine(screen_size=SCREEN)
    engine._debug_force_right_pose("drag_start")
    engine.process(AssignedHands(left=None, right=_obs("right", 0.70, 0.40), rejected=[]), 0.5)
    up = engine.release()
    assert [a.type for a in up] == [ActionType.MOUSE_UP]
    assert engine.release() == []
