"""Unit tests for filters.py and gestures.py (no camera / OS access needed).

Run:  python -m pytest -q
"""

import math
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from filters import LowPassFilter, OneEuroFilter, smoothing_factor  # noqa: E402
from gestures import (  # noqa: E402
    ActionType,
    FingerStateDetector,
    FSMState,
    GestureEvent,
    GestureConfig,
    GestureEngine,
    extract_features,
    palm_scale,
    to_pixel_landmarks,
)

FRAME = (1280, 720)
SCREEN = (1920, 1080)
DT = 1 / 30


# --------------------------------------------------------------------------- #
# Synthetic hand builder (image coords, y grows downward, palm facing camera)
# --------------------------------------------------------------------------- #
_MCP = {"index": (-0.35, -0.95), "middle": (0.0, -1.0), "ring": (0.30, -0.95), "pinky": (0.55, -0.85)}
_ORDER = ["index", "middle", "ring", "pinky"]


def make_hand(pose="point", center=(640, 500), L=100.0):
    """Return (21, 2) pixel landmarks. Poses: point, pinch, mid_pinch, peace, open, fist."""
    open_f = {
        "point": {"index"},
        "pinch": set(),
        "mid_pinch": {"index"},
        "peace": {"index", "middle"},
        "open": set(_ORDER),
        "fist": set(),
    }[pose]
    pts = np.zeros((21, 2))
    pts[0] = (0, 0)
    for k, name in enumerate(_ORDER):
        base = 5 + 4 * k
        mx, my = _MCP[name]
        pts[base] = (mx, my)
        if name in open_f:
            pts[base + 1] = (mx, my - 0.45)
            pts[base + 2] = (mx, my - 0.75)
            pts[base + 3] = (mx, my - 1.00)
        else:
            pts[base + 1] = (mx, my - 0.35)
            pts[base + 2] = (mx, my - 0.15)
            pts[base + 3] = (mx, my + 0.10)
    # thumb
    pts[1] = (-0.25, -0.15)
    pts[2] = (-0.45, -0.35)
    pts[3] = (-0.60, -0.50)
    if pose == "open":
        pts[4] = (-0.85, -0.70)
    elif pose == "peace":
        pts[4] = (0.05, -0.62)       # thumb holding ring/pinky down
    elif pose == "pinch":
        # index half bent, tip meeting the thumb tip
        pts[6] = (-0.40, -1.35)
        pts[7] = (-0.45, -1.48)
        pts[8] = (-0.50, -1.50)
        pts[4] = (-0.52, -1.47)
    elif pose == "mid_pinch":
        pts[4] = (pts[12][0] - 0.02, pts[12][1] + 0.02)
    else:  # point / fist: thumb tucked across the palm
        pts[4] = (0.0, -0.60)
    return pts * L + np.asarray(center, dtype=float)


class Driver:
    """Feeds frames to the engine at 30 fps and collects actions."""

    def __init__(self, **cfg):
        self.engine = GestureEngine(SCREEN, GestureConfig(**cfg))
        self.t = 0.0
        self.actions = []

    def step(self, pose=None, n=1, **kw):
        out = None
        for _ in range(n):
            lm = None if pose is None else make_hand(pose, **kw)
            out = self.engine.process(lm, FRAME, self.t)
            self.actions.extend(out.actions)
            self.t += DT
        return out

    def types(self):
        return [a.type for a in self.actions if a.type != ActionType.MOVE]

    def clear(self):
        self.actions = []


# --------------------------------------------------------------------------- #
# filters.py
# --------------------------------------------------------------------------- #
def test_smoothing_factor_range_and_validation():
    a = smoothing_factor(1 / 30, 1.0)
    assert 0 < a < 1
    assert smoothing_factor(1 / 30, 100.0) > a
    with pytest.raises(ValueError):
        smoothing_factor(0, 1.0)
    with pytest.raises(ValueError):
        smoothing_factor(0.1, 0)


def test_low_pass_filter():
    lp = LowPassFilter(0.5)
    assert lp(10) == 10          # first sample passes through
    assert lp(0) == 5
    assert lp.last_raw == 0 and lp.last_filtered == 5
    lp.reset()
    assert not lp.initialized
    with pytest.raises(ValueError):
        LowPassFilter(0)


def test_one_euro_constant_signal():
    f = OneEuroFilter(min_cutoff=0.8, beta=0.02)
    for i in range(50):
        y = f(42.0, i * DT)
    assert y == pytest.approx(42.0)


def test_one_euro_suppresses_stationary_jitter():
    rng = random.Random(0)
    f = OneEuroFilter(min_cutoff=0.8, beta=0.02)
    raw, out = [], []
    for i in range(300):
        x = 500 + rng.gauss(0, 4)
        raw.append(x)
        out.append(f(x, i * DT))
    assert np.std(out[50:]) < 0.35 * np.std(raw[50:])


def test_one_euro_beta_reduces_lag_on_fast_motion():
    def lag(beta):
        f = OneEuroFilter(min_cutoff=0.8, beta=beta)
        y = 0.0
        for i in range(30):
            x = i * 60.0           # 1800 px/s sweep
            y = f(x, i * DT)
        return x - y

    assert lag(0.02) < 0.25 * lag(0.0)


def test_one_euro_duplicate_timestamp_and_params():
    f = OneEuroFilter()
    f(1.0, 0.0)
    f(2.0, 0.0)  # must not divide by zero
    f.min_cutoff = 2.0
    f.beta = 0.1
    with pytest.raises(ValueError):
        f.min_cutoff = 0
    with pytest.raises(ValueError):
        f.beta = -1
    f.reset()
    assert not f.initialized


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def test_to_pixel_landmarks_shape_and_scaling():
    norm = np.full((21, 3), 0.5)
    px = to_pixel_landmarks(norm, 1280, 720)
    assert px.shape == (21, 2)
    assert tuple(px[0]) == (640, 360)
    with pytest.raises(ValueError):
        to_pixel_landmarks(np.zeros((5, 2)), 10, 10)


def test_depth_invariant_normalisation():
    near = extract_features(make_hand("point", L=180), FingerStateDetector())
    far = extract_features(make_hand("point", L=55), FingerStateDetector())
    assert near.palm_scale == pytest.approx(180, rel=1e-6)
    assert far.palm_scale == pytest.approx(55, rel=1e-6)
    assert near.pinch_index == pytest.approx(far.pinch_index, rel=1e-6)
    assert near.pinch_middle == pytest.approx(far.pinch_middle, rel=1e-6)


@pytest.mark.parametrize(
    "pose,expected",
    [
        ("point", (False, True, False, False, False)),
        ("peace", (False, True, True, False, False)),
        ("open", (True, True, True, True, True)),
        ("fist", (False, False, False, False, False)),
    ],
)
def test_finger_states(pose, expected):
    assert extract_features(make_hand(pose), FingerStateDetector()).fingers == expected


def test_palm_scale_is_wrist_to_middle_mcp():
    lm = make_hand("open", L=123)
    assert palm_scale(lm) == pytest.approx(123)


# --------------------------------------------------------------------------- #
# FSM
# --------------------------------------------------------------------------- #
def test_tracking_moves_cursor():
    d = Driver()
    d.step("point", 10, center=(500, 450))
    start = d.engine.cursor
    out = d.step("point", 20, center=(700, 450))
    assert out.state == FSMState.TRACKING
    assert out.indicator == "tracking"
    assert d.engine.cursor[0] > start[0] + 300
    assert any(a.type == ActionType.MOVE for a in d.actions)


def test_quick_pinch_left_click_and_cursor_freeze():
    d = Driver()
    d.step("point", 15)
    d.clear()
    frozen = d.engine.cursor
    out = d.step("pinch", 3)
    assert out.state == FSMState.PINCH
    assert out.indicator == "active"
    assert d.engine.cursor == frozen                       # anti-Heisenberg
    d.step("point", 3)
    assert d.types() == [ActionType.CLICK]
    assert d.actions[-1].x == frozen[0] or d.actions[0].x == frozen[0]


def test_pinch_hold_becomes_drag_and_releases():
    d = Driver()
    d.step("point", 15, center=(600, 450))
    d.clear()
    d.step("pinch", 80, center=(600, 450))                 # ~2.67 s > 2.5 s hold
    assert d.types() == [ActionType.MOUSE_DOWN]
    assert d.engine.state == FSMState.DRAGGING
    down_pos = d.engine.cursor
    d.step("pinch", 15, center=(750, 450))                 # drag to the right
    assert d.engine.cursor[0] > down_pos[0] + 200
    d.step("point", 2, center=(750, 450))
    assert d.types() == [ActionType.MOUSE_DOWN, ActionType.MOUSE_UP]
    assert not d.engine.dragging


def test_drag_start_does_not_jump():
    d = Driver()
    d.step("point", 15, center=(600, 450))
    d.step("pinch", 74, center=(600, 450))
    assert not d.engine.dragging
    frozen = d.engine.cursor
    d.step("pinch", 3, center=(600, 450))
    assert d.engine.state == FSMState.DRAGGING
    assert abs(d.engine.cursor[0] - frozen[0]) <= 2 and abs(d.engine.cursor[1] - frozen[1]) <= 2


def test_right_click_with_cooldown():
    d = Driver()
    d.step("point", 10)
    d.step("open", 1)          # thumb away from middle -> arm right click
    d.step("point", 1)
    d.engine._right_armed = True  # point pose has thumb tucked; arm explicitly for the test
    d.clear()
    d.step("mid_pinch", 3)
    assert d.types() == [ActionType.RIGHT_CLICK]
    assert d.engine.state == FSMState.RIGHT_CLICK
    # release and re-pinch quickly (< 0.6 s): suppressed by cooldown
    d.step("peace", 2)
    d.step("mid_pinch", 2)
    assert d.types().count(ActionType.RIGHT_CLICK) == 1
    # after cooldown it fires again
    d.step("peace", 20)
    d.step("mid_pinch", 2)
    assert d.types().count(ActionType.RIGHT_CLICK) == 2


def test_tucked_thumb_never_right_clicks():
    d = Driver()
    d.step("point", 10)
    d.clear()
    d.step("mid_pinch", 10)
    assert ActionType.RIGHT_CLICK not in d.types()


def test_peace_sign_scrolls_with_hand_delta():
    d = Driver(scroll_sensitivity=18)
    d.step("peace", 5, center=(640, 500))
    d.clear()
    out = d.step("peace", 30, center=(640, 430))           # hand up 0.7 palms
    assert out.state == FSMState.SCROLLING
    ups = sum(a.amount for a in d.actions if a.type == ActionType.SCROLL)
    assert ups > 5
    d.clear()
    d.step("peace", 30, center=(640, 570))                 # hand down
    downs = sum(a.amount for a in d.actions if a.type == ActionType.SCROLL)
    assert downs < 0


def test_scroll_deadzone_is_silent():
    d = Driver()
    d.step("peace", 60, center=(640, 500))
    assert not [a for a in d.actions if a.type == ActionType.SCROLL]


def test_palm_clutch_releases_drag_and_freezes():
    d = Driver()
    d.step("point", 15, center=(600, 450))
    d.step("pinch", 80, center=(600, 450))
    assert d.engine.dragging
    out = d.step("open", 4, center=(600, 450))
    assert out.state == FSMState.CLUTCH
    assert d.types()[-1] == ActionType.MOUSE_UP
    assert not d.engine.dragging
    frozen = d.engine.cursor
    d.step("open", 20, center=(450, 500))                  # reposition hand
    assert d.engine.cursor == frozen


def test_resume_after_clutch_glides_instead_of_jumping():
    d = Driver()
    d.step("point", 20, center=(640, 400))
    frozen = d.engine.cursor
    d.step("open", 5, center=(640, 400))
    d.step("open", 10, center=(450, 500))
    d.step("point", 4, center=(450, 500))                  # debounce back to pointing
    first = d.engine.cursor
    assert abs(first[0] - frozen[0]) < 40 and abs(first[1] - frozen[1]) < 40   # no jump
    d.step("point", 40, center=(450, 500))
    target = d.engine.map_to_screen(450 - 35, 500 - 195, *FRAME)
    assert abs(d.engine.cursor[0] - target[0]) <= 3                            # absolute again
    assert abs(d.engine.cursor[1] - target[1]) <= 3


def test_pre_click_band_freezes_cursor():
    d = Driver()
    d.step("point", 15, center=(600, 450))
    frozen = d.engine.cursor
    lm = make_hand("point", center=(650, 450))
    # move the thumb tip into the band threshold < ratio < threshold*1.25
    L = palm_scale(lm)
    lm[4] = lm[8] + np.array([0.0, 0.29 * L])
    out = d.engine.process(lm, FRAME, d.t)
    assert out.state == FSMState.PRE_CLICK
    assert out.indicator == "pre_click"
    assert d.engine.cursor == frozen


def test_fist_does_not_click():
    d = Driver()
    d.step("point", 10)
    d.clear()
    d.step("fist", 20)
    d.step("point", 5)
    assert ActionType.CLICK not in d.types()


def test_hand_loss_grace_then_release():
    d = Driver()
    d.step("point", 15)
    d.step("pinch", 80)
    assert d.engine.dragging
    d.step(None, 3)                                        # 0.1 s dropout: keep drag
    assert d.engine.dragging
    d.step(None, 10)                                       # long loss: release
    assert not d.engine.dragging
    assert d.engine.state == FSMState.NO_HAND
    assert d.types()[-1] == ActionType.MOUSE_UP


def test_reset_releases_drag():
    d = Driver()
    d.step("point", 15)
    d.step("pinch", 80)
    acts = d.engine.reset()
    assert [a.type for a in acts] == [ActionType.MOUSE_UP]
    assert d.engine.state == FSMState.NO_HAND


def test_update_config_propagates_to_filters():
    e = GestureEngine(SCREEN)
    e.update_config(min_cutoff=1.7, beta=0.05, roi_margin=0.3)
    assert e._fx.min_cutoff == 1.7 and e._fy.beta == 0.05
    assert e.roi(1000, 1000) == (300, 300, 700, 700)


def test_roi_mapping_corners():
    e = GestureEngine(SCREEN, GestureConfig(roi_margin=0.25))
    assert e.map_to_screen(320, 180, *FRAME) == (0.0, 0.0)
    assert e.map_to_screen(960, 540, *FRAME) == (SCREEN[0] - 1, SCREEN[1] - 1)
    assert e.map_to_screen(0, 0, *FRAME) == (0.0, 0.0)  # clamped


def test_roi_sits_bottom_center():
    e = GestureEngine(SCREEN, GestureConfig(roi_margin=0.32, roi_placement="bottom"))
    x0, y0, x1, y1 = e.roi(1280, 720)
    assert x0 > 0 and x1 < 1280
    assert (x0 + x1) / 2 == pytest.approx(640, abs=2)
    assert y0 > 720 * 0.3
    assert y1 > 720 * 0.9


def test_roi_follows_hand_origin():
    e = GestureEngine(SCREEN, GestureConfig(roi_margin=0.32, roi_placement="hand"))
    left = e.roi(1280, 720, origin=(300, 400))
    right = e.roi(1280, 720, origin=(980, 400))
    assert (left[0] + left[2]) / 2 < (right[0] + right[2]) / 2 - 200


def test_dual_rois_follow_independent_hand_origins():
    e = GestureEngine(SCREEN, GestureConfig(roi_margin=0.28, roi_placement="dual"))
    left = e.left_roi(1280, 720, origin=(300, 420))
    right = e.right_roi(1280, 720, origin=(980, 300))
    assert abs((left[0] + left[2]) / 2 - 300) < 3
    assert abs((left[1] + left[3]) / 2 - 420) < 3
    assert abs((right[0] + right[2]) / 2 - 980) < 3
    assert abs((right[1] + right[3]) / 2 - 300) < 3
    # Moving one origin must not move the other pad.
    left2 = e.left_roi(1280, 720, origin=(360, 500))
    assert (left2[0] + left2[2]) / 2 > (left[0] + left[2]) / 2 + 40
    assert e.right_roi(1280, 720, origin=(980, 300)) == right
    assert e.roi(1280, 720, origin=(980, 300)) == right


def test_dual_map_to_screen_uses_stable_mapping_roi():
    e = GestureEngine(SCREEN, GestureConfig(roi_margin=0.25, roi_placement="dual"))
    # Absolute cursor maps through the stable mapping region, not the sticky overlay pad.
    x0, y0, x1, y1 = e.mapping_roi(*FRAME)
    assert e.map_to_screen(x0, y0, *FRAME) == (0.0, 0.0)
    assert e.map_to_screen(x1, y1, *FRAME) == (SCREEN[0] - 1, SCREEN[1] - 1)
    sticky = e.right_roi(*FRAME, origin=(900, 400))
    assert sticky != e.mapping_roi(*FRAME)


# --------------------------------------------------------------------------- #
# Leaving the Active Trackpad box
# --------------------------------------------------------------------------- #
def test_leaving_box_freezes_and_reports_event():
    d = Driver()
    d.step("point", 15, center=(640, 450))
    out = d.step("point", 1, center=(1150, 450))           # index tip far right of the box
    assert out.state == FSMState.OUT_OF_BOX
    assert GestureEvent.LEFT_BOX in out.events
    assert out.indicator == "out" and not out.in_box
    frozen = d.engine.cursor
    d.step("point", 10, center=(1150, 300))
    assert d.engine.cursor == frozen


def test_reentering_box_glides_back_without_jump():
    d = Driver()
    d.step("point", 20, center=(640, 450))
    d.step("point", 10, center=(1150, 450))                # out of the box
    frozen = d.engine.cursor
    out = d.step("point", 1, center=(500, 450))            # back in, far away
    assert GestureEvent.ENTERED_BOX in out.events
    assert abs(d.engine.cursor[0] - frozen[0]) < 40
    d.step("point", 40, center=(500, 450))
    target = d.engine.map_to_screen(500 - 35, 450 - 195, *FRAME)
    assert abs(d.engine.cursor[0] - target[0]) <= 3


def test_edge_tolerance_pins_cursor_to_screen_edge():
    d = Driver()
    d.step("point", 30, center=(1050, 450))                # tip just right of the box (within tolerance)
    assert d.engine.state == FSMState.TRACKING
    assert d.engine.cursor[0] == SCREEN[0] - 1


def test_hand_cut_off_by_frame_counts_as_out_of_box():
    d = Driver()
    d.step("point", 15, center=(640, 450))
    out = d.step("point", 2, center=(640, 715))            # wrist at the bottom edge of the frame
    assert out.state == FSMState.OUT_OF_BOX


def test_pinch_cancelled_when_leaving_box_does_not_click():
    d = Driver()
    d.step("point", 15, center=(640, 450))
    d.clear()
    d.step("pinch", 3, center=(640, 450))
    d.step("pinch", 5, center=(1150, 450))                 # leave the box mid-pinch
    d.step("point", 5, center=(640, 450))
    assert ActionType.CLICK not in d.types()


def test_drag_survives_brief_exit_but_drops_after_window():
    d = Driver()
    d.step("point", 15, center=(640, 450))
    d.step("pinch", 80, center=(640, 450))
    assert d.engine.dragging
    d.step("pinch", 6, center=(1150, 450))                 # 0.2 s outside: still held
    assert d.engine.dragging
    d.step("pinch", 15, center=(1150, 450))                # > 0.5 s outside: dropped
    assert not d.engine.dragging
    assert d.types()[-1] == ActionType.MOUSE_UP


# --------------------------------------------------------------------------- #
# Scrolling robustness
# --------------------------------------------------------------------------- #
def test_scroll_ignores_depth_change():
    d = Driver()
    d.step("peace", 10, center=(640, 500), L=100)
    d.clear()
    # hand moves straight away from the camera: shrinks around its palm centroid (650, 425)
    d.step("peace", 30, center=(642, 485), L=80)
    assert not [a for a in d.actions if a.type == ActionType.SCROLL]


def test_scroll_anchor_survives_brief_pose_break():
    d = Driver()
    d.step("peace", 10, center=(640, 500))
    d.step("peace", 15, center=(640, 430))
    d.step("point", 4, center=(640, 430))                  # peace sign broken for ~0.13 s
    d.clear()
    d.step("peace", 10, center=(640, 430))
    assert sum(a.amount for a in d.actions if a.type == ActionType.SCROLL) > 0


def test_scroll_amount_is_smooth_per_frame():
    d = Driver(scroll_sensitivity=18)
    d.step("peace", 10, center=(640, 500))
    d.clear()
    d.step("peace", 30, center=(640, 430))
    amounts = [a.amount for a in d.actions if a.type == ActionType.SCROLL]
    assert amounts and max(amounts) < 2.0                  # fractional lines every frame, no bursts


def test_single_frame_pose_flicker_does_not_change_state():
    d = Driver()
    d.step("point", 15, center=(640, 450))
    out = d.step("peace", 1, center=(640, 450))
    assert out.state == FSMState.TRACKING
