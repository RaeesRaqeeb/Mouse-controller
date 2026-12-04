"""
Geometric hand-feature extraction and the gesture Finite-State Machine (FSM).

This module is pure computation: it never touches the camera or the OS cursor.
It consumes 21 MediaPipe hand landmarks (in pixel space of the mirrored frame)
and emits a list of abstract ``Action`` objects that ``app.py`` executes.

Gesture map
-----------
1. Index up, others curled         -> cursor tracking (1€-filtered)
2. Index+Thumb quick pinch         -> left click (fires on release)
3. Index+Thumb pinch held > 2.5 s  -> drag (mouseDown ... mouseUp on release)
4. Middle+Thumb pinch, index up    -> right click (0.6 s cooldown)
5. Index+Middle up (peace sign)    -> continuous vertical scroll
6. All five fingers open           -> clutch: freeze cursor, release any drag

Design notes
------------
* Depth invariance: every distance is divided by the palm scale
  |wrist(0) - middle_MCP(9)|, a rigid bone segment that barely deforms with
  finger motion, so thresholds hold whether the hand is 30 cm or 90 cm away.
* Absolute mapping: the Active Trackpad box maps 1:1 onto the screen, so a hand
  position always means the same cursor position. After any freeze (pre-click,
  scroll, clutch, leaving the box, losing the hand) the cursor glides back to
  the hand's position over ~0.3 s instead of jumping.
* Out-of-box guard: when the index tip leaves the box (plus a small tolerance
  used to reach the screen edges) or the hand is cut off by the camera frame,
  the FSM enters OUT_OF_BOX: the cursor freezes and no new gesture can start,
  because landmarks at the frame edge are unreliable.
* Pose debouncing: a finger-pose change must persist ~80 ms before it counts,
  so one bad frame cannot flip tracking into scroll or clutch.
* Anti-Heisenberg stabilisation: when the index-thumb ratio enters the pre-pinch
  band (< threshold * 1.25) cursor updates freeze, so the finger flexion that
  produces the click cannot drag the pointer off a small target.
* Edge-triggered clicks: a pinch is only armed after the fingers have been
  clearly apart, so a thumb resting on a curled finger never machine-guns clicks.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

from filters import OneEuroFilter

# --------------------------------------------------------------------------- #
# MediaPipe hand topology
# --------------------------------------------------------------------------- #
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

NUM_LANDMARKS = 21
FINGER_NAMES: Tuple[str, ...] = ("Thumb", "Index", "Middle", "Ring", "Pinky")

# (tip, pip) for the four long fingers
_LONG_FINGERS: Tuple[Tuple[int, int], ...] = (
    (INDEX_TIP, INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP, RING_PIP),
    (PINKY_TIP, PINKY_PIP),
)

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm base
)


# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #
class FSMState(str, Enum):
    NO_HAND = "NO_HAND"
    OUT_OF_BOX = "OUT_OF_BOX"
    IDLE = "IDLE"
    TRACKING = "TRACKING"
    PRE_CLICK = "PRE_CLICK"
    PINCH = "PINCH"
    DRAGGING = "DRAGGING"
    RIGHT_CLICK = "RIGHT_CLICK"
    SCROLLING = "SCROLLING"
    CLUTCH = "CLUTCH"


class ActionType(str, Enum):
    MOVE = "move"
    CLICK = "click"
    MOUSE_DOWN = "mouse_down"
    MOUSE_UP = "mouse_up"
    RIGHT_CLICK = "right_click"
    MIDDLE_CLICK = "middle_click"
    SCROLL = "scroll"


@dataclass(frozen=True)
class Action:
    type: ActionType
    x: Optional[int] = None
    y: Optional[int] = None
    amount: float = 0.0   # SCROLL only: lines this frame (+ up / - down), fractional


class GestureEvent(str, Enum):
    HAND_FOUND = "hand_found"
    HAND_LOST = "hand_lost"
    LEFT_BOX = "left_box"
    ENTERED_BOX = "entered_box"


@dataclass(frozen=True)
class HandFeatures:
    palm_scale: float          # px, |wrist - middle MCP|
    pinch_index: float         # |thumb tip - index tip|  / palm_scale
    pinch_middle: float        # |thumb tip - middle tip| / palm_scale
    index_reach: float         # |wrist - index tip|      / palm_scale
    fingers: Tuple[bool, bool, bool, bool, bool]  # open/closed, thumb..pinky


@dataclass
class GestureConfig:
    pinch_threshold: float = 0.26
    pre_click_factor: float = 1.25     # pre-pinch velocity deadband
    release_factor: float = 1.15       # hysteresis for releasing a pinch
    hold_time: float = 2.50            # s, pinch hold that becomes a drag
    right_click_cooldown: float = 0.60  # s
    scroll_sensitivity: float = 18.0   # lines / s at one palm-length past the deadzone (x2)
    scroll_deadzone: float = 0.12      # palm-lengths of vertical displacement ignored
    scroll_anchor_hold: float = 0.35   # s a broken peace sign keeps its scroll anchor
    roi_margin: float = 0.22           # fraction of frame trimmed left/right (larger = less hand travel)
    roi_gap: float = 0.06              # centre gap between dual left/right pads (fraction of frame width)
    roi_bottom_pad: float = 0.05       # unused unless roi_placement is bottom
    roi_placement: str = "center"      # "center", "bottom", "hand", or "dual"
    box_tolerance: float = 0.06        # fraction of frame outside the box still tracked (edge pinning)
    frame_edge_margin: float = 0.01    # landmarks closer than this to the frame edge = hand cut off
    out_of_box_drag_release: float = 0.5  # s outside the box before an active drag is dropped
    pose_debounce: float = 0.08        # s a finger pose must persist before it counts
    catchup_tau: float = 0.10          # s, time constant of the post-freeze glide
    min_cutoff: float = 0.8
    beta: float = 0.020
    d_cutoff: float = 1.0
    min_pinch_reach: float = 1.0       # index tip must be this far from wrist (palms)
    hand_loss_grace: float = 0.20      # s of missing hand tolerated before release
    right_click_lookback: float = 0.10  # s, right-click at pre-approach position

    def __post_init__(self) -> None:
        if not 0.0 <= self.roi_margin < 0.5:
            raise ValueError("roi_margin must be in [0, 0.5)")
        if not 0.0 <= self.roi_gap < 0.4:
            raise ValueError("roi_gap must be in [0, 0.4)")
        if self.roi_placement == "dual" and (2.0 * self.roi_margin + self.roi_gap) >= 1.0:
            raise ValueError("roi_margin and roi_gap leave no room for dual pads")
        if self.pinch_threshold <= 0:
            raise ValueError("pinch_threshold must be > 0")
        if self.pre_click_factor < self.release_factor:
            raise ValueError("pre_click_factor must be >= release_factor")
        if self.catchup_tau <= 0:
            raise ValueError("catchup_tau must be > 0")


@dataclass
class GestureOutput:
    state: FSMState
    actions: List[Action] = field(default_factory=list)
    events: List[GestureEvent] = field(default_factory=list)
    cursor: Tuple[int, int] = (0, 0)
    tip_px: Optional[Tuple[int, int]] = None
    in_box: bool = False
    indicator: str = "frozen"          # tracking | pre_click | active | out | frozen
    hold_progress: Optional[float] = None
    scroll_rate: float = 0.0           # lines / s
    features: Optional[HandFeatures] = None
    roi_px: Tuple[int, int, int, int] = (0, 0, 0, 0)
    left_roi_px: Tuple[int, int, int, int] = (0, 0, 0, 0)

# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def to_pixel_landmarks(landmarks_norm: Sequence[Sequence[float]], width: int, height: int) -> np.ndarray:
    """Convert MediaPipe normalised (x, y[, z]) landmarks into (21, 2) pixel coords.

    Converting before measuring keeps distances isotropic on non-square frames.
    """
    arr = np.asarray(landmarks_norm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != NUM_LANDMARKS or arr.shape[1] < 2:
        raise ValueError(f"expected ({NUM_LANDMARKS}, >=2) landmarks, got {arr.shape}")
    return arr[:, :2] * np.array([width, height], dtype=np.float64)


def _dist(lm: np.ndarray, a: int, b: int) -> float:
    return float(math.hypot(lm[a, 0] - lm[b, 0], lm[a, 1] - lm[b, 1]))


def palm_scale(lm: np.ndarray) -> float:
    """Rigid depth reference: Euclidean distance wrist(0) -> middle MCP(9)."""
    return _dist(lm, WRIST, MIDDLE_MCP)


def normalized_distance(lm: np.ndarray, a: int, b: int, scale: Optional[float] = None) -> float:
    s = palm_scale(lm) if scale is None else scale
    return _dist(lm, a, b) / max(s, 1e-6)


class FingerStateDetector:
    """Topological open/closed detector with per-finger hysteresis.

    Long fingers: open when the tip is clearly farther from the wrist than the
    PIP joint (ratio |0-tip| / |0-pip|). This is rotation invariant: it works
    with the hand tilted or pointing sideways.

    Thumb: open when its tip is far from the pinky MCP (17) relative to palm
    scale, i.e. abducted away from the palm rather than tucked across it.
    """

    def __init__(
        self,
        finger_open: float = 1.18,
        finger_close: float = 1.06,
        thumb_open: float = 1.05,
        thumb_close: float = 0.92,
    ) -> None:
        if finger_close >= finger_open or thumb_close >= thumb_open:
            raise ValueError("close thresholds must be below open thresholds")
        self.finger_open = finger_open
        self.finger_close = finger_close
        self.thumb_open = thumb_open
        self.thumb_close = thumb_close
        self._state: List[bool] = [False] * 5

    def reset(self) -> None:
        self._state = [False] * 5

    @staticmethod
    def _hysteresis(prev: bool, value: float, lo: float, hi: float) -> bool:
        if value > hi:
            return True
        if value < lo:
            return False
        return prev

    def detect(self, lm: np.ndarray, scale: Optional[float] = None) -> Tuple[bool, bool, bool, bool, bool]:
        s = palm_scale(lm) if scale is None else scale
        thumb_ratio = _dist(lm, THUMB_TIP, PINKY_MCP) / max(s, 1e-6)
        self._state[0] = self._hysteresis(self._state[0], thumb_ratio, self.thumb_close, self.thumb_open)
        for i, (tip, pip) in enumerate(_LONG_FINGERS, start=1):
            ratio = _dist(lm, WRIST, tip) / max(_dist(lm, WRIST, pip), 1e-6)
            self._state[i] = self._hysteresis(self._state[i], ratio, self.finger_close, self.finger_open)
        return tuple(self._state)  # type: ignore[return-value]


def extract_features(lm: np.ndarray, detector: FingerStateDetector) -> HandFeatures:
    s = palm_scale(lm)
    return HandFeatures(
        palm_scale=s,
        pinch_index=normalized_distance(lm, THUMB_TIP, INDEX_TIP, s),
        pinch_middle=normalized_distance(lm, THUMB_TIP, MIDDLE_TIP, s),
        index_reach=normalized_distance(lm, WRIST, INDEX_TIP, s),
        fingers=detector.detect(lm, s),
    )


# --------------------------------------------------------------------------- #
# Gesture engine (FSM)
# --------------------------------------------------------------------------- #
_ACTIVE_STATES = {FSMState.PINCH, FSMState.DRAGGING, FSMState.RIGHT_CLICK}
_PALM_POINTS = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]


class GestureEngine:
    """Turns per-frame landmarks into FSM states and OS-agnostic actions."""

    def __init__(self, screen_size: Tuple[int, int], config: Optional[GestureConfig] = None) -> None:
        self.screen_w, self.screen_h = int(screen_size[0]), int(screen_size[1])
        if self.screen_w <= 0 or self.screen_h <= 0:
            raise ValueError("screen size must be positive")
        self.config = config or GestureConfig()
        self.detector = FingerStateDetector()
        self._fx = OneEuroFilter(self.config.min_cutoff, self.config.beta, self.config.d_cutoff)
        self._fy = OneEuroFilter(self.config.min_cutoff, self.config.beta, self.config.d_cutoff)
        # scroll channel: vertical pixel position of the palm centroid
        self._fscroll = OneEuroFilter(min_cutoff=1.0, beta=0.01, d_cutoff=1.0)
        self.reset()

    # ------------------------------------------------------------------ API
    def update_config(self, **changes) -> None:
        self.config = replace(self.config, **changes)
        for f in (self._fx, self._fy):
            f.min_cutoff = self.config.min_cutoff
            f.beta = self.config.beta
            f.d_cutoff = self.config.d_cutoff

    def set_screen_size(self, screen_size: Tuple[int, int]) -> None:
        self.screen_w, self.screen_h = int(screen_size[0]), int(screen_size[1])
        self.cursor = self._clamp(*self.cursor)

    def release(self) -> List[Action]:
        """Abort any in-flight pinch/drag/right-click (e.g. when the UI reruns).

        Returns a mouse_up action if a drag was live, so the OS button is never left held.
        """
        actions: List[Action] = []
        if getattr(self, "_dragging", False):
            actions.append(Action(ActionType.MOUSE_UP, *self.cursor))
        self._dragging = False
        self._pinch_active = False
        self._right_active = False
        self._left_armed = False
        return actions

    def reset(self) -> List[Action]:
        """Reset filters, glide offset and FSM. Returns a mouse_up if a drag was live."""
        actions = self.release()
        self.state = FSMState.NO_HAND
        self.cursor: Tuple[int, int] = (self.screen_w // 2, self.screen_h // 2)
        self._offset = np.zeros(2)
        self._was_moving = False
        self._pinch_t0 = 0.0
        self._right_armed = False
        self._last_right_click = -1e9
        self._scroll_anchor: Optional[float] = None
        self._scroll_palm = 1.0
        self._scroll_last = -1e9
        self._last_t: Optional[float] = None
        self._last_seen = -1e9
        self._in_box = True
        self._out_since = 0.0
        self._stable_fingers: Optional[Tuple[bool, ...]] = None
        self._pose_candidate: Optional[Tuple[bool, ...]] = None
        self._pose_since = 0.0
        self._history: Deque[Tuple[float, int, int]] = deque(maxlen=90)
        self._fx.reset()
        self._fy.reset()
        self._fscroll.reset()
        self.detector.reset()
        return actions

    @property
    def dragging(self) -> bool:
        return self._dragging

    def mapping_roi(self, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        """Stable camera-to-screen region. Independent of a hand-following overlay."""
        if self.config.roi_placement == "dual":
            return self.right_roi(frame_w, frame_h)
        m = self.config.roi_margin
        return (int(frame_w * m), int(frame_h * m), int(frame_w * (1.0 - m)), int(frame_h * (1.0 - m)))

    def _dual_vertical(self, frame_h: int) -> Tuple[int, int]:
        m = self.config.roi_margin
        return int(frame_h * m), int(frame_h * (1.0 - m))

    def left_roi(
        self,
        frame_w: int,
        frame_h: int,
        origin: Tuple[float, float] | None = None,
    ) -> Tuple[int, int, int, int]:
        """Fixed left-hand trackpad (user's left side of the mirrored frame)."""
        del origin  # fixed pads never follow the hand
        m = self.config.roi_margin
        gap = self.config.roi_gap
        y0, y1 = self._dual_vertical(frame_h)
        x0 = int(frame_w * m)
        x1 = int(frame_w * (0.5 - gap / 2.0))
        if x1 <= x0:
            x1 = x0 + 1
        return (x0, y0, x1, y1)

    def right_roi(
        self,
        frame_w: int,
        frame_h: int,
        origin: Tuple[float, float] | None = None,
    ) -> Tuple[int, int, int, int]:
        """Fixed right-hand trackpad (user's right side of the mirrored frame)."""
        del origin  # fixed pads never follow the hand
        m = self.config.roi_margin
        gap = self.config.roi_gap
        y0, y1 = self._dual_vertical(frame_h)
        x0 = int(frame_w * (0.5 + gap / 2.0))
        x1 = int(frame_w * (1.0 - m))
        if x1 <= x0:
            x1 = x0 + 1
        return (x0, y0, x1, y1)

    def roi(
        self,
        frame_w: int,
        frame_h: int,
        origin: Tuple[float, float] | None = None,
    ) -> Tuple[int, int, int, int]:
        if self.config.roi_placement == "dual":
            return self.right_roi(frame_w, frame_h, origin=origin)
        m = self.config.roi_margin
        x0 = int(frame_w * m)
        x1 = int(frame_w * (1.0 - m))
        if self.config.roi_placement == "hand" and origin is not None:
            bw = max(int(frame_w * (1.0 - 2.0 * m)), 1)
            bh = max(int(frame_h * (1.0 - 2.0 * m)), 1)
            cx, cy = origin
            hx = int(round(cx - bw / 2.0))
            hy = int(round(cy - bh / 2.0))
            hx = max(0, min(hx, frame_w - bw))
            hy = max(0, min(hy, frame_h - bh))
            return (hx, hy, hx + bw, hy + bh)
        if self.config.roi_placement != "bottom":
            return (x0, int(frame_h * m), x1, int(frame_h * (1.0 - m)))
        box_h = max(int(frame_h * (1.0 - 2.0 * m)), 1)
        pad = int(frame_h * self.config.roi_bottom_pad)
        y1 = frame_h - pad
        y0 = y1 - box_h
        if y0 < 0:
            y0 = 0
            y1 = min(frame_h, box_h)
        return (x0, y0, x1, y1)

    def map_to_screen(self, x: float, y: float, frame_w: int, frame_h: int) -> Tuple[float, float]:
        """Map a frame pixel inside the ROI onto absolute screen coordinates (clamped)."""
        if self.config.roi_placement in ("hand", "dual"):
            x0, y0, x1, y1 = self.mapping_roi(frame_w, frame_h)
        else:
            x0, y0, x1, y1 = self.roi(frame_w, frame_h)
        nx = min(max((x - x0) / max(x1 - x0, 1), 0.0), 1.0)
        ny = min(max((y - y0) / max(y1 - y0, 1), 0.0), 1.0)
        return nx * (self.screen_w - 1), ny * (self.screen_h - 1)

    def _point_in_roi(
        self,
        x: float,
        y: float,
        roi: Tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
    ) -> bool:
        x0, y0, x1, y1 = roi
        tx, ty = self.config.box_tolerance * frame_w, self.config.box_tolerance * frame_h
        return (x0 - tx) <= x <= (x1 + tx) and (y0 - ty) <= y <= (y1 + ty)

    def tip_in_box(self, x: float, y: float, frame_w: int, frame_h: int) -> bool:
        """Inside the mouse ROI plus a small tolerance (so screen edges stay reachable)."""
        return self._point_in_roi(x, y, self.roi(frame_w, frame_h), frame_w, frame_h)

    def tip_in_left_box(self, x: float, y: float, frame_w: int, frame_h: int) -> bool:
        """Inside the left-hand trackpad plus tolerance (dual placement)."""
        return self._point_in_roi(x, y, self.left_roi(frame_w, frame_h), frame_w, frame_h)

    def hand_cut_off(self, lm: np.ndarray, frame_w: int, frame_h: int) -> bool:
        """True when any landmark touches/leaves the camera frame (MediaPipe extrapolates those)."""
        mx = self.config.frame_edge_margin * frame_w
        my = self.config.frame_edge_margin * frame_h
        return bool(
            (lm[:, 0] < mx).any() or (lm[:, 0] > frame_w - mx).any()
            or (lm[:, 1] < my).any() or (lm[:, 1] > frame_h - my).any()
        )

    # --------------------------------------------------------------- core
    def process(
        self,
        landmarks_px: Optional[np.ndarray],
        frame_size: Tuple[int, int],
        timestamp: float,
    ) -> GestureOutput:
        frame_w, frame_h = int(frame_size[0]), int(frame_size[1])
        roi = self.roi(frame_w, frame_h)
        dt = 0.0 if self._last_t is None else max(0.0, min(timestamp - self._last_t, 0.1))
        self._last_t = timestamp

        if landmarks_px is None:
            return self._handle_no_hand(timestamp, roi)

        lm = np.asarray(landmarks_px, dtype=np.float64)
        events: List[GestureEvent] = []
        if self.state == FSMState.NO_HAND:
            # fresh acquisition: don't smooth across the gap
            self._fx.reset()
            self._fy.reset()
            self._fscroll.reset()
            self._stable_fingers = None
            events.append(GestureEvent.HAND_FOUND)
        self._last_seen = timestamp

        feat = extract_features(lm, self.detector)
        fingers = self._debounce(feat.fingers, timestamp)
        thumb, index, middle, ring, pinky = fingers
        cfg = self.config
        thr = cfg.pinch_threshold
        pre = thr * cfg.pre_click_factor
        rel = thr * cfg.release_factor
        pi, pm = feat.pinch_index, feat.pinch_middle

        # Always feed the filters so they stay warm while the cursor is frozen.
        tip = (float(lm[INDEX_TIP, 0]), float(lm[INDEX_TIP, 1]))
        mx, my = self.map_to_screen(tip[0], tip[1], frame_w, frame_h)
        fx = self._fx(mx, timestamp)
        fy = self._fy(my, timestamp)
        # palm centroid (wrist + 4 MCPs) is the steadiest point on the hand for scrolling
        palm_y = self._fscroll(float(lm[_PALM_POINTS, 1].mean()), timestamp)

        in_box = self.tip_in_box(tip[0], tip[1], frame_w, frame_h) and not self.hand_cut_off(lm, frame_w, frame_h)
        if in_box != self._in_box:
            events.append(GestureEvent.ENTERED_BOX if in_box else GestureEvent.LEFT_BOX)
            if not in_box:
                self._out_since = timestamp
            self._in_box = in_box

        pointer_pose = index and not middle and not ring and not pinky
        actions: List[Action] = []
        move = False
        hold_progress: Optional[float] = None
        scroll_rate = 0.0
        new_state: FSMState

        # Arm edge-triggered clicks only when fingers are clearly apart (and in the box).
        if in_box and pointer_pose and pi > pre:
            self._left_armed = True
        if in_box and index and pm > pre and pi > pre:
            self._right_armed = True

        # 0. Out of the box / hand cut off by the frame: freeze, start nothing.
        if not in_box and not (self._dragging and timestamp - self._out_since < cfg.out_of_box_drag_release):
            if self._dragging:
                actions.append(Action(ActionType.MOUSE_UP, *self.cursor))
            self._dragging = False
            self._pinch_active = False      # an unfinished pinch is cancelled, not clicked
            self._right_active = False
            self._left_armed = False
            self._right_armed = False
            new_state = FSMState.OUT_OF_BOX

        # 1. Palm clutch has top priority: freeze and release everything.
        elif all(fingers) and pi > pre and pm > pre:
            if self._dragging:
                actions.append(Action(ActionType.MOUSE_UP, *self.cursor))
            self._dragging = False
            self._pinch_active = False
            self._right_active = False
            self._left_armed = False
            new_state = FSMState.CLUTCH

        # 2. Continue an active index-thumb pinch (click / drag).
        elif self._pinch_active:
            if pi > rel:
                if self._dragging:
                    actions.append(Action(ActionType.MOUSE_UP, *self.cursor))
                else:
                    actions.append(Action(ActionType.CLICK, *self.cursor))
                self._pinch_active = False
                self._dragging = False
                self._left_armed = False
                new_state = FSMState.PRE_CLICK
            else:
                held = timestamp - self._pinch_t0
                if not self._dragging and held >= cfg.hold_time:
                    actions.append(Action(ActionType.MOUSE_DOWN, *self.cursor))
                    self._dragging = True
                if self._dragging:
                    # outside the box (within the release window) the drag holds still
                    move = in_box
                    new_state = FSMState.DRAGGING
                else:
                    hold_progress = min(held / cfg.hold_time, 1.0)
                    new_state = FSMState.PINCH

        # 3. Continue an active right-click pinch (wait for release).
        elif self._right_active:
            if pm > rel:
                self._right_active = False
                new_state = FSMState.IDLE
            else:
                new_state = FSMState.RIGHT_CLICK

        # 4. New right click: middle-thumb pinch with the index held up.
        elif self._right_armed and index and pm < thr and pi > pre:
            self._right_active = True
            self._right_armed = False
            if timestamp - self._last_right_click >= cfg.right_click_cooldown:
                x, y = self._position_before(timestamp - cfg.right_click_lookback)
                self.cursor = (x, y)
                actions.append(Action(ActionType.RIGHT_CLICK, x, y))
                self._last_right_click = timestamp
            new_state = FSMState.RIGHT_CLICK

        # 5. New left pinch (from a pointer-like hand, never from a fist).
        elif (
            self._left_armed
            and pi < thr
            and not middle and not ring and not pinky
            and feat.index_reach >= cfg.min_pinch_reach
        ):
            self._pinch_active = True
            self._pinch_t0 = timestamp
            hold_progress = 0.0
            new_state = FSMState.PINCH

        # 6. Peace sign -> continuous scroll (rate control around an anchor).
        elif index and middle and not ring and not pinky:
            resume = (
                self._scroll_anchor is not None
                and timestamp - self._scroll_last <= cfg.scroll_anchor_hold
            )
            if not resume:
                self._scroll_anchor = palm_y
                self._scroll_palm = max(feat.palm_scale, 1e-6)
            # displacement in palm-lengths, scale fixed at the anchor so moving
            # closer to / further from the camera does not scroll by itself
            disp = (self._scroll_anchor - palm_y) / self._scroll_palm   # +ve: hand moved up
            excess = min(max(abs(disp) - cfg.scroll_deadzone, 0.0), 1.0)
            if excess > 0:
                scroll_rate = math.copysign(excess * cfg.scroll_sensitivity * 2.0, disp)
                amount = scroll_rate * dt
                if amount != 0.0:
                    actions.append(Action(ActionType.SCROLL, amount=amount))
            self._scroll_last = timestamp
            self._left_armed = False
            new_state = FSMState.SCROLLING

        # 7. Pointer pose -> tracking, with pre-click stabilisation band.
        elif pointer_pose:
            if pi < pre:
                new_state = FSMState.PRE_CLICK
            else:
                move = True
                new_state = FSMState.TRACKING

        else:
            new_state = FSMState.IDLE

        if move:
            if not self._was_moving:
                # resume from wherever the cursor froze, then glide to the hand
                self._offset = np.array([self.cursor[0] - fx, self.cursor[1] - fy])
            else:
                self._offset *= math.exp(-dt / cfg.catchup_tau)
                if float(np.abs(self._offset).max()) < 0.5:
                    self._offset[:] = 0.0
            nx, ny = self._clamp(fx + self._offset[0], fy + self._offset[1])
            if (nx, ny) != self.cursor:
                self.cursor = (nx, ny)
                actions.append(Action(ActionType.MOVE, nx, ny))
        self._was_moving = move

        self.state = new_state
        self._history.append((timestamp, *self.cursor))

        return GestureOutput(
            state=new_state,
            actions=actions,
            events=events,
            cursor=self.cursor,
            tip_px=(int(round(tip[0])), int(round(tip[1]))),
            in_box=in_box,
            indicator=self._indicator(new_state),
            hold_progress=hold_progress,
            scroll_rate=scroll_rate,
            features=HandFeatures(feat.palm_scale, feat.pinch_index, feat.pinch_middle, feat.index_reach, fingers),
            roi_px=roi,
        )

    # ------------------------------------------------------------ helpers
    def _debounce(self, raw: Tuple[bool, ...], timestamp: float) -> Tuple[bool, bool, bool, bool, bool]:
        """Accept a new finger pose only after it has persisted for `pose_debounce` seconds."""
        if self._stable_fingers is None:
            self._stable_fingers = raw
            self._pose_candidate = raw
            self._pose_since = timestamp
        elif raw == self._stable_fingers:
            self._pose_candidate = raw
        elif raw != self._pose_candidate:
            self._pose_candidate = raw
            self._pose_since = timestamp
        elif timestamp - self._pose_since >= self.config.pose_debounce:
            self._stable_fingers = raw
        return self._stable_fingers  # type: ignore[return-value]

    def _handle_no_hand(self, timestamp: float, roi: Tuple[int, int, int, int]) -> GestureOutput:
        # Short dropouts (motion blur, one bad frame) must not break a drag.
        if self.state != FSMState.NO_HAND and timestamp - self._last_seen < self.config.hand_loss_grace:
            return GestureOutput(
                state=self.state, cursor=self.cursor, in_box=self._in_box,
                indicator=self._indicator(self.state), roi_px=roi,
            )
        actions: List[Action] = []
        events: List[GestureEvent] = []
        if self.state != FSMState.NO_HAND:
            events.append(GestureEvent.HAND_LOST)
        if self._dragging:
            actions.append(Action(ActionType.MOUSE_UP, *self.cursor))
        self._dragging = False
        self._pinch_active = False
        self._right_active = False
        self._left_armed = False
        self._right_armed = False
        self._scroll_anchor = None
        self._was_moving = False
        self._in_box = True            # re-acquiring outside the box will announce LEFT_BOX
        self._stable_fingers = None
        self.detector.reset()
        self.state = FSMState.NO_HAND
        return GestureOutput(state=FSMState.NO_HAND, actions=actions, events=events, cursor=self.cursor, roi_px=roi)

    def _clamp(self, x: float, y: float) -> Tuple[int, int]:
        return (
            int(round(min(max(x, 0.0), self.screen_w - 1))),
            int(round(min(max(y, 0.0), self.screen_h - 1))),
        )

    def _position_before(self, t: float) -> Tuple[int, int]:
        for ts, x, y in reversed(self._history):
            if ts <= t:
                return x, y
        return self._history[0][1:] if self._history else self.cursor  # type: ignore[return-value]

    @staticmethod
    def _indicator(state: FSMState) -> str:
        if state in (FSMState.TRACKING, FSMState.SCROLLING):
            return "tracking"
        if state == FSMState.PRE_CLICK:
            return "pre_click"
        if state in _ACTIVE_STATES:
            return "active"
        if state == FSMState.OUT_OF_BOX:
            return "out"
        return "frozen"
