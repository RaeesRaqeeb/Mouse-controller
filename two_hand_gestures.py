from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import numpy as np

from filters import OneEuroFilter
from gestures import (
    RING_TIP,
    Action,
    ActionType,
    FingerStateDetector,
    FSMState,
    GestureConfig,
    GestureEngine,
    GestureEvent,
    GestureOutput,
    HandFeatures,
    extract_features,
    normalized_distance,
)
from multi_hand import AssignedHands, HandObservation


class SystemActionType(str, Enum):
    TOGGLE_LAUNCHER = "toggle_launcher"
    TOGGLE_VOLUME_UNLOCK = "toggle_volume_unlock"
    LOCK_ALL_CONTROLS = "lock_all_controls"
    WORKSPACE_SWITCH = "workspace_switch"
    TAB_PREV = "tab_prev"
    GNOME_WORKSPACE_NEXT = "gnome_workspace_next"
    GNOME_WORKSPACE_PREV = "gnome_workspace_prev"
    APP_SWITCH = "app_switch"
    APP_SWITCH_PREV = "app_switch_prev"
    APP_SWITCH_HOLD = "app_switch_hold"
    APP_SWITCH_END = "app_switch_end"
    CLOSE_TAB = "close_tab"
    MINIMIZE_WINDOW = "minimize_window"
    SET_VOLUME = "set_volume"
    ROLLBACK_VOLUME = "rollback_volume"


@dataclass(frozen=True)
class SystemAction:
    type: SystemActionType
    value: float | None = None


@dataclass(frozen=True)
class TwoHandFrameOutput:
    mouse_actions: list[Action] = field(default_factory=list)
    system_actions: list[SystemAction] = field(default_factory=list)
    pointer_owner: Literal["right", "left", "none"] = "none"
    debug_state: dict[str, str] = field(default_factory=dict)
    cursor: tuple[int, int] = (0, 0)
    tip_px: tuple[int, int] | None = None
    in_box: bool = False
    roi_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    left_roi_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    overlay_state: FSMState = FSMState.NO_HAND
    indicator: str = "frozen"
    features: HandFeatures | None = None
    events: list[GestureEvent] = field(default_factory=list)

    def to_overlay(self) -> GestureOutput:
        return GestureOutput(
            state=self.overlay_state,
            actions=list(self.mouse_actions),
            events=list(self.events),
            cursor=self.cursor,
            tip_px=self.tip_px,
            in_box=self.in_box,
            indicator=self.indicator,
            features=self.features,
            roi_px=self.roi_px,
            left_roi_px=self.left_roi_px,
        )


_POSE_FSM = {
    "open": FSMState.TRACKING,
    "fist": FSMState.CLUTCH,
    "pinch": FSMState.PINCH,
    "drag_start": FSMState.DRAGGING,
    "drag_hold": FSMState.DRAGGING,
    "right_click": FSMState.RIGHT_CLICK,
    "middle_click": FSMState.RIGHT_CLICK,
    "scroll": FSMState.SCROLLING,
    "scroll_up": FSMState.SCROLLING,
    "scroll_down": FSMState.SCROLLING,
    "ok": FSMState.IDLE,
    "peace": FSMState.IDLE,
    "shaka": FSMState.CLUTCH,
    "workspace": FSMState.IDLE,
    "close_tab": FSMState.IDLE,
    "volume_set": FSMState.IDLE,
}

_PALM_POINTS = (0, 5, 9, 13, 17)


def indexes_form_x(left_lm: np.ndarray, right_lm: np.ndarray) -> bool:
    """True when both index fingers clearly cross like an X (not just both raised nearby).

    Loose tip-near checks caused accidental Ctrl+W while using two open hands on the
    dual trackpads, which closed the Streamlit browser tab and looked like a crash.
    """
    l_dir = left_lm[8] - left_lm[5]
    r_dir = right_lm[8] - right_lm[5]
    ln = float(np.linalg.norm(l_dir))
    rn = float(np.linalg.norm(r_dir))
    if ln < 40.0 or rn < 40.0:
        return False
    tip_dist = float(np.linalg.norm(left_lm[8] - right_lm[8]))
    if tip_dist > 90.0:
        return False
    mcp_dist = float(np.linalg.norm(left_lm[5] - right_lm[5]))
    # Tips must converge past the MCP spacing (crossing / pinching inward).
    if tip_dist >= mcp_dist * 0.85:
        return False
    cos = float(np.dot(l_dir, r_dir) / (ln * rn))
    # Require roughly opposing directions (~90°+), not merely non-parallel.
    return cos < 0.05


_DISCRETE_COOLDOWN_S = 0.60
_CLOSE_X_HOLD_S = 0.35
_CLOSE_X_COOLDOWN_S = 1.0
_TAB_REBOUND_S = 0.45
_FIST_MINIMIZE_HOLD_S = 1.0
_POINTER_FREEZE_POSES = frozenset(
    {"right_click", "middle_click", "scroll", "scroll_up", "scroll_down"}
)


class TwoHandGestureEngine:
    def __init__(self, screen_size: tuple[int, int], config: GestureConfig | None = None) -> None:
        self.screen_size = screen_size
        self.config = config or GestureConfig()
        self._mapper = GestureEngine(screen_size, self.config)
        self._fx = OneEuroFilter(min_cutoff=self.config.min_cutoff, beta=self.config.beta, d_cutoff=self.config.d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=self.config.min_cutoff, beta=self.config.beta, d_cutoff=self.config.d_cutoff)
        self._fscroll = OneEuroFilter(min_cutoff=1.0, beta=0.01, d_cutoff=1.0)
        self._right_detector = FingerStateDetector()
        self._left_detector = FingerStateDetector()
        self._forced_right_pose: str | None = None
        self._forced_left_pose: str | None = None
        self._dragging: bool = False
        self._cursor: tuple[int, int] = (screen_size[0] // 2, screen_size[1] // 2)
        self._right_pose = "idle"
        self._left_pose = "idle"
        self._last_discrete: dict[str, float] = {}
        self._scroll_anchor: float | None = None
        self._scroll_palm = 1.0
        self._had_pointer = False
        self._pinch_entry = False
        self._pinch_t0 = 0.0
        self._pending_click_t: float | None = None
        self._pending_click_pos: tuple[int, int] | None = None
        self._right_click_held = False
        self._middle_click_held = False
        self._tab_anchor_x: float | None = None
        self._tab_anchor_y: float | None = None
        self._tab_last_dir: tuple[float, float] | None = None
        self._tab_last_t: float = -1e9
        self._app_switch_open = False
        self._fist_t0: float | None = None
        self._fist_fired = False
        self._close_x_t0: float | None = None

    def update_config(self, **changes) -> None:
        self._mapper.update_config(**changes)
        self.config = self._mapper.config
        for f in (self._fx, self._fy):
            f.min_cutoff = self.config.min_cutoff
            f.beta = self.config.beta
            f.d_cutoff = self.config.d_cutoff

    def _debug_force_right_pose(self, pose: str) -> None:
        self._forced_right_pose = pose

    def _debug_force_left_pose(self, pose: str) -> None:
        self._forced_left_pose = pose

    def release(self) -> list[Action]:
        actions: list[Action] = []
        if self._dragging:
            actions.append(Action(ActionType.MOUSE_UP, *self._cursor))
        self._dragging = False
        self._pinch_entry = False
        self._pinch_t0 = 0.0
        self._pending_click_t = None
        self._pending_click_pos = None
        self._right_click_held = False
        self._middle_click_held = False
        self._scroll_anchor = None
        return actions

    def _flush_pending_click(self, timestamp: float, force: bool = False) -> list[Action]:
        """Emit a deferred single click once the double-click gap has passed."""
        if self._pending_click_t is None or self._pending_click_pos is None:
            return []
        gap = self.config.double_click_gap
        if not force and (timestamp - self._pending_click_t) <= gap:
            return []
        x, y = self._pending_click_pos
        self._pending_click_t = None
        self._pending_click_pos = None
        return [Action(ActionType.CLICK, x, y)]

    def _edge_discrete(self, name: str, timestamp: float, cooldown: float = _DISCRETE_COOLDOWN_S) -> bool:
        last = self._last_discrete.get(name, -1e9)
        if timestamp - last < cooldown:
            return False
        self._last_discrete[name] = timestamp
        return True

    def _stop_app_switcher(self) -> list[SystemAction]:
        if not self._app_switch_open:
            return []
        self._app_switch_open = False
        return [SystemAction(SystemActionType.APP_SWITCH_END)]

    def _classify_right(self, feat: HandFeatures, lm: np.ndarray) -> str:
        thumb, index, middle, ring, pinky = feat.fingers
        thr = self.config.pinch_threshold
        rel = thr * self.config.release_factor
        pi, pm = feat.pinch_index, feat.pinch_middle
        pr = normalized_distance(lm, 4, RING_TIP, feat.palm_scale)

        if self._right_pose == "pinch":
            if pi <= rel:
                return "pinch"
        if self._right_pose == "right_click":
            if pm <= rel:
                return "right_click"
        if self._right_pose == "middle_click":
            if pr <= rel:
                return "middle_click"
        if self._right_pose in ("scroll", "scroll_up", "scroll_down"):
            if index and middle and not ring and not pinky:
                return "scroll"

        if not any(feat.fingers):
            return "fist"

        pinches = (("pinch", pi), ("right_click", pm), ("middle_click", pr))
        name, dist = min(pinches, key=lambda item: item[1])
        if dist < thr:
            return name

        # Two-finger "peace" on the right hand: index+middle up, ring+pinky down.
        if index and middle and not ring and not pinky:
            return "scroll"
        if all(feat.fingers) and pi > thr * self.config.pre_click_factor and pm > thr * self.config.pre_click_factor:
            return "open"
        if index and not middle and not ring and not pinky and pi > thr * self.config.pre_click_factor:
            return "open"
        return "idle"

    def _classify_left(self, feat: HandFeatures, lm: np.ndarray) -> str:
        thumb, index, middle, ring, pinky = feat.fingers
        thr = self.config.pinch_threshold
        rel = thr * self.config.release_factor
        pi, pm = feat.pinch_index, feat.pinch_middle

        if self._left_pose == "ok" and pi <= rel and middle and ring and pinky:
            return "ok"
        if self._left_pose == "workspace" and pm <= rel and index:
            return "workspace"
        if self._left_pose == "peace" and index and middle and not ring and not pinky:
            return "peace"
        if self._left_pose == "shaka" and thumb and pinky and not index and not middle and not ring:
            return "shaka"
        if self._left_pose == "volume_set" and all(feat.fingers):
            return "volume_set"
        if self._left_pose == "fist" and not any(feat.fingers):
            return "fist"

        if not any(feat.fingers):
            return "fist"
        if thumb and pinky and not index and not middle and not ring:
            return "shaka"
        if pi < thr and middle and ring and pinky:
            return "ok"
        if pm < thr and index and not ring and not pinky:
            return "workspace"
        if index and middle and not ring and not pinky and pi > thr:
            return "peace"
        if all(feat.fingers) and pi > thr:
            return "volume_set"
        return "idle"

    def _left_system_actions(
        self,
        assigned: AssignedHands,
        timestamp: float,
        volume_unlocked: bool,
        frame_size: tuple[int, int] = (1280, 720),
    ) -> tuple[list[SystemAction], dict[str, str], HandFeatures | None]:
        ended: list[SystemAction] = []
        if assigned.left is None:
            ended = self._stop_app_switcher()
            self._left_pose = "idle"
            self._fist_t0 = None
            self._fist_fired = False
            self._close_x_t0 = None
            return ended, {}, None
        # Dual sticky left pad follows the palm, so presence is enough (no fixed-side gate).
        if assigned.right is not None and self._forced_left_pose is None:
            left_feat = extract_features(assigned.left.landmarks_px, self._left_detector)
            right_feat = extract_features(assigned.right.landmarks_px, self._right_detector)
            if (
                left_feat.fingers[1]
                and right_feat.fingers[1]
                and indexes_form_x(assigned.left.landmarks_px, assigned.right.landmarks_px)
            ):
                ended = self._stop_app_switcher()
                self._left_pose = "close_x"
                debug = {"left_pose": "close_x"}
                if self._close_x_t0 is None:
                    self._close_x_t0 = timestamp
                held = timestamp - self._close_x_t0
                if held >= _CLOSE_X_HOLD_S and self._edge_discrete(
                    "close_x", timestamp, _CLOSE_X_COOLDOWN_S
                ):
                    return ended + [SystemAction(SystemActionType.CLOSE_TAB)], debug, left_feat
                return ended, debug, left_feat
            self._close_x_t0 = None
        else:
            self._close_x_t0 = None
        pose = self._forced_left_pose
        feat = extract_features(assigned.left.landmarks_px, self._left_detector)
        if pose is None:
            pose = self._classify_left(feat, assigned.left.landmarks_px)
        debug = {"left_pose": pose}
        prev = self._left_pose
        self._left_pose = pose
        forced = self._forced_left_pose is not None
        if pose != "volume_set":
            ended = self._stop_app_switcher()
        if pose != "fist":
            self._fist_t0 = None
            self._fist_fired = False
        if pose == "ok":
            palm_x, _ = self._palm_anchor(assigned.left.landmarks_px)
            actions: list[SystemAction] = []
            if forced or (prev != "ok" and self._edge_discrete("ok", timestamp)):
                actions.append(SystemAction(SystemActionType.TOGGLE_LAUNCHER))
                self._tab_anchor_x = palm_x
            elif self._tab_anchor_x is not None:
                dx = palm_x - self._tab_anchor_x
                step = max(40.0, 0.45 * feat.palm_scale)
                if abs(dx) >= step and self._edge_discrete("gnome_ws", timestamp, 0.22):
                    kind = (
                        SystemActionType.GNOME_WORKSPACE_NEXT
                        if dx > 0
                        else SystemActionType.GNOME_WORKSPACE_PREV
                    )
                    actions.append(SystemAction(kind))
                    self._tab_anchor_x = palm_x
            return ended + actions, debug, feat
        if pose == "peace":
            if forced or (prev != "peace" and self._edge_discrete("peace", timestamp)):
                return ended + [SystemAction(SystemActionType.TOGGLE_VOLUME_UNLOCK)], debug, feat
            return ended, debug, feat
        if pose == "shaka":
            if forced or (prev != "shaka" and self._edge_discrete("shaka", timestamp)):
                return ended + [SystemAction(SystemActionType.LOCK_ALL_CONTROLS)], debug, feat
            return ended, debug, feat
        if pose == "fist":
            # Left closed fist was previously idle (right fist still pauses pointer).
            # Hold ~1s continuously, then minimize once; keep holding does not re-fire.
            actions: list[SystemAction] = []
            if prev != "fist" or self._fist_t0 is None:
                self._fist_t0 = timestamp
                self._fist_fired = False
            elif not self._fist_fired and (timestamp - self._fist_t0) >= _FIST_MINIMIZE_HOLD_S:
                actions.append(SystemAction(SystemActionType.MINIMIZE_WINDOW))
                self._fist_fired = True
            return ended + actions, debug, feat
        if pose == "workspace":
            index_x = float(assigned.left.landmarks_px[8, 0])
            index_y = float(assigned.left.landmarks_px[8, 1])
            actions: list[SystemAction] = []
            if prev != "workspace":
                self._tab_anchor_x = index_x
                self._tab_anchor_y = index_y
                self._tab_last_dir = None
            elif self._tab_anchor_x is not None and self._tab_anchor_y is not None:
                dx = index_x - self._tab_anchor_x
                dy = index_y - self._tab_anchor_y
                step = max(28.0, 0.35 * feat.palm_scale)
                if max(abs(dx), abs(dy)) >= step:
                    if abs(dx) >= abs(dy):
                        kind = SystemActionType.TAB_PREV if dx > 0 else SystemActionType.WORKSPACE_SWITCH
                        primary = (1.0 if dx > 0 else -1.0, 0.0)
                    else:
                        kind = SystemActionType.TAB_PREV if dy < 0 else SystemActionType.WORKSPACE_SWITCH
                        primary = (0.0, -1.0 if dy < 0 else 1.0)
                    # Absorb return-to-rest: opposite of the last fire within a short window
                    # must not bounce Ctrl+Tab ↔ Ctrl+Shift+Tab.
                    rebound = False
                    if (
                        self._tab_last_dir is not None
                        and (timestamp - self._tab_last_t) < _TAB_REBOUND_S
                    ):
                        lx, ly = self._tab_last_dir
                        if (lx != 0.0 and primary[0] == -lx) or (ly != 0.0 and primary[1] == -ly):
                            rebound = True
                    if rebound:
                        self._tab_anchor_x = index_x
                        self._tab_anchor_y = index_y
                    elif self._edge_discrete("tab_step", timestamp, 0.18):
                        actions.append(SystemAction(kind))
                        self._tab_anchor_x = index_x
                        self._tab_anchor_y = index_y
                        self._tab_last_dir = primary
                        self._tab_last_t = timestamp
            return ended + actions, debug, feat
        if pose == "volume_set":
            palm_x, _ = self._palm_anchor(assigned.left.landmarks_px)
            actions: list[SystemAction] = []
            if forced:
                return ended + [SystemAction(SystemActionType.SET_VOLUME, value=40.0)], debug, feat
            if prev != "volume_set":
                self._tab_anchor_x = palm_x
            elif self._tab_anchor_x is not None:
                dx = palm_x - self._tab_anchor_x
                step = max(40.0, 0.45 * feat.palm_scale)
                if abs(dx) >= step and self._edge_discrete("app_step", timestamp, 0.22):
                    kind = SystemActionType.APP_SWITCH if dx > 0 else SystemActionType.APP_SWITCH_PREV
                    actions.append(SystemAction(kind))
                    self._app_switch_open = True
                    self._tab_anchor_x = palm_x
                    return ended + actions, debug, feat
            if volume_unlocked:
                span = max(1.20, 1e-6)
                value = float(min(100.0, max(0.0, (feat.pinch_index - 0.20) / span * 100.0)))
                actions.append(SystemAction(SystemActionType.SET_VOLUME, value=value))
            return ended + actions, debug, feat
        self._tab_anchor_x = None
        self._tab_anchor_y = None
        return ended, debug, feat

    def _palm_anchor(self, lm: np.ndarray) -> tuple[float, float]:
        pts = lm[list(_PALM_POINTS)]
        return float(pts[:, 0].mean()), float(pts[:, 1].mean())

    def _map_pointer(
        self,
        hand: HandObservation,
        timestamp: float,
        frame_w: int,
        frame_h: int,
        freeze: bool = False,
    ) -> tuple[int, int, tuple[int, int], bool]:
        lm = hand.landmarks_px
        palm = self._palm_anchor(lm)
        cut_off = self._mapper.hand_cut_off(lm, frame_w, frame_h)
        # Hand / dual sticky pads follow the palm — stay "in box" unless cut off the frame.
        if self.config.roi_placement in ("hand", "dual"):
            in_box = not cut_off
        else:
            in_box = self._mapper.tip_in_box(palm[0], palm[1], frame_w, frame_h) and not cut_off
        # Only advance the absolute cursor while tracked inside the mouse pad.
        if not freeze and in_box:
            mx, my = self._mapper.map_to_screen(palm[0], palm[1], frame_w, frame_h)
            fx = self._fx(mx, timestamp)
            fy = self._fy(my, timestamp)
            self._cursor = self._mapper._clamp(fx, fy)
        return self._cursor, (int(round(palm[0])), int(round(palm[1]))), in_box

    def _scroll_amount(self, lm: np.ndarray, feat: HandFeatures, timestamp: float) -> float:
        palm_y = float(lm[list(_PALM_POINTS), 1].mean())
        if self._scroll_anchor is None:
            self._scroll_anchor = palm_y
            self._scroll_palm = max(feat.palm_scale, 1e-6)
            return 0.0
        # Camera Y grows downward: raise the hand (smaller y) => scroll up (positive).
        disp = (self._scroll_anchor - palm_y) / self._scroll_palm
        dead = max(0.06, self.config.scroll_deadzone * 0.5)
        excess = abs(disp) - dead
        if excess <= 0:
            return 0.0
        ticks = 1.0 if excess < 0.35 else 2.0
        return float(np.copysign(ticks, disp))

    def _pointer_mouse(
        self,
        hand: HandObservation,
        timestamp: float,
        owner: Literal["right", "left"],
        left_actions: list[SystemAction],
        left_debug: dict[str, str],
        frame_size: tuple[int, int],
        left_feat: HandFeatures | None,
    ) -> TwoHandFrameOutput:
        frame_w, frame_h = frame_size
        feat = extract_features(hand.landmarks_px, self._right_detector if owner == "right" else self._left_detector)
        use_right_poses = owner == "right"
        pose = self._forced_right_pose if use_right_poses else "open"
        if use_right_poses and self._forced_right_pose is None:
            pose = self._classify_right(feat, hand.landmarks_px)
        self._right_pose = pose if use_right_poses else self._right_pose
        freeze = use_right_poses and (
            pose in _POINTER_FREEZE_POSES or (pose == "pinch" and not self._dragging)
        )
        cursor, tip_px, in_box = self._map_pointer(hand, timestamp, frame_w, frame_h, freeze=freeze)
        roi = self._mapper.roi(frame_w, frame_h, origin=tip_px)
        left_roi = (0, 0, 0, 0)  # filled by process() when a left hand is present

        mouse: list[Action] = []
        if not in_box:
            # Leaving the right trackpad freezes the cursor; cancel an open drag.
            mouse.extend(self.release())
            self._pinch_entry = False
            self._pinch_t0 = 0.0
            self._right_click_held = False
            self._middle_click_held = False
            self._scroll_anchor = None
            overlay = FSMState.OUT_OF_BOX
            indicator = GestureEngine._indicator(overlay)
            pose_debug = {"right_pose": pose} if use_right_poses else {"left_pointer": pose}
            return TwoHandFrameOutput(
                mouse_actions=mouse,
                system_actions=left_actions,
                pointer_owner=owner,
                debug_state={**pose_debug, **left_debug},
                cursor=cursor,
                tip_px=tip_px,
                in_box=False,
                roi_px=roi,
                left_roi_px=left_roi,
                overlay_state=overlay,
                indicator=indicator,
                features=feat if use_right_poses else left_feat or feat,
            )

        if use_right_poses and pose == "fist":
            mouse.extend(self._flush_pending_click(timestamp, force=True))
            mouse.extend(self.release())
        elif use_right_poses and pose in ("drag_start",):
            mouse.extend(self._flush_pending_click(timestamp, force=True))
            self._dragging = True
            self._pinch_entry = True
            mouse.append(Action(ActionType.MOUSE_DOWN, *cursor))
            mouse.append(Action(ActionType.MOVE, *cursor))
        elif use_right_poses and pose in ("drag_hold",):
            if not self._dragging:
                mouse.extend(self._flush_pending_click(timestamp, force=True))
                self._dragging = True
                mouse.append(Action(ActionType.MOUSE_DOWN, *cursor))
            mouse.append(Action(ActionType.MOVE, *cursor))
        elif use_right_poses and pose == "pinch":
            if not self._pinch_entry:
                self._pinch_entry = True
                self._pinch_t0 = timestamp
            held = timestamp - self._pinch_t0
            if held >= self.config.hold_time:
                # Long hold becomes drag; any deferred single click fires first.
                mouse.extend(self._flush_pending_click(timestamp, force=True))
                if not self._dragging:
                    self._dragging = True
                    mouse.append(Action(ActionType.MOUSE_DOWN, *cursor))
                mouse.append(Action(ActionType.MOVE, *cursor))
        elif use_right_poses and pose == "right_click":
            mouse.extend(self._flush_pending_click(timestamp, force=True))
            if self._forced_right_pose == "right_click":
                mouse.append(Action(ActionType.RIGHT_CLICK, *cursor))
            elif not self._right_click_held and self._edge_discrete("right_click", timestamp):
                mouse.append(Action(ActionType.RIGHT_CLICK, *cursor))
            self._right_click_held = True
        elif use_right_poses and pose == "middle_click":
            mouse.extend(self._flush_pending_click(timestamp, force=True))
            if self._forced_right_pose == "middle_click":
                mouse.append(Action(ActionType.MIDDLE_CLICK, *cursor))
            elif not self._middle_click_held and self._edge_discrete("middle_click", timestamp):
                mouse.append(Action(ActionType.MIDDLE_CLICK, *cursor))
            self._middle_click_held = True
        elif use_right_poses and pose in ("scroll_up", "scroll_down", "scroll"):
            mouse.extend(self._flush_pending_click(timestamp, force=True))
            if pose == "scroll_up":
                amount = 1.0
            elif pose == "scroll_down":
                amount = -1.0
            else:
                amount = self._scroll_amount(hand.landmarks_px, feat, timestamp)
            if amount > 0:
                self._right_pose = "scroll_up"
                pose = "scroll_up"
                mouse.append(Action(ActionType.SCROLL, amount=amount))
            elif amount < 0:
                self._right_pose = "scroll_down"
                pose = "scroll_down"
                mouse.append(Action(ActionType.SCROLL, amount=amount))
        else:
            if use_right_poses and self._pinch_entry and not self._dragging:
                gap = self.config.double_click_gap
                if (
                    self._pending_click_t is not None
                    and self._pending_click_pos is not None
                    and (timestamp - self._pending_click_t) <= gap
                ):
                    # Second quick pinch release within the gap → double-click.
                    x, y = self._pending_click_pos
                    mouse.append(Action(ActionType.DOUBLE_CLICK, x, y))
                    self._pending_click_t = None
                    self._pending_click_pos = None
                else:
                    # Defer the first release so a second pinch can upgrade it.
                    self._pending_click_t = timestamp
                    self._pending_click_pos = cursor
            elif self._dragging and use_right_poses:
                mouse.append(Action(ActionType.MOUSE_UP, *cursor))
            self._dragging = False
            self._pinch_entry = False
            self._pinch_t0 = 0.0
            if pose != "fist":
                mouse.append(Action(ActionType.MOVE, *cursor))
            self._scroll_anchor = None
            mouse.extend(self._flush_pending_click(timestamp))

        if pose not in ("right_click",):
            self._right_click_held = False
        if pose not in ("middle_click",):
            self._middle_click_held = False
        if pose not in ("scroll", "scroll_up", "scroll_down"):
            self._scroll_anchor = None

        overlay = _POSE_FSM.get(pose, FSMState.TRACKING)
        indicator = GestureEngine._indicator(overlay)
        pose_debug = {"right_pose": pose} if use_right_poses else {"left_pointer": pose}
        return TwoHandFrameOutput(
            mouse_actions=mouse,
            system_actions=left_actions,
            pointer_owner=owner,
            debug_state={**pose_debug, **left_debug},
            cursor=cursor,
            tip_px=tip_px,
            in_box=in_box,
            roi_px=roi,
            left_roi_px=left_roi,
            overlay_state=overlay,
            indicator=indicator,
            features=feat if use_right_poses else left_feat or feat,
        )

    def process(
        self,
        assigned: AssignedHands,
        timestamp: float,
        pointer_owner: Literal["right", "left", "none"] | None = None,
        frame_size: tuple[int, int] = (1280, 720),
        volume_unlocked: bool = False,
    ) -> TwoHandFrameOutput:
        left_actions, left_debug, left_feat = self._left_system_actions(
            assigned, timestamp, volume_unlocked, frame_size=frame_size
        )
        frame_w, frame_h = int(frame_size[0]), int(frame_size[1])
        left_origin = (
            self._palm_anchor(assigned.left.landmarks_px) if assigned.left is not None else None
        )
        right_origin = (
            self._palm_anchor(assigned.right.landmarks_px) if assigned.right is not None else None
        )
        if self.config.roi_placement == "dual":
            left_roi = self._mapper.left_roi(frame_w, frame_h, origin=left_origin)
            roi = self._mapper.right_roi(frame_w, frame_h, origin=right_origin)
        else:
            left_roi = (0, 0, 0, 0)
            roi = self._mapper.roi(frame_w, frame_h, origin=right_origin)
        events: list[GestureEvent] = []
        has_pointer = False

        # The left hand never drives the pointer — only system poses (OK / peace / shaka).
        if assigned.right is None:
            lost_clicks = self._flush_pending_click(timestamp, force=True)
            lost_clicks.extend(self.release())
            if self._had_pointer:
                events.append(GestureEvent.HAND_LOST)
            self._had_pointer = False
            overlay = FSMState.NO_HAND
            if assigned.left is not None:
                overlay = _POSE_FSM.get(self._left_pose, FSMState.IDLE)
            return TwoHandFrameOutput(
                mouse_actions=lost_clicks,
                system_actions=left_actions,
                pointer_owner="none",
                debug_state=left_debug,
                cursor=self._cursor,
                roi_px=roi,
                left_roi_px=left_roi,
                overlay_state=overlay,
                events=events,
                features=left_feat,
            )
        has_pointer = True
        out = self._pointer_mouse(assigned.right, timestamp, "right", left_actions, left_debug, frame_size, left_feat)

        if has_pointer and not self._had_pointer:
            events.append(GestureEvent.HAND_FOUND)
        self._had_pointer = has_pointer
        # Sticky dual overlays use the palm origins computed above (not fixed side boxes).
        merged_left = left_roi if self.config.roi_placement == "dual" else out.left_roi_px
        merged_roi = roi if self.config.roi_placement == "dual" else out.roi_px
        if events:
            return TwoHandFrameOutput(
                mouse_actions=out.mouse_actions,
                system_actions=out.system_actions,
                pointer_owner=out.pointer_owner,
                debug_state=out.debug_state,
                cursor=out.cursor,
                tip_px=out.tip_px,
                in_box=out.in_box,
                roi_px=merged_roi,
                left_roi_px=merged_left,
                overlay_state=out.overlay_state,
                indicator=out.indicator,
                features=out.features,
                events=events,
            )
        if self.config.roi_placement == "dual":
            return TwoHandFrameOutput(
                mouse_actions=out.mouse_actions,
                system_actions=out.system_actions,
                pointer_owner=out.pointer_owner,
                debug_state=out.debug_state,
                cursor=out.cursor,
                tip_px=out.tip_px,
                in_box=out.in_box,
                roi_px=merged_roi,
                left_roi_px=merged_left,
                overlay_state=out.overlay_state,
                indicator=out.indicator,
                features=out.features,
                events=out.events,
            )
        return out
