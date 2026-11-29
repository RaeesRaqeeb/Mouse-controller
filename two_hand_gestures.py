from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from filters import OneEuroFilter
from gestures import Action, ActionType
from multi_hand import AssignedHands


class SystemActionType(str, Enum):
    TOGGLE_LAUNCHER = "toggle_launcher"
    TOGGLE_VOLUME_UNLOCK = "toggle_volume_unlock"
    LOCK_ALL_CONTROLS = "lock_all_controls"
    WORKSPACE_SWITCH = "workspace_switch"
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


class TwoHandGestureEngine:
    def __init__(self, screen_size: tuple[int, int]) -> None:
        self.screen_size = screen_size
        self._fx = OneEuroFilter(min_cutoff=0.8, beta=0.020, d_cutoff=1.0)
        self._fy = OneEuroFilter(min_cutoff=0.8, beta=0.020, d_cutoff=1.0)
        self._forced_right_pose: str | None = None
        self._forced_left_pose: str | None = None
        self._dragging: bool = False

    def _debug_force_right_pose(self, pose: str) -> None:
        self._forced_right_pose = pose

    def _debug_force_left_pose(self, pose: str) -> None:
        self._forced_left_pose = pose

    def _left_system_actions(self) -> list[SystemAction]:
        pose = self._forced_left_pose
        if pose == "ok":
            return [SystemAction(SystemActionType.TOGGLE_LAUNCHER)]
        if pose == "peace":
            return [SystemAction(SystemActionType.TOGGLE_VOLUME_UNLOCK)]
        if pose == "shaka":
            return [SystemAction(SystemActionType.LOCK_ALL_CONTROLS)]
        if pose == "workspace":
            return [SystemAction(SystemActionType.WORKSPACE_SWITCH)]
        if pose == "volume_set":
            return [SystemAction(SystemActionType.SET_VOLUME, value=40.0)]
        return []

    def process(self, assigned: AssignedHands, timestamp: float) -> TwoHandFrameOutput:
        left_actions = self._left_system_actions() if assigned.left is not None else []
        left_debug = {"left_pose": self._forced_left_pose} if assigned.left is not None and self._forced_left_pose else {}
        if assigned.right is None:
            owner: Literal["right", "left", "none"] = "left" if assigned.left is not None else "none"
            return TwoHandFrameOutput(
                system_actions=left_actions,
                pointer_owner=owner,
                debug_state=left_debug,
            )
        if self._forced_right_pose == "fist":
            return TwoHandFrameOutput(
                system_actions=left_actions,
                pointer_owner="right",
                debug_state={"right_pose": "fist", **left_debug},
            )
        x = self._fx(assigned.right.landmarks_px[0, 0], timestamp)
        y = self._fy(assigned.right.landmarks_px[0, 1], timestamp)
        if self._forced_right_pose == "drag_start":
            self._dragging = True
            return TwoHandFrameOutput(
                mouse_actions=[Action(ActionType.MOUSE_DOWN, int(x), int(y))],
                system_actions=left_actions,
                pointer_owner="right",
                debug_state={"right_pose": "drag_start", **left_debug},
            )
        if self._forced_right_pose in ("drag_hold", "pinch"):
            return TwoHandFrameOutput(
                mouse_actions=[],
                system_actions=left_actions,
                pointer_owner="right",
                debug_state={"right_pose": self._forced_right_pose, **left_debug},
            )
        if self._forced_right_pose == "right_click":
            return TwoHandFrameOutput(
                mouse_actions=[Action(ActionType.RIGHT_CLICK, int(x), int(y))],
                system_actions=left_actions,
                pointer_owner="right",
                debug_state={"right_pose": "right_click", **left_debug},
            )
        if self._forced_right_pose == "middle_click":
            return TwoHandFrameOutput(
                mouse_actions=[Action(ActionType.MIDDLE_CLICK, int(x), int(y))],
                system_actions=left_actions,
                pointer_owner="right",
                debug_state={"right_pose": "middle_click", **left_debug},
            )
        if self._forced_right_pose == "scroll_up":
            return TwoHandFrameOutput(
                mouse_actions=[Action(ActionType.SCROLL, amount=1.0)],
                system_actions=left_actions,
                pointer_owner="right",
                debug_state={"right_pose": "scroll_up", **left_debug},
            )
        if self._forced_right_pose == "scroll_down":
            return TwoHandFrameOutput(
                mouse_actions=[Action(ActionType.SCROLL, amount=-1.0)],
                system_actions=left_actions,
                pointer_owner="right",
                debug_state={"right_pose": "scroll_down", **left_debug},
            )
        move = Action(ActionType.MOVE, int(x), int(y))
        return TwoHandFrameOutput(
            mouse_actions=[move],
            system_actions=left_actions,
            pointer_owner="right",
            debug_state={"right_pose": "open", **left_debug},
        )
