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
        self._dragging: bool = False

    def _debug_force_right_pose(self, pose: str) -> None:
        self._forced_right_pose = pose

    def process(self, assigned: AssignedHands, timestamp: float) -> TwoHandFrameOutput:
        if assigned.right is None:
            return TwoHandFrameOutput(pointer_owner="none")
        if self._forced_right_pose == "fist":
            return TwoHandFrameOutput(pointer_owner="right", debug_state={"right_pose": "fist"})
        x = self._fx(assigned.right.landmarks_px[0, 0], timestamp)
        y = self._fy(assigned.right.landmarks_px[0, 1], timestamp)
        if self._forced_right_pose == "drag_start":
            self._dragging = True
            return TwoHandFrameOutput(
                mouse_actions=[Action(ActionType.MOUSE_DOWN, int(x), int(y))],
                pointer_owner="right",
                debug_state={"right_pose": "drag_start"},
            )
        if self._forced_right_pose in ("drag_hold", "pinch"):
            return TwoHandFrameOutput(
                mouse_actions=[],
                pointer_owner="right",
                debug_state={"right_pose": self._forced_right_pose},
            )
        if self._forced_right_pose == "right_click":
            return TwoHandFrameOutput(
                mouse_actions=[Action(ActionType.RIGHT_CLICK, int(x), int(y))],
                pointer_owner="right",
                debug_state={"right_pose": "right_click"},
            )
        if self._forced_right_pose == "middle_click":
            return TwoHandFrameOutput(
                mouse_actions=[Action(ActionType.MIDDLE_CLICK, int(x), int(y))],
                pointer_owner="right",
                debug_state={"right_pose": "middle_click"},
            )
        if self._forced_right_pose == "scroll_up":
            return TwoHandFrameOutput(
                mouse_actions=[Action(ActionType.SCROLL, amount=1.0)],
                pointer_owner="right",
                debug_state={"right_pose": "scroll_up"},
            )
        if self._forced_right_pose == "scroll_down":
            return TwoHandFrameOutput(
                mouse_actions=[Action(ActionType.SCROLL, amount=-1.0)],
                pointer_owner="right",
                debug_state={"right_pose": "scroll_down"},
            )
        move = Action(ActionType.MOVE, int(x), int(y))
        return TwoHandFrameOutput(mouse_actions=[move], pointer_owner="right", debug_state={"right_pose": "open"})
