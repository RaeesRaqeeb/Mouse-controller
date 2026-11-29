from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class HandObservation:
    label: Literal["left", "right"]
    score: float
    landmarks_norm: np.ndarray
    landmarks_px: np.ndarray


@dataclass(frozen=True)
class AssignedHands:
    left: HandObservation | None
    right: HandObservation | None
    rejected: list[HandObservation]


def _centroid(obs: HandObservation) -> np.ndarray:
    return obs.landmarks_px.mean(axis=0)


def _near(a: HandObservation, b: HandObservation, max_px: float) -> bool:
    return float(np.linalg.norm(_centroid(a) - _centroid(b))) <= max_px


def selfie_hand_label(label: str) -> Literal["left", "right"]:
    """Invert MediaPipe handedness for a horizontally mirrored (selfie) frame.

    The model reports camera-native Left/Right. After ``cv2.flip(..., 1)`` a
    physical left hand looks like a right hand in image space, so the raw
    label is wrong for user-facing roles.
    """
    return "right" if label == "left" else "left"


def _relabel(obs: HandObservation, label: Literal["left", "right"]) -> HandObservation:
    return HandObservation(
        label=label,
        score=obs.score,
        landmarks_norm=obs.landmarks_norm,
        landmarks_px=obs.landmarks_px,
    )


class RoleAssigner:
    def __init__(self, min_score: float = 0.5, edge_margin: float = 0.02, handedness_stability_frames: int = 3) -> None:
        self.min_score = min_score
        self.edge_margin = edge_margin
        self.handedness_stability_frames = max(1, int(handedness_stability_frames))
        self._prev_left: HandObservation | None = None
        self._prev_right: HandObservation | None = None
        self._flip_left = 0
        self._flip_right = 0
        self._miss_left = 0
        self._miss_right = 0

    def assign(self, observations: list[HandObservation], frame_size: tuple[int, int]) -> AssignedHands:
        left = None
        right = None
        rejected: list[HandObservation] = []
        width, height = frame_size
        proximity = 0.18 * max(width, height)
        for obs in sorted(observations, key=lambda x: x.score, reverse=True):
            xs = obs.landmarks_px[:, 0]
            ys = obs.landmarks_px[:, 1]
            near_edge = (
                xs.min() < self.edge_margin * width
                or xs.max() > width * (1.0 - self.edge_margin)
                or ys.min() < self.edge_margin * height
                or ys.max() > height * (1.0 - self.edge_margin)
            )
            if obs.score < self.min_score or near_edge:
                rejected.append(obs)
                continue
            if obs.label == "left" and left is None:
                left = obs
            elif obs.label == "right" and right is None:
                right = obs
            else:
                rejected.append(obs)

        left, right = self._hold_through_flicker(left, right, proximity)
        left, right = self._hold_brief_gap(left, right, proximity)
        self._prev_left, self._prev_right = left, right
        return AssignedHands(left=left, right=right, rejected=rejected)

    def _hold_through_flicker(
        self,
        left: HandObservation | None,
        right: HandObservation | None,
        proximity: float,
    ) -> tuple[HandObservation | None, HandObservation | None]:
        if self._prev_left is not None and left is None and right is not None and _near(right, self._prev_left, proximity):
            self._flip_left += 1
            if self._flip_left < self.handedness_stability_frames:
                left = _relabel(right, "left")
                right = None
        elif left is not None:
            self._flip_left = 0

        if self._prev_right is not None and right is None and left is not None and _near(left, self._prev_right, proximity):
            self._flip_right += 1
            if self._flip_right < self.handedness_stability_frames:
                right = _relabel(left, "right")
                left = None
        elif right is not None:
            self._flip_right = 0
        return left, right

    def _hold_brief_gap(
        self,
        left: HandObservation | None,
        right: HandObservation | None,
        proximity: float,
    ) -> tuple[HandObservation | None, HandObservation | None]:
        flipped_left = (
            left is None and right is not None and self._prev_left is not None and _near(right, self._prev_left, proximity)
        )
        flipped_right = (
            right is None and left is not None and self._prev_right is not None and _near(left, self._prev_right, proximity)
        )
        if left is None and self._prev_left is not None and not flipped_left:
            self._miss_left += 1
            if self._miss_left < self.handedness_stability_frames:
                left = self._prev_left
        else:
            self._miss_left = 0
        if right is None and self._prev_right is not None and not flipped_right:
            self._miss_right += 1
            if self._miss_right < self.handedness_stability_frames:
                right = self._prev_right
        else:
            self._miss_right = 0
        return left, right
