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


class RoleAssigner:
    def __init__(self, min_score: float = 0.5, edge_margin: float = 0.02, handedness_stability_frames: int = 3) -> None:
        self.min_score = min_score
        self.edge_margin = edge_margin
        self.handedness_stability_frames = handedness_stability_frames

    def assign(self, observations: list[HandObservation], frame_size: tuple[int, int]) -> AssignedHands:
        left = None
        right = None
        rejected: list[HandObservation] = []
        width, height = frame_size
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
        return AssignedHands(left=left, right=right, rejected=rejected)
