# tests/test_multi_hand.py
import numpy as np

from multi_hand import HandObservation, RoleAssigner, selfie_hand_label


def test_selfie_hand_label_swaps_mediapipe_left_and_right():
    assert selfie_hand_label("left") == "right"
    assert selfie_hand_label("right") == "left"


def _hand(label: str, score: float, center_x: float, center_y: float) -> HandObservation:
    norm = np.zeros((21, 3), dtype=float)
    norm[:, 0] = center_x
    norm[:, 1] = center_y
    px = np.zeros((21, 2), dtype=float)
    px[:, 0] = center_x * 1280
    px[:, 1] = center_y * 720
    return HandObservation(label=label, score=score, landmarks_norm=norm, landmarks_px=px)


def test_assign_keeps_best_left_and_right_hand():
    assigner = RoleAssigner(min_score=0.5, edge_margin=0.02, handedness_stability_frames=1)
    assigned = assigner.assign(
        [
            _hand("left", 0.97, 0.25, 0.45),
            _hand("right", 0.96, 0.75, 0.45),
        ],
        frame_size=(1280, 720),
    )
    assert assigned.left is not None
    assert assigned.right is not None
    assert assigned.left.label == "left"
    assert assigned.right.label == "right"


def test_assign_holds_previous_role_across_handedness_flicker():
    assigner = RoleAssigner(min_score=0.5, edge_margin=0.02, handedness_stability_frames=3)
    first = assigner.assign([_hand("left", 0.97, 0.25, 0.45)], frame_size=(1280, 720))
    assert first.left is not None and first.right is None
    flicker = _hand("right", 0.97, 0.25, 0.45)
    held = assigner.assign([flicker], frame_size=(1280, 720))
    assert held.left is not None and held.right is None
    still = assigner.assign([flicker], frame_size=(1280, 720))
    assert still.left is not None and still.right is None
    accepted = assigner.assign([flicker], frame_size=(1280, 720))
    assert accepted.left is None and accepted.right is not None
    assert accepted.right.label == "right"


def test_assign_rejects_low_score_background_hand():
    assigner = RoleAssigner(min_score=0.8, edge_margin=0.02, handedness_stability_frames=1)
    assigned = assigner.assign(
        [
            _hand("left", 0.97, 0.25, 0.45),
            _hand("right", 0.31, 0.95, 0.05),
        ],
        frame_size=(1280, 720),
    )
    assert assigned.left is not None
    assert assigned.right is None
    assert len(assigned.rejected) == 1
