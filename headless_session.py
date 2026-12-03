"""Headless Air Mouse session.

Started by ``voice_daemon.py`` on wake. Keeps Streamlit ``app.py`` for UI tests.
"""

from __future__ import annotations

import signal
import sys
import time

import cv2

from app import HandTracker, OSController, open_camera_checked
from control_gate import ControlGate, VoiceCommand
from linux_system_router import LinuxSystemRouter
from multi_hand import RoleAssigner
from two_hand_gestures import TwoHandGestureEngine


def main() -> int:
    os_ctl = OSController()
    os_ctl.enabled = True
    tracker = HandTracker()
    role_assigner = RoleAssigner()
    gesture_engine = TwoHandGestureEngine(os_ctl.screen_size)
    gesture_engine.update_config(roi_margin=0.32, roi_placement="hand", hold_time=2.5)
    gate = ControlGate()
    gate.handle_voice(VoiceCommand.VOICE_ACTIVATE)
    system_router = LinuxSystemRouter()
    cap, err = open_camera_checked(0)
    if cap is None:
        print(f"headless camera failed: {err}", file=sys.stderr)
        return 1

    stop = False

    def _stop(_signum=None, _frame=None) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print("headless session armed", flush=True)
    try:
        while not stop:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.03)
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            now = time.perf_counter()
            observations = tracker.process(rgb, (w, h))
            assigned = role_assigner.assign(observations, (w, h))
            frame_out = gesture_engine.process(
                assigned,
                now,
                pointer_owner=gate.state.pointer_owner,
                frame_size=(w, h),
                volume_unlocked=gate.state.volume_unlocked,
            )
            mouse_actions, system_actions, gate_state = gate.route(frame_out)
            os_ctl.execute(mouse_actions)
            try:
                system_router.adopt_volume_baseline(gate_state.volume_baseline)
                system_router.execute(system_actions)
            except Exception as exc:
                os_ctl._record(exc)
            if system_router.volume_baseline is not None:
                gate.state.volume_baseline = system_router.volume_baseline
    finally:
        os_ctl.execute(gesture_engine.release())
        os_ctl.release_all()
        system_router.release_held()
        cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
