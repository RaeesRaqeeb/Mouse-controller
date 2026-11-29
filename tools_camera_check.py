"""Trigger and wait for the macOS Camera permission from the main thread.

Exit code 0 once a frame is read, 1 if no frame arrives within 45 s.
Used by run_air_mouse.command before Streamlit starts.
"""

import sys
import time

import cv2


def main(timeout: float = 45.0) -> int:
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    deadline = time.time() + timeout
    while time.time() < deadline:
        cap = cv2.VideoCapture(0, backend)
        ok = False
        for _ in range(10):
            ok, _frame = cap.read()
            if ok:
                break
            time.sleep(0.2)
        cap.release()
        if ok:
            print("camera frame OK")
            return 0
        print("  waiting for camera permission...", flush=True)
        time.sleep(2)
    return 1


if __name__ == "__main__":
    sys.exit(main())
