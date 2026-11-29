"""
Floating, always-on-top Air Mouse mini preview.

Started by app.py as its own process (OpenCV windows need a main thread, and
Streamlit runs scripts on worker threads). Frames arrive on stdin as
<4-byte big-endian length><JPEG bytes>. The window closes when stdin closes,
when you press Esc / q in it, or when you click its close button.

Usage (normally automatic):  python hud_window.py <right_edge_x> <top_y>
"""

from __future__ import annotations

import struct
import sys
import threading
import time

import cv2
import numpy as np

WINDOW = "Air Mouse HUD"
STALE_AFTER_S = 2.5


def _reader(state: dict) -> None:
    stream = sys.stdin.buffer
    while True:
        header = stream.read(4)
        if len(header) < 4:
            break
        (size,) = struct.unpack(">I", header)
        data = stream.read(size)
        if len(data) < size:
            break
        state["frame"] = data
        state["t"] = time.monotonic()
    state["eof"] = True


def _stale_overlay(img: np.ndarray) -> np.ndarray:
    dim = (img * 0.35).astype(np.uint8)
    cv2.putText(dim, "PAUSED", (20, img.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(dim, "open the Air Mouse tab", (20, img.shape[0] // 2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    return dim


def main() -> int:
    right = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 48
    state = {"frame": None, "t": 0.0, "eof": False}
    threading.Thread(target=_reader, args=(state,), daemon=True).start()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    topmost = getattr(cv2, "WND_PROP_TOPMOST", None)
    shown = None
    last_img = None
    placed = False
    stale_drawn = False

    while not state["eof"]:
        data = state["frame"]
        if data is not None and data is not shown:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            shown = data
            if img is not None:
                last_img = img
                stale_drawn = False
                cv2.imshow(WINDOW, img)
                if not placed:
                    cv2.moveWindow(WINDOW, max(0, right - img.shape[1]), top)
                    if topmost is not None:
                        try:
                            cv2.setWindowProperty(WINDOW, topmost, 1)
                        except cv2.error:
                            pass
                    placed = True
        elif last_img is not None and not stale_drawn and time.monotonic() - state["t"] > STALE_AFTER_S:
            cv2.imshow(WINDOW, _stale_overlay(last_img))
            stale_drawn = True

        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q")):
            break
        if placed:
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
