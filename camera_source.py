"""Camera source parsing for laptop webcam index, phone MJPEG URL, or /dev/videoN."""

from __future__ import annotations

import os
import re
from typing import Union

CameraSource = Union[int, str]

_ENV_VAR = "AIR_MOUSE_CAMERA"
_DEV_VIDEO_RE = re.compile(r"^/dev/video(\d+)$")
_URL_PREFIXES = ("http://", "https://", "rtsp://", "rtsps://")


def is_network_source(source: CameraSource) -> bool:
    return isinstance(source, str) and source.lower().startswith(_URL_PREFIXES)


def format_camera_source(source: CameraSource) -> str:
    if isinstance(source, int):
        return f"#{source}"
    return source


def parse_camera_source(value: str | int | None, default: int = 0) -> CameraSource:
    """Parse a CLI/env/UI value into an OpenCV camera source.

    Accepts:
    - int index (0 = default laptop webcam)
    - digit string ("0", "2")
    - device path ("/dev/video2")
    - network URL ("http://192.168.1.20:8080/video")
    """
    if value is None:
        return default
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"camera index must be >= 0, got {value}")
        return value

    text = str(value).strip()
    if not text:
        return default

    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        index = int(text)
        if index < 0:
            raise ValueError(f"camera index must be >= 0, got {index}")
        return index

    match = _DEV_VIDEO_RE.match(text)
    if match:
        return int(match.group(1))

    lower = text.lower()
    if lower.startswith(_URL_PREFIXES):
        return text

    if text.startswith("/dev/"):
        return text

    raise ValueError(
        "camera source must be an index, /dev/videoN path, or http(s)/rtsp URL; "
        f"got {value!r}"
    )


def camera_source_from_env(
    env_var: str = _ENV_VAR,
    default: int = 0,
    environ: dict[str, str] | None = None,
) -> CameraSource:
    env = os.environ if environ is None else environ
    raw = env.get(env_var)
    if raw is None or not str(raw).strip():
        return default
    return parse_camera_source(raw, default=default)
