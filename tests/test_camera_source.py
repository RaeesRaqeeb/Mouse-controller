import pytest

from camera_source import (
    camera_source_from_env,
    format_camera_source,
    is_network_source,
    parse_camera_source,
)


def test_parse_default_and_index():
    assert parse_camera_source(None) == 0
    assert parse_camera_source("") == 0
    assert parse_camera_source("  ") == 0
    assert parse_camera_source(0) == 0
    assert parse_camera_source("2") == 2


def test_parse_dev_video_normalises_to_index():
    assert parse_camera_source("/dev/video0") == 0
    assert parse_camera_source("/dev/video2") == 2


def test_parse_network_urls():
    url = "http://192.168.1.20:8080/video"
    assert parse_camera_source(url) == url
    assert is_network_source(url) is True
    assert is_network_source(0) is False
    https = "https://cam.local/mjpeg"
    assert parse_camera_source(https) == https
    rtsp = "rtsp://192.168.1.5:554/stream"
    assert parse_camera_source(rtsp) == rtsp


def test_parse_rejects_junk():
    with pytest.raises(ValueError):
        parse_camera_source("not-a-camera")
    with pytest.raises(ValueError):
        parse_camera_source(-1)


def test_env_override(monkeypatch):
    monkeypatch.delenv("AIR_MOUSE_CAMERA", raising=False)
    assert camera_source_from_env() == 0
    monkeypatch.setenv("AIR_MOUSE_CAMERA", "http://10.0.0.8:8080/video")
    assert camera_source_from_env() == "http://10.0.0.8:8080/video"
    monkeypatch.setenv("AIR_MOUSE_CAMERA", "/dev/video3")
    assert camera_source_from_env() == 3


def test_format_camera_source():
    assert format_camera_source(0) == "#0"
    assert format_camera_source("http://x/video") == "http://x/video"
