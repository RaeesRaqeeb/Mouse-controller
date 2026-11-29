from unittest.mock import patch

from linux_system_router import LinuxSystemRouter
from two_hand_gestures import SystemAction, SystemActionType


@patch("linux_system_router.subprocess.run")
def test_launcher_toggle_uses_super_key(mock_run):
    router = LinuxSystemRouter()
    router.execute([SystemAction(SystemActionType.TOGGLE_LAUNCHER)])
    mock_run.assert_called_once_with(["xdotool", "key", "Super_L"], check=True)


@patch("linux_system_router.subprocess.run")
@patch("linux_system_router.subprocess.check_output")
def test_set_volume_and_rollback(mock_output, mock_run):
    mock_output.return_value = b"35%\n"
    router = LinuxSystemRouter()
    baseline = router.current_volume_percent()
    assert baseline == 35
    router.execute([SystemAction(SystemActionType.SET_VOLUME, 52.0)])
    router.rollback_volume()
    assert mock_run.call_args_list[-1].args[0] == ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "35%"]


@patch("linux_system_router.subprocess.run")
@patch("linux_system_router.subprocess.check_output")
def test_set_volume_captures_current_percent_as_baseline(mock_output, mock_run):
    mock_output.return_value = "Volume: front-left: 22937 / 35% / -13.00 dB"
    router = LinuxSystemRouter()
    router.execute([SystemAction(SystemActionType.SET_VOLUME, 52.0)])
    assert router.volume_baseline == 35
    mock_run.assert_called_with(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "52%"], check=True)


@patch("linux_system_router.subprocess.run")
def test_adopt_gate_baseline_before_set_volume(mock_run):
    router = LinuxSystemRouter()
    router.adopt_volume_baseline(22)
    router.execute([SystemAction(SystemActionType.SET_VOLUME, 80.0)])
    assert router.volume_baseline == 22
    router.rollback_volume()
    assert mock_run.call_args_list[-1].args[0] == ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "22%"]


@patch("linux_system_router.subprocess.run")
@patch("linux_system_router.subprocess.check_output")
def test_current_volume_parses_pactl_percent(mock_output, mock_run):
    mock_output.return_value = "Volume: front-left: 39321 / 60% / -13.00 dB"
    router = LinuxSystemRouter()
    assert router.current_volume_percent() == 60

