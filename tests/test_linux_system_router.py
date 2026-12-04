from unittest.mock import patch

from linux_system_router import LinuxSystemRouter
from two_hand_gestures import SystemAction, SystemActionType


def _which_pactl(cmd: str):
    return "/usr/bin/pactl" if cmd == "pactl" else None


def _which_wpctl(cmd: str):
    return "/usr/bin/wpctl" if cmd == "wpctl" else None


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
def test_app_switch_holds_super_and_taps_tab(mock_run, _which):
    router = LinuxSystemRouter()
    router._key_ui = None
    router.execute([SystemAction(SystemActionType.APP_SWITCH_HOLD)])
    assert mock_run.call_args_list[0].args[0] == ["xdotool", "keydown", "Super_L"]
    router.execute([SystemAction(SystemActionType.APP_SWITCH)])
    assert mock_run.call_args_list[-1].args[0] == ["xdotool", "key", "Tab"]
    router.execute([SystemAction(SystemActionType.APP_SWITCH)])
    assert mock_run.call_args_list[-1].args[0] == ["xdotool", "key", "Tab"]
    router.execute([SystemAction(SystemActionType.APP_SWITCH_END)])
    assert mock_run.call_args_list[-1].args[0] == ["xdotool", "keyup", "Super_L"]


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
def test_workspace_switch_uses_ctrl_page_down(mock_run, _which):
    router = LinuxSystemRouter()
    router._key_ui = None
    router.execute([SystemAction(SystemActionType.WORKSPACE_SWITCH)])
    mock_run.assert_called_once_with(["xdotool", "key", "ctrl+Tab"], check=True)


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
def test_tab_prev_uses_ctrl_page_up(mock_run, _which):
    router = LinuxSystemRouter()
    router._key_ui = None
    router.execute([SystemAction(SystemActionType.TAB_PREV)])
    mock_run.assert_called_once_with(["xdotool", "key", "ctrl+shift+Tab"], check=True)


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
def test_gnome_workspace_uses_super_page(mock_run, _which):
    router = LinuxSystemRouter()
    router._key_ui = None
    router.execute([SystemAction(SystemActionType.GNOME_WORKSPACE_NEXT)])
    mock_run.assert_called_once_with(["xdotool", "key", "Super_L+Next"], check=True)


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
def test_close_tab_uses_ctrl_w(mock_run, _which):
    router = LinuxSystemRouter()
    router._key_ui = None
    router.execute([SystemAction(SystemActionType.CLOSE_TAB)])
    mock_run.assert_called_once_with(["xdotool", "key", "ctrl+w"], check=True)


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
def test_minimize_window_uses_super_h(mock_run, _which):
    router = LinuxSystemRouter()
    router._key_ui = None
    router.execute([SystemAction(SystemActionType.MINIMIZE_WINDOW)])
    mock_run.assert_called_once_with(["xdotool", "key", "Super_L+h"], check=True)


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
def test_launcher_toggle_uses_super_key(mock_run, _which):
    router = LinuxSystemRouter()
    router._key_ui = None
    router.execute([SystemAction(SystemActionType.TOGGLE_LAUNCHER)])
    mock_run.assert_called_once_with(["xdotool", "key", "Super_L"], check=True)


def test_launcher_toggle_prefers_uinput_when_available():
    router = LinuxSystemRouter()
    router._key_ui = object()
    router._e = object()
    with patch.object(LinuxSystemRouter, "_emit_uinput_super", return_value=True) as emit:
        with patch("linux_system_router.subprocess.run") as mock_run:
            router.execute([SystemAction(SystemActionType.TOGGLE_LAUNCHER)])
    emit.assert_called_once_with(False)
    mock_run.assert_not_called()


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
@patch("linux_system_router.subprocess.check_output")
def test_set_volume_and_rollback(mock_output, mock_run, _which):
    mock_output.return_value = b"35%\n"
    router = LinuxSystemRouter()
    baseline = router.current_volume_percent()
    assert baseline == 35
    router.execute([SystemAction(SystemActionType.SET_VOLUME, 52.0)])
    router.rollback_volume()
    assert mock_run.call_args_list[-1].args[0] == ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "35%"]


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
@patch("linux_system_router.subprocess.check_output")
def test_set_volume_captures_current_percent_as_baseline(mock_output, mock_run, _which):
    mock_output.return_value = "Volume: front-left: 22937 / 35% / -13.00 dB"
    router = LinuxSystemRouter()
    router.execute([SystemAction(SystemActionType.SET_VOLUME, 52.0)])
    assert router.volume_baseline == 35
    mock_run.assert_called_with(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "52%"], check=True)


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
def test_adopt_gate_baseline_before_set_volume(mock_run, _which):
    router = LinuxSystemRouter()
    router.adopt_volume_baseline(22)
    router.execute([SystemAction(SystemActionType.SET_VOLUME, 80.0)])
    assert router.volume_baseline == 22
    router.rollback_volume()
    assert mock_run.call_args_list[-1].args[0] == ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "22%"]


@patch("linux_system_router.shutil.which", side_effect=_which_pactl)
@patch("linux_system_router.subprocess.run")
@patch("linux_system_router.subprocess.check_output")
def test_current_volume_parses_pactl_percent(mock_output, mock_run, _which):
    mock_output.return_value = "Volume: front-left: 39321 / 60% / -13.00 dB"
    router = LinuxSystemRouter()
    assert router.current_volume_percent() == 60


@patch("linux_system_router.shutil.which", side_effect=_which_wpctl)
@patch("linux_system_router.subprocess.run")
@patch("linux_system_router.subprocess.check_output")
def test_wpctl_volume_roundtrip(mock_output, mock_run, _which):
    mock_output.return_value = "Volume: 0.40\n"
    router = LinuxSystemRouter()
    assert router.current_volume_percent() == 40
    router.execute([SystemAction(SystemActionType.SET_VOLUME, 55.0)])
    mock_run.assert_called_with(
        ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "0.55"],
        check=True,
    )
