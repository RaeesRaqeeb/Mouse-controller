from control_gate import VoiceCommand
from voice_commands import VoiceCommandListener, parse_voice_command


def test_parse_wake_phrase():
    assert parse_voice_command("wake up buddy", 0.91) == VoiceCommand.VOICE_ACTIVATE


def test_parse_short_wake_phrase():
    assert parse_voice_command("wake", 0.91) == VoiceCommand.VOICE_ACTIVATE
    assert parse_voice_command("wake up", 0.88) == VoiceCommand.VOICE_ACTIVATE


def test_parse_sleep_phrase():
    assert parse_voice_command("sleep time buddy", 0.91) == VoiceCommand.VOICE_DEACTIVATE


def test_parse_short_sleep_phrase():
    assert parse_voice_command("sleep", 0.91) == VoiceCommand.VOICE_DEACTIVATE
    assert parse_voice_command("sleep time", 0.91) == VoiceCommand.VOICE_DEACTIVATE


def test_parse_rejects_low_confidence_text():
    assert parse_voice_command("wake up buddy", 0.10) is None


def test_listener_poll_drains_events():
    listener = VoiceCommandListener()
    listener._events.append(VoiceCommand.VOICE_ACTIVATE)
    listener._events.append(VoiceCommand.VOICE_DEACTIVATE)
    assert listener.poll() == [VoiceCommand.VOICE_ACTIVATE, VoiceCommand.VOICE_DEACTIVATE]
    assert listener.poll() == []


def test_pcm_recorder_prefers_pw_record():
    cmd = VoiceCommandListener._recorder_cmd()
    assert cmd is not None
    assert "pw-record" in cmd[0] or "parec" in cmd[0]


def test_submit_transcript_enqueues_wake():
    listener = VoiceCommandListener()
    assert listener.submit_transcript("Wake up buddy") == VoiceCommand.VOICE_ACTIVATE
    assert listener.poll() == [VoiceCommand.VOICE_ACTIVATE]
