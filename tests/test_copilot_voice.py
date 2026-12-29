import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from gi.repository import Gio, GLib

from copilot import dictation, voice_backend


def load_voice():
    spec = importlib.util.spec_from_file_location("voice", Path(voice_backend.__file__).with_name("voice.py"))
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, dictation=dictation, voice_backend=voice_backend):
        spec.loader.exec_module(module)
    return module


voice = load_voice()


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(signal.signal, signal.SIGUSR1, signal.getsignal(signal.SIGUSR1))

    def test_status_replaces_a_single_transient_notification(self):
        bus = Mock()
        bus.call_sync.return_value = GLib.Variant("(u)", (123,))
        with patch.object(Gio, "bus_get_sync", return_value=bus):
            status = voice.Status()
            status("Listening")
            status("Thinking")
            status("Conversation cleared", 1500)
        messages = [call.args[4].unpack() for call in bus.call_sync.call_args_list]
        self.assertEqual([item[1] for item in messages], [0, 123, 123])
        self.assertEqual(messages[-1][-1], 1500)
        self.assertEqual(messages[-1][-2], {"transient": True, "suppress-sound": True})

    def test_early_release_preserves_the_next_hold(self):
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        os.write(writer, b"srs")
        os.close(writer)
        with (patch.object(dictation, "microphone_recorder", return_value=[]),
              patch.object(dictation.subprocess, "Popen") as start):
            self.assertEqual(dictation.capture_audio(reader, listening=Mock()), b"")
            self.assertEqual(os.read(reader, 2), b"rs")
            self.assertIsNone(dictation.capture_audio(reader, listening=Mock()))
            start.assert_not_called()

    def test_queued_release_after_startup_failure_never_starts_capture(self):
        self.enterContext(patch.object(voice, "Status"))
        with (patch.object(voice, "VoiceSession") as factory,
              patch.object(voice, "capture_audio") as capture,
              patch.object(voice.select, "select", return_value=([0], [], [])),
              patch.object(voice.os, "read", side_effect=[b"s", b"r", b""])):
            session = factory.return_value.__enter__.return_value
            session.start.side_effect = [voice.VoiceError("Check installed models"), None]
            capture.return_value = None
            voice.conversation()
            self.assertEqual(session.start.call_count, 2)
            capture.assert_called_once()

    def test_interrupt_then_tap_clears_without_a_new_recording(self):
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        os.write(writer, b"i")
        os.close(writer)
        with (patch.object(voice, "CONTROL", reader),
              patch.object(voice, "VoiceSession") as factory,
              patch.object(voice, "Status"),
              patch.object(voice, "capture_audio", return_value=b"spoken") as capture,
              patch.object(voice, "has_audio_activity", return_value=True)):
            session = factory.return_value.__enter__.return_value
            self.assertIsNone(voice.conversation())
            capture.assert_called_once()
            session.turn.assert_not_called()
            session.commit.assert_not_called()
            factory.return_value.__exit__.assert_called_once()

    def test_idle_session_is_closed_before_the_next_hold(self):
        self.enterContext(patch.object(voice, "Status"))
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        self.addCleanup(os.close, writer)
        with (patch.object(voice, "VoiceSession") as factory,
              patch.object(voice, "capture_audio", return_value=bytes(32000)),
              patch.object(voice, "IDLE_SECONDS", .01),
              patch.object(voice, "CONTROL", reader)):
            self.assertTrue(voice.conversation())
            factory.return_value.__exit__.assert_called_once()
            os.write(writer, b"sir")
            self.assertEqual(voice.next_hold(None), b"r")

    def test_barge_in_during_playback_uses_one_hold_for_the_next_question(self):
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        self.addCleanup(os.close, writer)
        session = Mock()
        player = Mock()
        player.stdin.fileno.return_value = os.open(os.devnull, os.O_WRONLY)
        self.addCleanup(os.close, player.stdin.fileno())
        player.wait.return_value = 0

        def play_audio(audio, stage, play):
            play(b"abcd")
            if audio == b"first":
                os.write(writer, b"irs")
                voice.interrupt()

        def capture(fd, *, listening):
            if not session.turn.call_count:
                return b"first"
            if session.turn.call_count == 1:
                self.assertEqual(os.read(fd, 1), b"s")
                return b"second"
            return None

        def commit():
            os.write(writer, b"r")

        session.turn.side_effect = play_audio
        session.commit.side_effect = commit
        with (patch.object(voice, "CONTROL", reader), patch.object(voice, "IDLE_SECONDS", .1),
              patch.object(voice, "Status"), patch.object(voice, "VoiceSession") as factory,
              patch.object(voice, "capture_audio", side_effect=capture),
              patch.object(voice, "has_audio_activity", return_value=True),
              patch.object(voice.subprocess, "Popen", return_value=player),
              patch.object(voice, "stop_process") as stop):
            factory.return_value.__enter__.return_value = session
            self.assertIsNone(voice.conversation())
            self.assertEqual([call.args[0] for call in session.turn.call_args_list], [b"first", b"second"])
            session.commit.assert_called_once()
            self.assertEqual(stop.call_count, 2)

    def test_no_clipboard_or_inference_for_silence(self):
        self.enterContext(patch.object(voice, "Status"))
        with (patch.object(voice, "VoiceSession") as session,
              patch.object(voice, "capture_audio", return_value=bytes(32000)),
              patch.object(voice.select, "select", return_value=([], [], [])),
              patch.object(dictation, "deliver") as deliver):
            self.assertTrue(voice.conversation())
            session.return_value.__enter__.return_value.turn.assert_not_called()
            session.return_value.__exit__.assert_called_once()
            deliver.assert_not_called()

    def test_commit_only_after_drain_and_close_player_on_interrupt(self):
        self.enterContext(patch.object(voice, "interrupt"))
        for outcome in (0, 1, voice.Interrupted(), subprocess.TimeoutExpired("pacat", 90)):
            with self.subTest(outcome=outcome):
                session = Mock()
                session.turn.side_effect = lambda audio, stage, play: play(b"abcde" * 2)
                player = Mock()
                player.stdin.fileno.return_value = 77
                with (patch.object(voice.subprocess, "Popen", return_value=player) as start,
                      patch.object(voice.os, "write", side_effect=[4, 6]) as write,
                      patch.object(voice, "stop_process") as stop):
                    if outcome == 0:
                        player.wait.return_value = 0
                        voice.answer(session, b"speech", Mock())
                        session.commit.assert_called_once()
                    else:
                        if isinstance(outcome, int):
                            player.wait.return_value = outcome
                        else:
                            player.wait.side_effect = outcome
                        with self.assertRaises((voice.Interrupted, voice.VoiceError, subprocess.TimeoutExpired)):
                            voice.answer(session, b"speech", Mock())
                        session.commit.assert_not_called()
                    self.assertEqual(write.call_count, 2)
                    self.assertEqual(bytes(write.call_args.args[1]), b"eabcde")
                    self.assertIn("--rate=24000", start.call_args.args[0])
                    stop.assert_called_once_with(player)
                    player.stdin.close.assert_called()
