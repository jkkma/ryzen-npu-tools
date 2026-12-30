import importlib.util
import io
import json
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

        def play_audio(audio, stage, expect, play):
            expect("Yes.")
            play(bytes(48000))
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
                session.turn.side_effect = lambda audio, stage, expect, play: (expect("Yes."), play(b"abcde" * 2))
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

    def test_a_late_interrupt_cannot_skip_the_cleanup(self):
        """Changing the handler delivers a signal that is already pending."""
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        self.addCleanup(os.close, writer)
        change = signal.signal
        session = Mock()

        def fail(audio, stage, expect, play):
            expect("Yes.")
            play(bytes(96000))
            os.write(writer, b"i")
            raise voice.VoiceError("Local voice request failed")

        def deliver_pending_first(number, handler):
            if handler == signal.SIG_IGN:
                os.kill(os.getpid(), number)
            return change(number, handler)

        session.turn.side_effect = fail
        with (patch.object(voice, "CONTROL", reader), patch.object(voice, "PLAYER", ["/bin/cat"]),
              patch.object(voice.signal, "signal", side_effect=deliver_pending_first),
              patch.object(voice, "stop_process", wraps=voice.stop_process) as stop,
              self.assertRaisesRegex(voice.VoiceError, "request failed")):
            voice.answer(session, b"", Mock())
        stop.assert_called_once()
        self.assertIsNotNone(stop.call_args.args[0].poll())
        self.assertEqual(signal.getsignal(signal.SIGUSR1), signal.SIG_IGN)

    def test_interrupt_before_the_reserve_fills_plays_nothing(self):
        session = Mock()

        def play_audio(audio, stage, expect, play):
            expect("Yes.")
            play(b"ab" * 100)
            raise voice.Interrupted

        session.turn.side_effect = play_audio
        with (patch.object(voice, "interrupt"), patch.object(voice.subprocess, "Popen") as start,
              patch.object(voice, "stop_process") as stop, patch.object(voice.os, "write") as write):
            with self.assertRaises(voice.Interrupted):
                voice.answer(session, b"speech", Mock())
            start.assert_called_once()
            write.assert_not_called()
            stop.assert_called_once_with(start.return_value)
            session.commit.assert_not_called()

    def test_lost_player_is_a_sound_problem(self):
        session = Mock()
        session.turn.side_effect = lambda audio, stage, expect, play: (expect("Yes."), play(bytes(48000)))
        with (patch.object(voice, "interrupt"), patch.object(voice.subprocess, "Popen"),
              patch.object(voice, "stop_process"),
              patch.object(voice.os, "write", side_effect=BrokenPipeError)):
            with self.assertRaisesRegex(voice.VoiceError, "Sound Settings"):
                voice.answer(session, b"speech", Mock())
            session.commit.assert_not_called()

    def test_player_that_cannot_start_is_not_a_model_failure(self):
        session = voice_backend.VoiceSession()
        session.servers, session.loading, session.broken = {"tts": Mock()}, Mock(), False
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": "Yes."}}]}
        with (patch.object(voice, "interrupt"), patch.object(session, "close"),
              patch.object(session, "transcribe", return_value="Is it?"),
              patch.object(session, "request") as request,
              patch.object(voice.subprocess, "Popen", side_effect=FileNotFoundError) as start):
            request.return_value.__enter__.return_value = io.StringIO(json.dumps(reply))
            with self.assertRaisesRegex(voice.VoiceError, "Sound Settings"):
                voice.answer(session, b"speech", Mock())
            self.assertEqual(start.call_args.args[0], voice.PLAYER)
            # It stops before requesting speech, and the next start still loads three processes.
            self.assertEqual([call.args[0] for call in request.call_args_list], ["chat/completions"])
        self.assertFalse(session.together or session.history or session.pending)

    def test_reply_without_audio_is_an_error(self):
        with (patch.object(voice, "interrupt"), patch.object(voice.subprocess, "Popen") as start):
            with self.assertRaisesRegex(voice.VoiceError, "no audio"):
                voice.answer(Mock(), b"speech", Mock())
            start.assert_not_called()


class PlayoutTests(unittest.TestCase):
    """Replay chunk arrival times against a simulated speaker, without sound or sleeping."""

    def replay(self, frame_ms, frames, late=(), wait=450):
        """Return the start delay after the first chunk, and the silence. wait: ms from request to first chunk."""
        clock = Mock()
        written = bytearray()
        sent = b"".join(bytes([n % 251, 1]) * 1920 for n in range(frames))
        started = finished = None
        stall = 0
        with (patch.object(voice, "time", clock), patch.object(voice.subprocess, "Popen") as popen,
              patch.object(voice.os, "write", side_effect=lambda _, data: written.extend(data) or len(data))):
            popen.return_value.wait.return_value = 0
            playout = voice.Playout()
            clock.monotonic.return_value = -wait / 1000
            playout.expect("x" * round(frames * .08 / voice.SECONDS_PER_BYTE))
            delay = 0
            for index, first in enumerate(range(0, frames, 4)):
                delay += dict(late).get(index, 0)
                now = clock.monotonic.return_value = (index * 4 * frame_ms + delay) / 1000
                if finished is not None and now > finished:
                    stall += now - finished
                    finished = now
                before = len(written)
                playout.feed(sent[first * 3840:(first + 4) * 3840])
                if len(written) > before:
                    if started is None:
                        started = finished = now
                    finished += (len(written) - before) / 48000
            early = started
            playout.drain()
            popen.assert_called_once()
        self.assertEqual(bytes(written), sent)
        return early, round(stall, 6)

    def test_fast_speech_waits_for_one_more_chunk_and_absorbs_jitter(self):
        self.assertEqual(self.replay(60, 100), (.24, 0))
        # One chunk arrives 0.35 s late. The old player had 0.08 s in hand.
        self.assertEqual(self.replay(60, 100, late={3: 350}.items())[1], 0)

    def test_slow_speech_waits_longer_the_longer_the_reply(self):
        previous = 0
        for frame_ms, frames in ((85, 40), (85, 180), (90, 180)):
            with self.subTest(frame_ms=frame_ms, frames=frames):
                started, stall = self.replay(frame_ms, frames, wait=650)
                self.assertEqual(stall, 0)
                self.assertGreater(started, previous)
                previous = started

    def test_quick_second_chunk_does_not_hide_slow_speech(self):
        # Recorded with six busy workers. Judging by the second chunk alone started
        # this reply with 0.64 s in hand and paused it eight times.
        waits = (260, 342, 345, 308, 296, 307, 311, 313, 336, 367, 259, 335, 333, 407, 471,
                 354, 439, 437, 517, 270, 379, 429, 396, 344, 333, 298, 411, 447, 248)
        late = {index: ms - 320 for index, ms in enumerate(waits, 1)}
        for wait in (600, 650, 700):
            with self.subTest(wait=wait):
                started, stall = self.replay(80, 120, late=late, wait=wait)
                self.assertEqual(stall, 0)
                self.assertLess(started, 2)

    def test_late_first_chunk_is_not_slow_speech(self):
        # In the single-process fallback, the first reply's first chunk took 1.31 s.
        self.assertEqual(self.replay(60, 100, wait=1310), self.replay(60, 100, wait=750))
        self.assertLess(self.replay(60, 100, wait=1310)[0], .8)

    def test_wait_is_bounded_when_generation_cannot_keep_up(self):
        started, stall = self.replay(160, 200, wait=650)
        self.assertGreater(stall, 0)
        self.assertLess(started + .65, voice.MAX_WAIT + .64)

    def test_tiny_reply_plays_whole_as_soon_as_it_ends(self):
        for frames in (1, 2, 4, 7):
            with self.subTest(frames=frames):
                self.assertEqual(self.replay(60, frames), (None, 0))
