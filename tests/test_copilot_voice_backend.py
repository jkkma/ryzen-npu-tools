import base64
import contextlib
from email.message import Message
from email.parser import BytesParser
import io
import json
import os
import socket
import unittest
from unittest.mock import Mock, patch
import wave

from copilot import voice_backend as voice


def delta(raw):
    return {"type": "speech.audio.delta", "audio": base64.b64encode(raw).decode()}


DONE = {"type": "speech.audio.done", "format": "pcm", "sample_rate": 24000,
        "ended": True, "capped": False}


def stream(*events):
    data = b"".join(b"data: " + json.dumps(item).encode() + b"\n\n" for item in events)
    response = io.BytesIO(data)
    response.headers = Message()
    response.headers["Content-Type"] = "text/event-stream; charset=utf-8"
    return response


class Interrupt(BaseException):
    pass


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.session = voice.VoiceSession()
        self.addCleanup(self.session.__exit__)
        self.child = Mock(pid=1234)
        self.child.poll.return_value = None
        self.session.server = self.child
        self.session.ready = True
        self.session.port = 54321
        self.session.deadline = float("inf")
        self.calls = []
        self.audio = b"\x01\x02" * 16000
        self.asr = {"text": "  ¿De qué\ncolor? "}
        self.choice = {"message": {"content": "Azul.", "reasoning_content": "private"},
                       "finish_reason": "stop"}
        self.events = [delta(b"\xff\x00"), delta(b"\x02\x01"), DONE]

    @contextlib.contextmanager
    def request(self, path, body, content_type="application/json"):
        self.calls.append((path, body, content_type))
        if path == "audio/transcriptions":
            yield io.BytesIO(json.dumps(self.asr).encode())
        elif path == "chat/completions":
            yield io.BytesIO(json.dumps({"choices": [self.choice]}).encode())
        elif path == "audio/speech":
            yield stream(*self.events)
        else:
            self.fail(f"Unexpected request {path}")

    def turn(self, play=None):
        stages = []
        with patch.object(self.session, "request", self.request):
            self.session.turn(self.audio, stages.append, play or Mock())
        return stages

    def test_real_multipart_wav_and_stream_contract(self):
        chunks = []
        self.assertEqual(self.turn(chunks.append), ["transcribing", "thinking", "speaking"])
        self.assertEqual([req[0] for req in self.calls],
                         ["audio/transcriptions", "chat/completions", "audio/speech"])
        _, body, content = self.calls[0]
        message = BytesParser().parsebytes(f"Content-Type: {content}\r\n\r\n".encode() + body)
        fields = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                  for part in message.get_payload()}
        self.assertEqual(fields["model"], voice.ASR.encode())
        self.assertEqual(fields["response_format"], b"json")
        with wave.open(io.BytesIO(fields["file"])) as wav:
            self.assertEqual(wav.getparams()[:4], (1, 2, 16000, 16000))
            self.assertEqual(wav.readframes(16000), self.audio)
        chat = json.loads(self.calls[1][1])
        self.assertEqual(chat["model"], voice.CHAT)
        self.assertEqual(chat["messages"][-1], {"role": "user", "content": "¿De qué color?"})
        self.assertFalse(chat["think"])
        self.assertEqual(json.loads(self.calls[2][1]), {
            "model": voice.TTS, "voice": "ryan", "language": "auto", "input": "Azul.",
            "stream_format": "sse",
        })
        self.assertEqual(chunks, [b"\xff\x00", b"\x02\x01"])
        self.assertFalse(self.session.history)
        self.session.commit()
        self.assertEqual(self.session.history[-1], {"role": "assistant", "content": "Azul."})

    def test_only_played_turns_enter_bounded_history(self):
        self.asr["text"] = "unplayed"
        self.turn()
        for number in range(voice.MAX_TURNS + 1):
            self.asr["text"] = str(number)
            self.turn()
            self.session.commit()
        messages = json.loads(self.calls[-2][1])["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["content"], "0")
        self.assertNotIn("unplayed", str(messages))
        self.assertEqual(len(self.session.history), 2 * voice.MAX_TURNS)
        self.assertEqual(self.session.history[0]["content"], "1")
        self.session.__exit__()
        self.assertFalse(self.session.history)
        self.child.kill.assert_called_once()
        self.child.wait.assert_called_once()

    def test_new_hold_cancels_speech_without_reloading_or_storing_partial_turn(self):
        self.turn()
        self.session.commit()
        before = self.session.history.copy()
        self.asr["text"] = "discard this question"
        with self.assertRaises(voice.Interrupted):
            self.turn(Mock(side_effect=voice.Interrupted))
        self.session.commit()
        self.assertEqual(self.session.history, before)
        self.assertIs(self.session.server, self.child)
        self.child.kill.assert_not_called()
        self.asr["text"] = "next question"
        self.turn()
        self.assertNotIn(b"discard this question", self.calls[-2][1])

    def test_barge_in_closes_the_request_at_each_inference_stage(self):
        for stage in ("audio/transcriptions", "chat/completions", "audio/speech"):
            with (self.subTest(stage=stage),
                  patch.object(voice.http.client, "HTTPConnection") as client,
                  patch.object(voice, "owns_listener", return_value=True)):
                connection = client.return_value
                response = connection.getresponse.return_value.__enter__.return_value
                response.status = 200
                response.read.return_value = json.dumps(self.asr).encode()
                if stage == "audio/speech":
                    response.read.side_effect = [json.dumps(self.asr).encode(),
                                                 json.dumps({"choices": [self.choice]}).encode()]

                def interrupt(method, path, *_):
                    if path == "/v1/" + stage:
                        raise voice.Interrupted

                connection.request.side_effect = interrupt
                with self.assertRaises(voice.Interrupted):
                    self.session.turn(self.audio, Mock(), Mock())
                connection.close.assert_called()
                self.assertIs(self.session.server, self.child)
                self.child.kill.assert_not_called()
                self.assertFalse(self.session.pending)

    def test_unexpected_interrupt_reaps_only_child(self):
        self.turn()
        self.session.commit()
        before = self.session.history.copy()
        play = Mock(side_effect=Interrupt)
        with self.assertRaises(Interrupt):
            self.turn(play)
        play.assert_called_once_with(b"\xff\x00")
        self.session.commit()
        self.assertEqual(self.session.history, before)
        self.assertIsNone(self.session.server)
        self.child.kill.assert_called_once()
        self.child.wait.assert_called_once()

    def test_blank_or_invalid_transcript_never_calls_gemma(self):
        for data in ({"text": " \t"}, {"text": 7}, {"error": "private speech"}):
            with self.subTest(data=data):
                self.asr = data
                self.session.server = self.child
                self.calls.clear()
                with self.assertRaises(voice.VoiceError) as problem:
                    self.turn()
                self.assertNotIn("private", str(problem.exception))
                self.assertEqual(len(self.calls), 1)
                self.assertIsNone(self.session.server)

    def test_no_speech_or_history_for_incomplete_chat(self):
        self.choice["finish_reason"] = "length"
        with self.assertRaises(voice.VoiceError):
            self.turn()
        self.assertEqual(len(self.calls), 2)
        self.assertFalse(self.session.pending)
        self.assertIsNone(self.session.server)

    def test_rejects_truncated_empty_misaligned_invalid_or_capped_speech(self):
        first = delta(b"\1\2")
        for events in ([first], [DONE], [delta(b"\1"), DONE],
                       [first, dict(DONE, capped=True)], [first, dict(DONE, ended=False)],
                       [first, dict(DONE, sample_rate=16000)], [first, {"type": "error"}],
                       [{"type": "speech.audio.delta", "audio": "not base64"}]):
            with self.subTest(events=events):
                self.session.server = self.child
                self.events = events
                with self.assertRaises(voice.VoiceError):
                    self.turn()
                self.assertFalse(self.session.pending)
                self.assertIsNone(self.session.server)

    def test_oversized_speech_is_rejected_before_playback(self):
        play = Mock()
        with patch.object(voice, "MAX_SPEECH_SECONDS", 0):
            with self.assertRaises(voice.VoiceError):
                self.turn(play)
        play.assert_not_called()

    def test_timeout_and_server_error_do_not_expose_payloads(self):
        for status in (TimeoutError("secret"), 500):
            with (self.subTest(status=status),
                  patch.object(voice.http.client, "HTTPConnection") as client,
                  patch.object(voice, "owns_listener", return_value=True)):
                self.session.server = self.child
                conn = client.return_value
                if isinstance(status, Exception):
                    conn.getresponse.side_effect = status
                else:
                    response = conn.getresponse.return_value.__enter__.return_value
                    response.status = status
                    response.read.return_value = b'{"error": "secret"}'
                with self.assertRaises(voice.VoiceError) as problem:
                    self.session.turn(self.audio, Mock(), Mock())
                self.assertNotIn("secret", str(problem.exception))
                self.assertIsNone(self.session.server)
                conn.close.assert_called_once()

    def test_refuses_unowned_listener_before_sending_any_body(self):
        with (patch.object(voice.http.client, "HTTPConnection") as client,
              patch.object(voice, "owns_listener", return_value=False)):
            with self.assertRaisesRegex(voice.VoiceError, "voice server"):
                self.session.turn(self.audio, Mock(), Mock())
            client.return_value.connect.assert_called_once()
            client.return_value.request.assert_not_called()
            client.return_value.close.assert_called_once()
            self.child.kill.assert_called_once()

    def test_listener_matches_exact_process_and_loopback_only(self):
        with socket.socket() as listener:
            listener.bind((voice.HOST, 0))
            listener.listen()
            port = listener.getsockname()[1]
            self.assertTrue(voice.owns_listener(os.getpid(), port))
            self.assertFalse(voice.owns_listener(os.getppid(), port))

    def test_models_must_already_be_installed(self):
        with (voice.VoiceSession() as session,
              patch.object(voice.subprocess, "run") as listing,
              patch.object(voice.subprocess, "Popen") as launch):
            listing.return_value.stdout = f"- {voice.CHAT}\n- {voice.ASR}\n".encode()
            with self.assertRaisesRegex(voice.VoiceError, "qwen3-tts"):
                session.start()
            launch.assert_not_called()

    def test_server_loaded_during_silence_can_answer_a_late_first_hold(self):
        self.session.ready = False
        self.session.deadline = 0
        with (patch.object(voice, "owns_listener", return_value=True),
              patch.object(self.session, "request") as request):
            self.session.wait_ready()
        request.assert_called_once_with("models", timeout=1)
        self.assertTrue(self.session.ready)

    def test_one_private_child_and_bounded_startup(self):
        with (patch.dict(os.environ, {}, clear=True),
              patch.object(os, "sched_getaffinity", return_value={1, 3, 5, 7}),
              voice.VoiceSession() as session,
              patch.object(voice.subprocess, "run") as listing,
              patch.object(voice.subprocess, "Popen", return_value=self.child) as launch,
              patch.object(voice, "owns_listener", return_value=False),
              patch.object(voice, "START_TIMEOUT", 0)):
            listing.return_value.stdout = f"- {voice.CHAT}\n- {voice.ASR}\n- {voice.TTS}\n".encode()
            session.start()
            session.start()
            launch.assert_called_once()
            args = launch.call_args.args[0]
            self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
            self.assertEqual(args[args.index("--cors") + 1], "0")
            self.assertEqual(launch.call_args.kwargs["env"]["FLM_LOG_CONTENT"], "0")
            self.assertEqual(launch.call_args.kwargs["env"]["FLM_LOG_RAW_OUTPUT"], "0")
            self.assertEqual(launch.call_args.kwargs["env"]["OMP_PROC_BIND"], "false")
            self.assertEqual(launch.call_args.kwargs["env"]["FLM_GEMMA4E_THREADS"], "4")
            self.assertEqual(launch.call_args.kwargs["env"]["OMP_NUM_THREADS"], "4")
            self.assertNotIn("OMP_PROC_BIND", os.environ)
            self.assertEqual(launch.call_args.kwargs["stdout"], voice.subprocess.DEVNULL)
            with self.assertRaisesRegex(voice.VoiceError, "NPU"):
                session.turn(self.audio, Mock(), Mock())
            self.child.kill.assert_called_once()
            self.child.wait.assert_called_once()

    def test_respects_explicit_affinity_and_thread_settings(self):
        custom = {"OMP_PROC_BIND": "spread", "OMP_NUM_THREADS": "4", "FLM_GEMMA4E_THREADS": "3"}
        with (patch.dict(os.environ, custom),
              voice.VoiceSession() as session,
              patch.object(voice.subprocess, "run") as listing,
              patch.object(voice.subprocess, "Popen", return_value=self.child) as launch):
            listing.return_value.stdout = f"- {voice.CHAT}\n- {voice.ASR}\n- {voice.TTS}\n".encode()
            session.start()
            child_env = launch.call_args.kwargs["env"]
            for key, value in custom.items():
                self.assertEqual(child_env[key], value)
