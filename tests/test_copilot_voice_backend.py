import base64
from concurrent.futures import Future
import contextlib
from email.message import Message
from email.parser import BytesParser
import io
import json
import os
from pathlib import Path
import signal
import socket
import threading
import time
import unittest
from unittest.mock import MagicMock, Mock, patch
import wave

from copilot import voice_backend as voice

TAGS = (voice.ASR, voice.CHAT, voice.TTS)
prefetch = voice.prefetch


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
        # Never touch the real model files, FastFlowLM or the NPU.
        self.enterContext(patch.object(voice, "prefetch", return_value=[]))
        self.enterContext(patch.object(voice, "FLM", "/nonexistent/flm"))
        self.session = voice.VoiceSession()
        self.addCleanup(self.session.__exit__)
        self.child = self.process()
        self.serve()
        self.calls = []
        self.audio = b"\x01\x02" * 16000
        self.asr = {"text": "  ¿De qué\ncolor? "}
        self.choice = {"message": {"content": "Azul.", "reasoning_content": "private"},
                       "finish_reason": "stop"}
        self.events = [delta(b"\xff\x00"), delta(b"\x02\x01"), DONE]

    @staticmethod
    def process():
        child = Mock(pid=1234)
        child.poll.return_value = None
        child.kill.side_effect = lambda: setattr(child.poll, "return_value", -9)
        return child

    def serve(self):
        """Pretend all three models are loaded. The transcription process is self.child."""
        self.child.poll.return_value = None
        self.session.servers = {}
        for tag in TAGS:
            with patch.object(voice.subprocess, "Popen",
                              return_value=self.child if tag == voice.ASR else self.process()):
                self.session.servers[tag] = voice.Server([], 54321, {})
            self.session.servers[tag].ready = True

        self.session.loading = Future()
        self.session.loading.set_result(None)
        self.session.broken = False

    def load(self):
        """Run the loading thread, because it blocks SIGUSR1 there."""
        self.session.loading = Future()
        thread = threading.Thread(target=self.session.load, daemon=True,
                                  args=(self.session.servers, self.session.loading))
        thread.start()
        return thread

    def assert_reaped(self, children):
        for child in children:
            child.kill.assert_called()
            child.wait.assert_called()
            self.assertIsNotNone(child.poll())
        self.assertFalse(self.session.servers)

    @contextlib.contextmanager
    def request(self, path, body, content_type="application/json", expect=200):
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
        self.expect = Mock()
        with patch.object(self.session, "request", self.request):
            self.session.turn(self.audio, stages.append, self.expect, play or Mock())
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
        self.expect.assert_called_once_with("Azul.")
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
        self.assertIs(self.session.servers[voice.ASR].process, self.child)
        self.child.kill.assert_not_called()
        self.asr["text"] = "next question"
        self.turn()
        self.assertNotIn(b"discard this question", self.calls[-2][1])

    def test_barge_in_closes_the_request_at_each_inference_stage(self):
        for stage in ("audio/transcriptions", "chat/completions", "audio/speech"):
            with (self.subTest(stage=stage),
                  patch.object(voice.http.client, "HTTPConnection") as client,
                  patch.object(voice, "owns_listener", return_value=True)):
                self.session.unfinished = None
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
                    self.session.turn(self.audio, Mock(), Mock(), Mock())
                connection.close.assert_called()
                self.assertIs(self.session.servers[voice.ASR].process, self.child)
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
        self.assertFalse(self.session.servers)
        self.child.kill.assert_called_once()
        self.child.wait.assert_called_once()

    def test_blank_or_invalid_transcript_never_calls_gemma(self):
        for data in ({"text": " \t"}, {"text": 7}, {"error": "private speech"}):
            with self.subTest(data=data):
                self.asr = data
                self.serve()
                self.calls.clear()
                with self.assertRaises(voice.VoiceError) as problem:
                    self.turn()
                self.assertNotIn("private", str(problem.exception))
                self.assertEqual(len(self.calls), 1)
                self.assertFalse(self.session.servers)

    def test_no_speech_or_history_for_incomplete_chat(self):
        self.choice["finish_reason"] = "length"
        with self.assertRaises(voice.VoiceError):
            self.turn()
        self.assertEqual(len(self.calls), 2)
        self.assertFalse(self.session.pending)
        self.assertFalse(self.session.servers)

    def test_rejects_truncated_empty_misaligned_invalid_or_capped_speech(self):
        first = delta(b"\1\2")
        for events in ([first], [DONE], [delta(b"\1"), DONE],
                       [first, dict(DONE, capped=True)], [first, dict(DONE, ended=False)],
                       [first, dict(DONE, sample_rate=16000)], [first, {"type": "error"}],
                       [{"type": "speech.audio.delta", "audio": "not base64"}]):
            with self.subTest(events=events):
                self.serve()
                self.events = events
                with self.assertRaises(voice.VoiceError):
                    self.turn()
                self.assertFalse(self.session.pending)
                self.assertFalse(self.session.servers)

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
                self.serve()
                conn = client.return_value
                if isinstance(status, Exception):
                    conn.getresponse.side_effect = status
                else:
                    response = conn.getresponse.return_value.__enter__.return_value
                    response.status = status
                    response.read.return_value = b'{"error": "secret"}'
                with self.assertRaises(voice.VoiceError) as problem:
                    self.session.turn(self.audio, Mock(), Mock(), Mock())
                self.assertNotIn("secret", str(problem.exception))
                self.assertFalse(self.session.servers)
                conn.close.assert_called_once()

    def test_refuses_unowned_listener_before_sending_any_body(self):
        with (patch.object(voice.http.client, "HTTPConnection") as client,
              patch.object(voice, "owns_listener", return_value=False)):
            with self.assertRaisesRegex(voice.VoiceError, "voice server"):
                self.session.turn(self.audio, Mock(), Mock(), Mock())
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
        server = self.session.servers[voice.ASR]
        server.ready = False
        server.deadline = 0
        with (patch.object(voice, "owns_listener", return_value=True),
              patch.object(server, "request") as request):
            server.wait_ready()
        request.assert_called_once_with("models", timeout=1)
        self.assertTrue(server.ready)

    def test_private_children_and_bounded_startup(self):
        with (patch.dict(os.environ, {}, clear=True),
              patch.object(os, "sched_getaffinity", return_value={1, 3, 5, 7}),
              voice.VoiceSession() as session,
              patch.object(voice.subprocess, "run") as listing,
              patch.object(voice.subprocess, "Popen", side_effect=lambda *_, **__: self.process()) as launch,
              patch.object(voice, "owns_listener", return_value=False)):
            listing.return_value.stdout = f"- {voice.CHAT}\n- {voice.ASR}\n- {voice.TTS}\n".encode()
            session.start()
            session.start()
            self.assertEqual(launch.call_count, 3)
            children = [server.process for server in session.servers.values()]
            commands = [call.args[0] for call in launch.call_args_list]
            for args in commands:
                self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
                self.assertEqual(args[args.index("--cors") + 1], "0")
            self.assertEqual(len({args[args.index("--port") + 1] for args in commands}), 3)
            self.assertEqual(launch.call_args.kwargs["env"]["FLM_LOG_CONTENT"], "0")
            self.assertEqual(launch.call_args.kwargs["env"]["FLM_LOG_RAW_OUTPUT"], "0")
            self.assertEqual(launch.call_args.kwargs["env"]["OMP_PROC_BIND"], "false")
            self.assertEqual(launch.call_args.kwargs["env"]["FLM_GEMMA4E_THREADS"], "4")
            self.assertEqual(launch.call_args.kwargs["env"]["OMP_NUM_THREADS"], "4")
            self.assertEqual(launch.call_args.kwargs["env"]["GOMP_SPINCOUNT"], "300000")
            self.assertNotIn("OMP_PROC_BIND", os.environ)
            self.assertEqual(launch.call_args.kwargs["stdout"], voice.subprocess.DEVNULL)
            for server in session.servers.values():
                server.deadline = 0
            with self.assertRaisesRegex(voice.VoiceError, "NPU"):
                session.turn(self.audio, Mock(), Mock(), Mock())
            for child in children:
                child.kill.assert_called_once()
                child.wait.assert_called_once()

    def test_respects_explicit_affinity_and_thread_settings(self):
        custom = {"OMP_PROC_BIND": "spread", "OMP_NUM_THREADS": "4", "FLM_GEMMA4E_THREADS": "3",
                  "GOMP_SPINCOUNT": "7"}
        with (patch.dict(os.environ, custom),
              voice.VoiceSession() as session,
              patch.object(voice.subprocess, "run") as listing,
              patch.object(voice.subprocess, "Popen", side_effect=lambda *_, **__: self.process()) as launch):
            listing.return_value.stdout = f"- {voice.CHAT}\n- {voice.ASR}\n- {voice.TTS}\n".encode()
            session.start()
            child_env = launch.call_args.kwargs["env"]
            for key, value in custom.items():
                self.assertEqual(child_env[key], value)

    def test_partial_launch_leaves_no_process(self):
        first = self.process()
        with (voice.VoiceSession() as session,
              patch.object(voice.subprocess, "run") as listing,
              patch.object(voice.subprocess, "Popen", side_effect=[first, OSError("memory")])):
            listing.return_value.stdout = " ".join(TAGS).encode()
            with self.assertRaisesRegex(voice.VoiceError, "installation"):
                session.start()
            first.kill.assert_called_once()
            first.wait.assert_called_once()
            self.assertFalse(session.servers)

    def launch(self, session):
        """Start a session with fake processes and return the launch commands."""
        with (patch.object(voice.subprocess, "run") as listing,
              patch.object(voice.subprocess, "Popen", side_effect=lambda *_, **__: self.process()) as launch,
              patch.object(voice.VoiceSession, "load", staticmethod(
                  lambda servers, loading: loading.set_result(None)))):
            listing.return_value.stdout = " ".join(TAGS).encode()
            session.start()
        self.environments = [call.kwargs["env"] for call in launch.call_args_list]
        return [call.args[0] for call in launch.call_args_list]

    def test_fallback_uses_one_process_without_a_warm_up(self):
        with voice.VoiceSession() as session:
            session.together = True
            with patch.dict(os.environ, {}, clear=True):
                (command,) = self.launch(session)
            self.assertNotIn("GOMP_SPINCOUNT", self.environments[0])
            for value in (*TAGS, "--asr", "--tts"):
                self.assertIn(value, command)
            (server,) = set(session.servers.values())
            self.assertEqual(set(session.servers), set(TAGS))
            server.ready = True
            loading = Future()
            with patch.object(server, "request") as request:
                threading.Thread(target=session.load, args=(session.servers, loading)).start()
                self.assertIsNone(loading.result(timeout=5))
            request.assert_not_called()
        server.process.kill.assert_called_once()
        server.process.wait.assert_called_once()

    def test_a_separate_process_that_dies_makes_the_next_hold_use_one(self):
        with voice.VoiceSession() as session:
            self.assertEqual(len(self.launch(session)), 3)
            session.servers[voice.CHAT].process.poll.return_value = 1
            self.assertEqual(len(self.launch(session)), 1)
            # Later holds in this conversation keep the layout that works.
            session.close()
            self.assertEqual(len(self.launch(session)), 1)

    def test_a_reset_alone_keeps_separate_processes(self):
        with voice.VoiceSession() as session:
            self.launch(session)
            session.close()
            self.assertEqual(len(self.launch(session)), 3)

    def test_prefetch_is_optional_and_ends_with_the_session(self):
        with patch.object(voice.subprocess, "Popen", side_effect=lambda *_, **__: self.process()) as launch:
            self.assertEqual(prefetch({"NPU_PREFETCH": "0"}), [])
            launch.assert_not_called()
            self.assertEqual(len(prefetch({"FLM_MODEL_PATH": "/weights"})), 2)
            gemma, speech = [[str(arg) for arg in call.args[0]] for call in launch.call_args_list]
            self.assertEqual(gemma[1:], ["gemma", "/weights/models/Gemma4-E4B-IT-NPU2"])
            self.assertEqual([Path(name).name for name in speech[-2:]], ["npu_q41.q4nx", "model.q4nx"])
            # A missing Gemma helper leaves the other one, and nothing at all is fine too.
            launch.side_effect = [FileNotFoundError, self.process()]
            self.assertEqual(len(prefetch({})), 1)
            launch.side_effect = OSError
            self.assertEqual(prefetch({}), [])
        helpers = voice.prefetch.return_value = [self.process(), self.process()]
        with voice.VoiceSession() as session:
            self.launch(session)
        for helper in helpers:
            helper.kill.assert_called_once()
            helper.wait.assert_called_once()

    def test_each_request_reaches_only_its_own_process(self):
        for tag, server in self.session.servers.items():
            server.request = Mock(side_effect=lambda *_, tag=tag, **__: contextlib.nullcontext(tag))
        for path, tag in voice.ROUTES.items():
            with self.session.request(path, b"private") as reached:
                self.assertEqual(reached, tag)

    def test_loading_speaks_one_frame_without_private_text(self):
        server = self.session.servers[voice.TTS]
        with patch.object(server, "request", self.request):
            self.load()
            self.assertIsNone(self.session.loading.result(timeout=5))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(json.loads(self.calls[0][1]), {
            "model": voice.TTS, "voice": "ryan", "language": "auto", "stream_format": "sse",
            "input": "Hi.", "max_new_tokens": 1,
        })
        self.assertFalse(self.session.pending or self.session.history)

    def test_nothing_uses_the_npu_before_every_model_has_loaded(self):
        for slow in TAGS:
            with self.subTest(slow=slow):
                self.serve()
                self.calls.clear()
                loading = self.session.servers[slow]
                loading.ready = False

                @contextlib.contextmanager
                def request(path, *rest, **_):
                    self.calls.append(path)
                    if path != "models":
                        self.assertTrue(all(server.ready for server in self.session.servers.values()))
                    with (contextlib.nullcontext(io.BytesIO(b"{}")) if path == "models"
                          else self.request(path, *rest)) as response:
                        yield response

                for server in self.session.servers.values():
                    server.request = request
                with patch.object(voice, "owns_listener", side_effect=[False, False, True]):
                    self.load()
                    self.session.turn(self.audio, Mock(), Mock(), Mock())
                sent = [call for call in self.calls if isinstance(call, str)]
                self.assertEqual(sent, ["models", "audio/speech", *voice.ROUTES])

    def test_a_model_that_fails_to_load_stops_the_turn_before_any_request(self):
        for tag in TAGS:
            with self.subTest(tag=tag):
                self.serve()
                failed = self.session.servers[tag]
                failed.ready = False
                failed.process.poll.return_value = 1
                with patch.object(voice.Server, "request") as request:
                    self.load()
                    with self.assertRaisesRegex(voice.VoiceError, "failed to start"):
                        self.session.turn(self.audio, Mock(), Mock(), Mock())
                request.assert_not_called()
                self.assertTrue(self.session.together)
                self.assertFalse(self.session.servers)

    def test_no_question_is_sent_before_loading_ends(self):
        self.session.loading = Future()
        threading.Timer(.05, lambda: (self.calls.append("loaded"), self.session.loading.set_result(None))).start()
        self.assertEqual(self.turn(), ["starting", "transcribing", "thinking", "speaking"])
        self.assertEqual(self.calls[0], "loaded")
        self.assertEqual(len(self.calls), 4)

    def test_loading_without_a_finished_frame_ends_the_question(self):
        """A frame that may still be running on the NPU must never let a question through."""
        def connection(**behavior):
            conn = MagicMock()
            response = conn.getresponse.return_value.__enter__.return_value
            response.status = behavior.pop("status", 200)
            response.__iter__ = lambda _: iter(behavior.pop("lines", ()))
            conn.getresponse.side_effect = behavior.pop("error", None)
            return conn

        audio = b"data: " + json.dumps(delta(b"\1\2")).encode() + b"\n"
        cases = {
            "timeout": dict(error=TimeoutError()), "reset": dict(error=ConnectionResetError()),
            "end of stream": dict(lines=[audio]), "empty": dict(lines=[]),
            "error event": dict(lines=[b'data: {"type": "error"}\n']), "refused": dict(status=503),
        }
        for name, behavior in cases.items():
            with (self.subTest(name), patch.object(voice, "owns_listener", return_value=True),
                  patch.object(voice.http.client, "HTTPConnection", return_value=connection(**behavior)) as client):
                self.serve()
                self.session.together = False
                children = [server.process for server in self.session.servers.values()]
                self.load()
                with self.assertRaises(voice.VoiceError):
                    self.session.turn(self.audio, Mock(), Mock(), Mock())
                self.assertEqual([call.args[1] for call in client.return_value.request.call_args_list],
                                 ["/v1/audio/speech"])
                self.assert_reaped(children)
                self.assertTrue(self.session.together)

    def test_start_replaces_processes_that_failed_to_load(self):
        with voice.VoiceSession() as session:
            self.launch(session)
            children = [server.process for server in session.servers.values()]
            session.loading = Future()
            session.loading.set_exception(TimeoutError())
            self.assertEqual(len(self.launch(session)), 1)
            for child in children:
                child.kill.assert_called_once()
                child.wait.assert_called_once()

    def test_next_question_waits_until_an_interrupted_request_ends(self):
        for path, tag in voice.ROUTES.items():
            with self.subTest(path=path):
                sent = []

                @contextlib.contextmanager
                def request(route, body, content_type="application/json", expect=200):
                    sent.append((route, body))
                    if [item[0] for item in sent].count(path) == 1 and route == path:
                        raise voice.Interrupted
                    self.assertEqual(expect, 400 if body == b"{}" else 200)
                    with self.request(route, body, content_type) as response:
                        yield response

                for server in self.session.servers.values():
                    server.request = request
                with self.assertRaises(voice.Interrupted):
                    self.session.turn(self.audio, Mock(), Mock(), Mock())
                before = len(sent)
                self.session.turn(self.audio, Mock(), Mock(), Mock())
                self.assertEqual(sent[before], (path, b"{}"))
                self.assertEqual([route for route, _ in sent[before + 1:]], list(voice.ROUTES))
                # Nothing is left to wait for after a complete turn.
                before = len(sent)
                self.session.turn(self.audio, Mock(), Mock(), Mock())
                self.assertEqual(sent[before][0], "audio/transcriptions")
                self.assertNotEqual(sent[before][1], b"{}")

    def test_server_failure_switches_to_one_process_but_silence_does_not(self):
        for problem, together in ((voice.ServerError("busy"), True), (TimeoutError(), True),
                                  (voice.VoiceError("No speech recognized"), False)):
            with self.subTest(problem=problem), voice.VoiceSession() as session:
                self.launch(session)
                with patch.object(session, "transcribe", side_effect=problem):
                    with self.assertRaises(voice.VoiceError):
                        session.turn(self.audio, Mock(), Mock(), Mock())
                self.assertEqual(len(self.launch(session)), 1 if together else 3)

    def test_only_a_rejected_empty_request_proves_that_the_npu_is_free(self):
        for path, tag in voice.ROUTES.items():
            for status, owner in ((200, True), (429, True), (500, True), (503, True), (TimeoutError(), True),
                                  (400, False), (400, True)):
                free = status == 400 and owner
                with (self.subTest(path=path, status=status, owner=owner),
                      patch.object(voice, "owns_listener", return_value=owner),
                      patch.object(voice.http.client, "HTTPConnection") as client):
                    self.serve()
                    self.session.together = False
                    children = [server.process for server in self.session.servers.values()]
                    self.session.unfinished = path
                    conn = client.return_value
                    if isinstance(status, Exception):
                        conn.getresponse.side_effect = status
                    else:
                        conn.getresponse.return_value.__enter__.return_value.status = status
                    with patch.object(self.session, "transcribe", side_effect=voice.Interrupted) as transcribe:
                        with self.assertRaises(voice.Interrupted if free else voice.VoiceError):
                            self.session.turn(self.audio, Mock(), Mock(), Mock())
                    self.assertEqual(transcribe.called, free)
                    self.assertEqual([call.args[2] for call in conn.request.call_args_list], [b"{}"] if owner else [])
                    if free:
                        self.assertIsNone(self.session.unfinished)
                        self.assertTrue(self.session.servers)
                    else:
                        self.assert_reaped(children)
                        self.assertTrue(self.session.together)

    def test_an_interrupted_wait_for_the_npu_is_repeated(self):
        self.session.unfinished = "audio/speech"
        for server in self.session.servers.values():
            server.request = Mock(side_effect=voice.Interrupted)
        for _ in range(2):
            with self.assertRaises(voice.Interrupted):
                self.session.turn(self.audio, Mock(), Mock(), Mock())
            self.assertEqual(self.session.unfinished, "audio/speech")
        self.assertEqual(self.session.servers[voice.TTS].request.call_count, 2)
        self.session.servers[voice.ASR].request.assert_not_called()

    def test_teardown_finishes_when_a_new_hold_interrupts_any_step(self):
        for step in range(8):
            with self.subTest(step=step):
                self.serve()
                self.session.together = False
                helper = self.process()
                self.session.prefetching = [helper]
                children = [server.process for server in self.session.servers.values()] + [helper]
                calls = []

                def interrupted_once(action):
                    def run(*_, **__):
                        calls.append(action)
                        if len(calls) == step + 1:
                            raise voice.Interrupted
                        if action:
                            action()
                    return run

                for child in children:
                    child.kill.side_effect = interrupted_once(child.kill.side_effect)
                    child.wait.side_effect = interrupted_once(None)
                with (patch.object(self.session.servers[voice.ASR], "request", side_effect=TimeoutError),
                      self.assertRaises(voice.Interrupted)):
                    self.session.turn(self.audio, Mock(), Mock(), Mock())
                self.assert_reaped(children)
                self.assertFalse(self.session.broken or self.session.unfinished or self.session.prefetching)
                self.assertTrue(self.session.together)
                self.assertEqual(len(self.launch(self.session)), 1)
                self.session.close()

    def test_start_reaps_processes_that_a_failed_turn_left_behind(self):
        """Even if an interrupt lands outside the part of close() that retries."""
        children = [server.process for server in self.session.servers.values()]
        with (patch.object(self.session.servers[voice.ASR], "request", side_effect=TimeoutError),
              patch.object(self.session, "close", side_effect=voice.Interrupted),
              self.assertRaises(voice.Interrupted)):
            self.session.turn(self.audio, Mock(), Mock(), Mock())
        self.assertTrue(self.session.servers)
        self.assertFalse(self.session.usable())
        self.assertEqual(len(self.launch(self.session)), 1)
        for child in children:
            child.kill.assert_called_once()
            child.wait.assert_called_once()

    def test_new_hold_interrupts_a_question_that_waits_for_loading(self):
        self.session.loading = Future()

        def interrupt(*_):
            raise voice.Interrupted

        self.addCleanup(signal.signal, signal.SIGUSR1, signal.signal(signal.SIGUSR1, interrupt))
        threading.Timer(.05, os.kill, (os.getpid(), signal.SIGUSR1)).start()
        began = time.monotonic()
        with self.assertRaises(voice.Interrupted):
            self.turn()
        self.assertLess(time.monotonic() - began, 1)
        self.assertTrue(self.session.servers)
        self.assertFalse(self.calls)
        # The next question must still wait for the unfinished load.
        threading.Timer(.05, self.session.loading.set_result, (None,)).start()
        began = time.monotonic()
        self.turn()
        self.assertGreater(time.monotonic() - began, .04)

    def test_loading_checks_the_listener_before_sending(self):
        with (patch.object(voice.http.client, "HTTPConnection") as client,
              patch.object(voice, "owns_listener", return_value=False)):
            self.load()
            self.assertIsInstance(self.session.loading.exception(timeout=5), voice.ServerError)
            client.return_value.request.assert_not_called()

    def test_a_late_loading_thread_cannot_touch_the_next_start(self):
        """It may outlive close(), which waits for it only for a limited time."""
        old = self.session.servers
        release = threading.Event()
        self.addCleanup(release.set)
        for server in old.values():
            server.wait_ready = lambda: release.wait(5)
            server.request = Mock(side_effect=voice.ServerError("gone"))
        thread = self.load()
        stale = self.session.loading
        with patch.object(voice.futures, "wait") as wait:  # As if its timeout had passed.
            self.session.close()
        wait.assert_called_once_with([stale], timeout=5)
        self.assertTrue(thread.is_alive())

        self.serve()
        self.session.loading = Future()
        for server in self.session.servers.values():
            server.ready = False
            server.request = Mock()
        release.set()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertFalse(self.session.loading.done())
        for server in self.session.servers.values():
            server.request.assert_not_called()
        self.assertIsInstance(stale.exception(timeout=0), voice.ServerError)
        old[voice.TTS].request.assert_called_once()
        self.session.loading.set_result(None)

    def test_reset_ends_the_loading_thread(self):
        self.session.servers[voice.TTS].ready = False
        with patch.object(voice, "owns_listener", return_value=False):
            thread = self.load()
            self.session.close()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertFalse(self.session.servers)
