"""Local FastFlowLM processes for one push-to-talk conversation."""

import base64
from concurrent import futures
import contextlib
import http.client
import io
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import threading
import time
import wave


FLM = Path.home() / ".local/bin/flm"
HOST = "127.0.0.1"
ASR = "cohere-transcribe2:nano"
CHAT = "gemma4-it:e4b"
TTS = "qwen3-tts:1.7b-customvoice"
GEMMA = [CHAT, "--ctx-len", "8192", "--prefix-slots", "0"]
# One process per model, because they load side by side. The NPU can hang for a
# minute if one process uses it while another is loading or using it. So nothing is
# sent before all three have loaded, and then each request must be known to have
# left the NPU before the next one. Whenever that is unknown, all three are killed.
SEPARATE = {(ASR,): ["--asr", ASR], (CHAT,): GEMMA, (TTS,): [TTS]}
# The fallback after a separate process dies or fails a request.
TOGETHER = {(ASR, CHAT, TTS): [*GEMMA, "--asr", ASR, "--tts", TTS]}
ROUTES = {"audio/transcriptions": ASR, "chat/completions": CHAT, "audio/speech": TTS}
SPEECH = {"model": TTS, "voice": "ryan", "language": "auto", "stream_format": "sse"}
PREFETCH = Path.home() / ".local/opt/fastflowlm/npu-prefetch"
PROMPT = (
    "Reply in the language of the latest question. Use one short spoken sentence, "
    "without markdown, lists or extra remarks."
)
MAX_TURNS = 4
START_TIMEOUT = 90
MAX_SPEECH_SECONDS = 60


class VoiceError(Exception):
    """A message safe to show on the desktop."""


class ServerError(VoiceError):
    """A FastFlowLM process died, stalled or refused a request."""


class Interrupted(BaseException):
    """A new voice gesture cancelled the current request."""


def owns_listener(pid, port):
    # Check the listener *after* connecting, before writing any private data.
    address = f"0100007F:{port:04X}"
    with open("/proc/net/tcp") as table:
        for row in table:
            fields = row.split()
            if fields[1] == address and fields[3] == "0A":
                target = f"socket:[{fields[9]}]"
                for fd in Path(f"/proc/{pid}/fd").iterdir():
                    try:
                        if os.readlink(fd) == target:
                            return True
                    except FileNotFoundError:
                        continue
    return False


def recording(audio):
    wav = io.BytesIO()
    with wave.open(wav, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "uncompressed"))
        output.writeframes(audio)
    boundary = secrets.token_hex(16)
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{ASR}\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
        'Content-Type: audio/wav\r\n\r\n'
    ).encode() + wav.getvalue() + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def read_speech(response, play):
    """Validate FastFlowLM's streaming PCM contract before accepting a turn."""
    if response.headers.get_content_type() != "text/event-stream":
        raise VoiceError("Check the local FastFlowLM speech version")
    size = 0
    while True:
        line = response.readline(512 * 1024)
        if not line or not line.endswith(b"\n"):
            raise ServerError("The voice reply ended unexpectedly")
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[5:])
        if event["type"] == "speech.audio.done":
            if (not size or event["format"] != "pcm" or event["sample_rate"] != 24000
                    or event["capped"] or not event["ended"]):
                raise VoiceError("Incomplete voice reply · try a shorter question")
            return
        if event["type"] != "speech.audio.delta":
            raise ServerError("Local speech generation failed")
        chunk = base64.b64decode(event["audio"], validate=True)
        size += len(chunk)
        if not chunk or len(chunk) % 2 or size > MAX_SPEECH_SECONDS * 48000:
            raise VoiceError("Invalid or overly long voice reply")
        play(chunk)


def prefetch(env):
    """Read weights into the page cache ahead of FLM (opt out: NPU_PREFETCH=0)."""
    if env.get("NPU_PREFETCH", "1") == "0":
        return []
    models = Path(env.get("FLM_MODEL_PATH") or Path.home() / ".local/share/fastflowlm") / "models"
    speech = models / "Qwen3-TTS-12Hz-1.7B-CustomVoice-NPU2"
    helpers = []
    for command in (
        [PREFETCH, "gemma", models / "Gemma4-E4B-IT-NPU2"],
        ["/usr/bin/setpriv", "--pdeathsig", "KILL", "/usr/bin/nice", "/usr/bin/cat",
         speech / "npu_q41.q4nx", speech / "model.q4nx"],
    ):
        # The Gemma helper is optional. FLM reads whatever these have not.
        with contextlib.suppress(OSError):
            helpers.append(subprocess.Popen(
                command, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ))
    return helpers


class Server:
    """A private FLM process on its own loopback port."""

    def __init__(self, arguments, port, env):
        self.port = port
        self.deadline = time.monotonic() + START_TIMEOUT
        self.ready = False
        self.process = subprocess.Popen(
            ["/usr/bin/setpriv", "--pdeathsig", "KILL", FLM, "serve", *arguments,
             "--backend", "flm", "--host", HOST, "--port", str(port), "--cors", "0",
             "--socket", "2", "--q-len", "2"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env=env, start_new_session=True,
        )

    def kill(self):
        if self.process.poll() is None:
            self.process.kill()

    @contextlib.contextmanager
    def request(self, path, body=None, content_type="application/json", timeout=90, expect=200):
        with contextlib.closing(http.client.HTTPConnection(HOST, self.port, timeout=timeout)) as conn:
            conn.connect()
            if self.process.poll() is not None or not owns_listener(self.process.pid, self.port):
                raise ServerError("Lost the local voice server")
            conn.request("GET" if body is None else "POST", "/v1/" + path, body,
                         {"Content-Type": content_type})
            with conn.getresponse() as response:
                if response.status != expect:
                    raise ServerError("Local voice request failed · try a shorter question")
                yield response

    def wait_ready(self):
        # FLM binds before loading its model and accepting HTTP requests.
        while not self.ready:
            if self.process.poll() is not None:
                raise ServerError("Local voice models failed to start · check the NPU")
            # The first capture can be silent or cancelled. A later hold may
            # arrive after this deadline with the server already fully loaded.
            if owns_listener(self.process.pid, self.port):
                with self.request("models", timeout=max(1, self.deadline - time.monotonic())) as response:
                    response.read()
                self.ready = True
            elif time.monotonic() >= self.deadline:
                raise ServerError("Local voice models failed to start · check the NPU")
            else:
                time.sleep(0.05)


class VoiceSession:
    def __init__(self):
        self.servers = {}
        self.together = False
        self.prefetching = []
        self.loading = None
        self.unfinished = None
        self.broken = False
        self.history = []
        self.pending = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.history.clear()
        self.close()

    def close(self):
        """Kill and reap every process, even if a new hold interrupts this."""
        self.broken = True
        self.pending = None
        interruption = None
        while self.broken:
            try:
                servers = set(self.servers.values())
                # A hard reset also releases the models and their conversation state.
                for server in servers:
                    server.kill()
                for server in servers:
                    server.process.wait()
                for helper in self.prefetching:
                    helper.kill()
                    helper.wait()
                self.prefetching = []
                if self.loading is not None:
                    futures.wait([self.loading], timeout=5)
                    self.loading = None
                self.unfinished = None
                self.servers = {}
                self.broken = False
            except Interrupted as exc:
                interruption = exc
        if interruption is not None:
            raise interruption

    def usable(self):
        """Whether the current processes can take another question."""
        return (bool(self.servers) and not self.broken
                and all(server.process.poll() is None for server in self.servers.values())
                and not (self.loading.done() and self.loading.exception()))

    def start(self):
        """Overlap loading with the first deliberate microphone capture."""
        if self.usable():
            return
        # A process that died by itself may have lacked an NPU context.
        self.together = self.together or bool(self.servers)
        self.close()
        env = dict(os.environ, FLM_LOG_CONTENT="0", FLM_LOG_RAW_OUTPUT="0", FLM_DISABLE_UPDATE_CHECK="1")
        # The launcher pins the main thread to one core by default. Gemma's
        # std::thread prefill pool inherits that mask, unlike OpenMP workers.
        env.setdefault("OMP_PROC_BIND", "false")
        env.setdefault("COHERE_ASR_THREADS", "16")
        env.setdefault("COHERE_ASR_DECODE_BATCH", "8")
        env.setdefault("OMP_NUM_THREADS", str(min(10, len(os.sched_getaffinity(0)))))
        env.setdefault("FLM_GEMMA4E_THREADS", env["OMP_NUM_THREADS"])
        try:
            # 'serve' can fetch missing weights. Only use locally installed tags.
            result = subprocess.run(
                [FLM, "list", "--filter", "installed", "--quiet"], env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=10, check=True,
            )
            tags = result.stdout.decode().split()
            for tag in (ASR, CHAT, TTS):
                if tag not in tags:
                    raise VoiceError(f"Install the local model {tag} for voice chat")
            layout = TOGETHER if self.together else SEPARATE
            if layout is SEPARATE:
                # FLM's launcher makes idle OpenMP threads spin ten times longer than
                # libgomp's default. Here they would compete with the next process.
                env.setdefault("GOMP_SPINCOUNT", "300000")
            # Hold every probe open until all ports are known to be distinct.
            with contextlib.ExitStack() as probes:
                ports = []
                for _ in layout:
                    sock = probes.enter_context(socket.socket())
                    sock.bind((HOST, 0))
                    ports.append(sock.getsockname()[1])
            self.broken = True
            for (tags, arguments), port in zip(layout.items(), ports):
                server = Server(arguments, port, env)
                self.servers.update(dict.fromkeys(tags, server))
            self.prefetching = prefetch(env)
            loading = futures.Future()
            threading.Thread(target=self.load, args=(self.servers, loading), daemon=True).start()
            self.loading = loading
            self.broken = False
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            self.close()
            raise VoiceError("Check the local FastFlowLM installation") from exc
        except BaseException:
            self.close()
            raise

    @staticmethod
    def load(servers, loading):
        """Wait for every model, then for the voice: FLM loads most of it on first use.

        One discarded frame triggers that. It costs the first question no time,
        because the reply needs that load anyway. Any failure ends the question.
        """
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
        one_frame = json.dumps(dict(SPEECH, input="Hi.", max_new_tokens=1)).encode()
        try:
            for server in servers.values():
                server.wait_ready()
            if len(set(servers.values())) > 1:
                with servers[TTS].request("audio/speech", one_frame) as response:
                    if not any(b'"speech.audio.done"' in line for line in response):
                        raise ServerError("Local voice models failed to start · check the NPU")
        except BaseException as exc:
            loading.set_exception(exc)
        else:
            loading.set_result(None)

    @contextlib.contextmanager
    def request(self, path, body, content_type="application/json", expect=200):
        """Send to the one process that needs this data."""
        self.unfinished = path
        with self.servers[ROUTES[path]].request(path, body, content_type, expect=expect) as response:
            yield response
        self.unfinished = None

    def settle(self):
        """Wait until an interrupted request has left the NPU.

        FLM stops soon after the disconnect, not at once. Its queue is first in,
        first out, and it rejects an empty request with 400 only when that request's
        turn comes. Any other outcome proves nothing, so it fails the question.
        """
        if self.unfinished:
            with self.request(self.unfinished, b"{}", expect=400):
                pass

    def transcribe(self, audio):
        with self.request("audio/transcriptions", *recording(audio)) as response:
            text = json.load(response)["text"]
        if not isinstance(text, str) or not text.strip():
            raise VoiceError("No speech recognized · please try again")
        return " ".join(text.split())

    def turn(self, audio, stage, expect, play):
        """Pass the answer to expect, then stream its speech to play as mono 24 kHz s16le.

        The caller commits after playback drains.
        """
        # The UI starts before capture with interrupts disabled. Never
        # replace a process that died mid-capture under an active signal.
        if self.broken or not self.servers:
            self.start()
        self.pending = None
        # Until this turn ends in a known state, the next start() must reset.
        self.broken = True
        try:
            if not self.loading.done():
                stage("starting")
            self.loading.result()
            self.settle()
            stage("transcribing")
            question = self.transcribe(audio)
            stage("thinking")
            user = {"role": "user", "content": question}
            messages = [{"role": "system", "content": PROMPT}, *self.history, user]
            chat = {"model": CHAT, "messages": messages, "temperature": 0.2,
                    "think": False, "max_tokens": 96}
            with self.request("chat/completions", json.dumps(chat).encode()) as response:
                choice = json.load(response)["choices"][0]
            answer = choice["message"]["content"]
            if choice["finish_reason"] != "stop" or not isinstance(answer, str) or not answer.strip():
                raise VoiceError("Gemma could not finish · try a shorter question")
            speech = json.dumps(dict(SPEECH, input=answer)).encode()
            expect(answer)
            with self.request("audio/speech", speech) as response:
                stage("speaking")
                read_speech(response, play)
            self.pending = [user, {"role": "assistant", "content": answer}]
            self.broken = False
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, IndexError) as exc:
            self.together = True
            self.close()
            raise VoiceError("Local voice chat failed · check FastFlowLM and audio output") from exc
        except Interrupted:
            # FLM cancels queued and active work on HTTP disconnect. The next
            # request carries only turns the player drained, even after a cut-off.
            self.pending = None
            self.broken = False
            raise
        except BaseException as exc:
            self.together = self.together or isinstance(exc, ServerError)
            self.close()
            raise

    def commit(self):
        if self.pending:
            self.history = (self.history + self.pending)[-2 * MAX_TURNS:]
            self.pending = None
