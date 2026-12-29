"""One local FastFlowLM process per push-to-talk conversation."""

import base64
import contextlib
import http.client
import io
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
import wave


FLM = Path.home() / ".local/bin/flm"
HOST = "127.0.0.1"
ASR = "cohere-transcribe2:nano"
CHAT = "gemma4-it:e4b"
TTS = "qwen3-tts:1.7b-customvoice"
PROMPT = (
    "Reply in the language of the latest question. Use one short spoken sentence, "
    "without markdown, lists or extra remarks."
)
MAX_TURNS = 4
START_TIMEOUT = 90
MAX_SPEECH_SECONDS = 60


class VoiceError(Exception):
    """A message safe to show on the desktop."""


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
            raise VoiceError("The voice reply ended unexpectedly")
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[5:])
        if event["type"] == "speech.audio.done":
            if (not size or event["format"] != "pcm" or event["sample_rate"] != 24000
                    or event["capped"] or not event["ended"]):
                raise VoiceError("Incomplete voice reply · try a shorter question")
            return
        if event["type"] != "speech.audio.delta":
            raise VoiceError("Local speech generation failed")
        chunk = base64.b64decode(event["audio"], validate=True)
        size += len(chunk)
        if not chunk or len(chunk) % 2 or size > MAX_SPEECH_SECONDS * 48000:
            raise VoiceError("Invalid or overly long voice reply")
        play(chunk)


class VoiceSession:
    def __init__(self):
        self.server = None
        self.history = []
        self.pending = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        self.history.clear()

    def close(self):
        self.pending = None
        if self.server is not None:
            # A hard reset also releases the models and their conversation state.
            if self.server.poll() is None:
                self.server.kill()
            self.server.wait()
            self.server = None

    def start(self):
        """Overlap loading with the first deliberate microphone capture."""
        if self.server is not None and self.server.poll() is None:
            return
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
            with socket.socket() as sock:
                sock.bind((HOST, 0))
                self.port = sock.getsockname()[1]
            self.deadline = time.monotonic() + START_TIMEOUT
            self.ready = False
            self.server = subprocess.Popen(
                ["/usr/bin/setpriv", "--pdeathsig", "KILL", FLM, "serve", CHAT,
                 "--asr", ASR, "--tts", TTS, "--backend", "flm",
                 "--host", HOST, "--port", str(self.port), "--cors", "0",
                 "--ctx-len", "8192", "--prefix-slots", "0", "--socket", "2", "--q-len", "2"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env=env, start_new_session=True,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            raise VoiceError("Check the local FastFlowLM installation") from exc

    @contextlib.contextmanager
    def request(self, path, body=None, content_type="application/json", timeout=90):
        with contextlib.closing(http.client.HTTPConnection(HOST, self.port, timeout=timeout)) as conn:
            conn.connect()
            if self.server.poll() is not None or not owns_listener(self.server.pid, self.port):
                raise VoiceError("Lost the local voice server")
            conn.request("GET" if body is None else "POST", "/v1/" + path, body,
                         {"Content-Type": content_type})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise VoiceError("Local voice request failed · try a shorter question")
                yield response

    def wait_ready(self):
        # FLM binds before loading the three models and accepting HTTP requests.
        while self.server.poll() is None:
            # The first capture can be silent or cancelled. A later hold may
            # arrive after this deadline with the server already fully loaded.
            if owns_listener(self.server.pid, self.port):
                with self.request("models", timeout=max(1, self.deadline - time.monotonic())) as response:
                    response.read()
                self.ready = True
                return
            if time.monotonic() >= self.deadline:
                break
            time.sleep(0.05)
        raise VoiceError("Local voice models failed to start · check the NPU")

    def transcribe(self, audio):
        with self.request("audio/transcriptions", *recording(audio)) as response:
            text = json.load(response)["text"]
        if not isinstance(text, str) or not text.strip():
            raise VoiceError("No speech recognized · please try again")
        return " ".join(text.split())

    def turn(self, audio, stage, play):
        """Stream mono 24 kHz s16le to play. The caller commits after playback drains."""
        self.pending = None
        try:
            # The UI starts before capture with interrupts disabled. Never
            # replace a process that died mid-capture under an active signal.
            if self.server is None:
                self.start()
            if not self.ready:
                stage("starting")
                self.wait_ready()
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
            speech = {"model": TTS, "input": answer, "voice": "ryan",
                      "language": "auto", "stream_format": "sse"}
            with self.request("audio/speech", json.dumps(speech).encode()) as response:
                stage("speaking")
                read_speech(response, play)
            self.pending = [user, {"role": "assistant", "content": answer}]
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, IndexError) as exc:
            self.close()
            raise VoiceError("Local voice chat failed · check FastFlowLM and audio output") from exc
        except Interrupted:
            # FLM cancels queued and active work on HTTP disconnect. The next
            # request carries only turns the player drained, even after a cut-off.
            self.pending = None
            raise
        except BaseException:
            self.close()
            raise

    def commit(self):
        if self.pending:
            self.history = (self.history + self.pending)[-2 * MAX_TURNS:]
            self.pending = None
