"""Push-to-talk worker. Only the dispatcher can request a new recording."""

import os
import resource
import select
import signal
import subprocess
import time

from gi.repository import Gio, GLib

from dictation import DictationError, capture_audio, has_audio_activity, stop_process
from voice_backend import Interrupted, VoiceError, VoiceSession


CONTROL = 0
IDLE_SECONDS = 120
PLAYER = [
    "/usr/bin/pacat", "--playback", "--raw", "--format=s16le", "--rate=24000",
    "--channels=1", "--latency-msec=80", "--client-name=Copilot Voice",
    "--stream-name=Gemma reply",
]
BYTES_PER_SECOND = 48000
# Start with two of FLM's 0.32 s chunks in hand when speech arrives comfortably
# faster than it plays. Otherwise hold four, and what playback would gain on slower
# speech by the end of the reply, but do not wait for that beyond MAX_WAIT.
# The second chunk follows the first quickly even when later ones are slow, so speed
# counts from the request, less the time FLM needs to begin. These values come from
# replaying recorded chunk timings of idle and heavily loaded computers.
MIN_RESERVE = 0.64
SLOW_RESERVE = 1.28
COMFORTABLE_SPEED = 1.15
SPEECH_SETUP = 0.25
# A longer wait for the first chunk is FLM still preparing its voice, not slow speech.
MAX_FIRST_WAIT = 0.75
MAX_WAIT = 4
# Speech per byte of UTF-8 text. It holds roughly for both alphabets and Chinese.
SECONDS_PER_BYTE = 0.09
MESSAGES = {
    "starting": "Loading local voice models",
    "transcribing": "Transcribing your question",
    "thinking": "Gemma is thinking",
    "speaking": "Gemma is speaking · Alt + tap Copilot to stop",
}


class Status:
    """Replace one transient Cinnamon notification throughout a conversation."""

    def __init__(self):
        self.identifier = 0

    def __call__(self, message, timeout=12000):
        try:
            bus = Gio.bus_get_sync(Gio.BusType.SESSION)
            hints = {key: GLib.Variant("b", True) for key in ("transient", "suppress-sound")}
            result = bus.call_sync(
                "org.freedesktop.Notifications", "/org/freedesktop/Notifications",
                "org.freedesktop.Notifications", "Notify",
                GLib.Variant("(susssasa{sv}i)", (
                    "Copilot Voice", self.identifier, "audio-input-microphone",
                    message, "", [], hints, timeout,
                )), GLib.VariantType.new("(u)"), Gio.DBusCallFlags.NO_AUTO_START, 400, None,
            )
            self.identifier = result.unpack()[0]
        except GLib.Error:
            pass


answering = False


def interrupt(*_):
    # A byte on the control pipe is authoritative. A delayed signal for the
    # current recording must not cancel its answer after the byte was read.
    if answering and select.select([CONTROL], [], [], 0)[0]:
        raise Interrupted


def reserve(held, elapsed, length):
    """Seconds of a reply to hold, given how much has arrived and how long after the request."""
    speed = held / max(0.01, elapsed - SPEECH_SETUP)
    if speed >= COMFORTABLE_SPEED or elapsed > MAX_WAIT:
        return MIN_RESERVE
    return SLOW_RESERVE + length * max(0, 1 - speed)


class Playout:
    """Play a reply through pacat, holding back enough speech to ride out late chunks."""

    def __init__(self):
        self.player = None
        self.playing = False
        self.held = bytearray()

    def expect(self, text):
        """Prepare to play this text. Call it when requesting the speech."""
        self.length = len(text.encode()) * SECONDS_PER_BYTE
        self.asked = time.monotonic()
        # pacat connects to the sound server while the reserve fills.
        try:
            self.player = subprocess.Popen(
                PLAYER, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, bufsize=0,
            )
        except OSError:
            # turn() would take an OSError for a model server failure.
            raise VoiceError("Check the default output in Sound Settings") from None

    def feed(self, chunk):
        if self.playing:
            self.write(chunk)
            return
        now = time.monotonic()
        if not self.held:
            self.asked = max(self.asked, now - MAX_FIRST_WAIT)
        self.held += chunk
        held = len(self.held) / BYTES_PER_SECOND
        if held >= reserve(held, now - self.asked, self.length):
            self.start()

    def start(self):
        self.playing = True
        held, self.held = self.held, bytearray()
        self.write(held)

    def write(self, chunk):
        # A full pipe blocks here. FLM keeps generating: the kernel buffers its stream.
        remaining = memoryview(chunk)
        try:
            while remaining:
                remaining = remaining[os.write(self.player.stdin.fileno(), remaining):]
        except BrokenPipeError:
            raise VoiceError("Check the default output in Sound Settings") from None

    def drain(self):
        """Play out the reply, including one shorter than the reserve."""
        if not self.playing:
            if not self.held:
                raise VoiceError("Gemma returned no audio")
            self.start()
        self.player.stdin.close()
        if self.player.wait(timeout=90):
            raise VoiceError("Check the default output in Sound Settings")

    def close(self):
        if self.player is not None:
            stop_process(self.player)
            self.player.stdin.close()


def answer(session, audio, status):
    global answering
    playout = Playout()
    try:
        answering = True
        signal.signal(signal.SIGUSR1, interrupt)
        interrupt()
        session.turn(audio, lambda name: status(MESSAGES[name]), playout.expect, playout.feed)
        playout.drain()
        session.commit()
    finally:
        # Changing the handler can itself deliver a late signal. Without this
        # assignment, that would skip the cleanup and leave the reply playing.
        answering = False
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        playout.close()


def next_hold(timeout):
    # Discard an unmatched release or an interrupt sent before a hold.
    # Only an actual hold can start another recording.
    while select.select([CONTROL], [], [], timeout)[0]:
        edge = os.read(CONTROL, 1)
        if edge not in (b"i", b"s"):
            return edge
    return None


def conversation():
    # The initial hold launches this process. Subsequent holds send 'r' and
    # releases send 's'. Closing the pipe always ends the conversation.
    status = Status()
    with VoiceSession() as session:
        while True:
            try:
                session.start()
                audio = capture_audio(CONTROL, listening=status)
                if audio is None:
                    status("Voice conversation cleared", 1600)
                    return
                if has_audio_activity(audio):
                    answer(session, audio, status)
                    status("Hold Alt + Copilot to ask a follow-up", 2200)
                else:
                    status("No speech detected · hold Alt + Copilot and speak", 2600)
            except Interrupted:
                pass
            except (DictationError, VoiceError) as problem:
                status(str(problem), 5000)
            except (OSError, subprocess.SubprocessError):
                status("Check your microphone and speakers in Sound Settings", 5000)
            finally:
                audio = None
            edge = next_hold(IDLE_SECONDS)
            if edge is None:
                return True
            if edge != b"r":
                status("Voice conversation cleared", 1600)
                return


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Release models and forget history at the deadline. Keep the control
    # pipe open so a simultaneous follow-up starts a fresh conversation.
    while conversation():
        if next_hold(None) != b"r":
            break
