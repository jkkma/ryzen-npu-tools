"""Push-to-talk worker. Only the dispatcher can request a new recording."""

import os
import resource
import select
import signal
import subprocess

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


def interrupt(*_):
    # A byte on the control pipe is authoritative. A delayed signal for the
    # current recording must not cancel its answer after the byte was read.
    if select.select([CONTROL], [], [], 0)[0]:
        raise Interrupted


def answer(session, audio, status):
    player = None

    def play(chunk):
        nonlocal player
        if player is None:
            player = subprocess.Popen(
                PLAYER, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, bufsize=0,
            )
        remaining = memoryview(chunk)
        while remaining:
            remaining = remaining[os.write(player.stdin.fileno(), remaining):]

    try:
        signal.signal(signal.SIGUSR1, interrupt)
        interrupt()
        session.turn(audio, lambda name: status(MESSAGES[name]), play)
        if player is None:
            raise VoiceError("Gemma returned no audio")
        player.stdin.close()
        if player.wait(timeout=90):
            raise VoiceError("Check the default output in Sound Settings")
        session.commit()
    finally:
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        if player is not None:
            stop_process(player)
            player.stdin.close()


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
