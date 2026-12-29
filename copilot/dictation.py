#!/usr/bin/python3
"""Transcribe microphone or playback audio locally in the X11 session."""

import array
import json
import os
from pathlib import Path
import re
import resource
import select
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import wave


RATE = 16000
FRAME_SAMPLES = RATE // 50
MAX_SECONDS = 60
MIN_SAMPLES = RATE * 3 // 10
MIN_ACTIVE_FRAMES = 5
ACTIVE_RMS = 200
TRANSCRIBE = Path.home() / ".local/bin/npu-transcribe"
RECORDER = [
    "/usr/bin/parec", "--raw", "--format=s16le", "--rate=16000", "--channels=1",
    "--latency-msec=30", "--process-time-msec=10",
]


class DictationError(Exception):
    pass


def notify(message, *, playback=False):
    app = "Copilot Playback" if playback else "Copilot Dictation"
    try:
        return subprocess.Popen(
            ["/usr/bin/notify-send", "-a", app, "-e", "-t", "2400", message],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None


def stop_process(process, timeout=1):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def microphone_recorder(*, voice=False):
    source = subprocess.run(
        ["/usr/bin/pactl", "get-default-source"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, timeout=2,
    )
    name = source.stdout.strip()
    if source.returncode or not name:
        raise DictationError("No default microphone is available")
    if name.endswith(".monitor"):
        raise DictationError("Select a microphone in Sound Settings to start dictation")
    if voice:
        return [*RECORDER, "--client-name=Copilot Voice", "--stream-name=Ask Gemma",
                "--property=node.dont-reconnect=true", "--property=node.dont-fallback=true",
                "--device", name]
    return [*RECORDER, "--client-name=Copilot Dictation", "--stream-name=Microphone dictation",
            "--device", name]


def playback_recorder():
    try:
        result = subprocess.run(
            ["/usr/bin/pactl", "--format=json", "info"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=2, check=True,
        )
        info = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise DictationError("Could not find the current audio output") from exc
    if not isinstance(info, dict):
        raise DictationError("Could not find the current audio output")
    server = info.get("server_name")
    # PipeWire reports this protocol value independently of the session locale.
    # Native PulseAudio can move a parec stream to the microphone on disconnect.
    if not isinstance(server, str) or not server.startswith("PulseAudio (on PipeWire "):
        raise DictationError("Playback transcription requires PipeWire audio")
    sink = info.get("default_sink_name")
    # PipeWire can interpret a source name beginning with a number as an ID.
    if not isinstance(sink, str) or not re.fullmatch(r"[A-Za-z_.][A-Za-z0-9_.-]*", sink):
        raise DictationError("No default audio output is available")
    return [
        *RECORDER, "--client-name=Copilot Playback", "--stream-name=Playback transcription",
        "--property=stream.capture.sink=true", "--property=node.dont-reconnect=true",
        "--property=node.dont-fallback=true", "--device", f"{sink}.monitor",
    ]


def read_controls(fd, pending):
    chunk = os.read(fd, 32)
    if not chunk:
        return "cancel"
    pending.extend(chunk)
    if b"\n" not in pending:
        return "cancel" if len(pending) > 32 else None
    return "stop" if pending.split(b"\n", 1)[0] == b"stop" else "cancel"


def capture_audio(control, *, playback=False, listening=None):
    audio = bytearray()
    pending = bytearray()
    if listening is not None:
        # One byte per gesture edge. Leave any queued follow-up in the pipe.
        def control_action():
            return "stop" if os.read(control, 1) == b"s" else "cancel"

        command = microphone_recorder(voice=True)
    else:
        def control_action():
            return read_controls(control, pending)

        command = playback_recorder() if playback else microphone_recorder()
    if select.select([control], [], [], 0)[0]:
        action = control_action()
        if action is not None:
            return audio if action == "stop" else None
    deadline = time.monotonic() + MAX_SECONDS
    with subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as recorder, selectors.DefaultSelector() as selector:
        notification = None
        try:
            selector.register(control, selectors.EVENT_READ)
            selector.register(recorder.stdout, selectors.EVENT_READ)
            os.set_blocking(recorder.stdout.fileno(), False)
            message = "Recording system playback" if playback else "Recording while you hold Copilot"
            if listening is not None:
                listening("Listening · release Copilot to ask Gemma")
            else:
                notification = notify(message, playback=playback)
            while time.monotonic() < deadline:
                events = selector.select(max(0, deadline - time.monotonic()))
                stop = False
                for key, _ in events:
                    if key.fileobj == control:
                        action = control_action()
                        if action == "cancel":
                            return None
                        stop = action == "stop"
                if stop or any(key.fileobj == recorder.stdout for key, _ in events):
                    try:
                        chunk = os.read(recorder.stdout.fileno(), RATE * 2)
                    except BlockingIOError:
                        chunk = None
                    if chunk == b"":
                        source = "Playback" if playback else "Microphone"
                        raise DictationError(f"{source} recording stopped unexpectedly")
                    if chunk:
                        audio.extend(chunk)
                    if len(audio) > MAX_SECONDS * RATE * 2:
                        break
                if stop:
                    return audio
            mode = "Playback transcription" if playback else "Dictation"
            if listening is not None:
                mode = "Voice question"
            raise DictationError(f"{mode} reached the one-minute limit")
        finally:
            stop_process(recorder)
            if notification is not None:
                stop_process(notification)


def has_audio_activity(audio):
    if len(audio) < MIN_SAMPLES * 2:
        return False
    samples = array.array("h")
    samples.frombytes(audio[: len(audio) & ~1])
    if sys.byteorder != "little":
        samples.byteswap()
    active = 0
    for start in range(0, len(samples) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        frame = samples[start : start + FRAME_SAMPLES]
        energy = sum(sample * sample for sample in frame)
        # Remove DC offset so a constant sample value never counts as sound.
        if energy * FRAME_SAMPLES - sum(frame) ** 2 >= (ACTIVE_RMS * FRAME_SAMPLES) ** 2:
            active += 1
            if active >= MIN_ACTIVE_FRAMES:
                return True
    return False


def transcribe(audio):
    # The existing launcher expects a path. Keep the WAV in a private tmpfs
    # directory and remove it as soon as the local request returns.
    with tempfile.TemporaryDirectory(prefix="copilot-dictation-", dir="/dev/shm") as tmp:
        source = Path(tmp) / "speech.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes(audio[: len(audio) & ~1])
        with subprocess.Popen(
            [str(TRANSCRIBE), "--format", "json", str(source)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ) as worker:
            try:
                output, _ = worker.communicate(timeout=90)
            finally:
                stop_process(worker, timeout=6)
            if worker.returncode:
                raise DictationError("Local transcription failed")
        try:
            transcript = json.loads(output)["text"]
            if not isinstance(transcript, str):
                raise ValueError("transcript is not text")
            # Keep a single line even when the model produces paragraphs.
            cleaned = "".join(char if char.isprintable() else " " for char in transcript)
            return " ".join(cleaned.split())
        except (ValueError, KeyError, TypeError) as exc:
            raise DictationError("Local transcription returned an invalid result") from exc


def window_id(window):
    return getattr(window, "id", 0)


def focus_snapshot(display):
    from Xlib import X, error

    focused = window_id(display.get_input_focus().focus)
    if not focused:
        return []
    root = display.screen().root
    active = root.get_full_property(display.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
    active_id = int(active.value[0]) if active and len(active.value) else focused
    if not active_id or active_id == root.id:
        return []
    active_window = display.create_resource_object("window", active_id)
    try:
        title = active_window.get_full_property(
            display.intern_atom("_NET_WM_NAME"), X.AnyPropertyType,
        )
        name = title.value.decode("utf-8", "replace") if title else active_window.get_wm_name()
    except error.BadWindow:
        return []
    return [focused, active_id, name]


def guarded_paste(display, target, owner, selection):
    from Xlib import X, XK, error
    from Xlib.ext import xtest

    if not target or not display.has_extension("XTEST"):
        return False
    control = display.keysym_to_keycode(XK.XK_Control_L)
    paste = display.keysym_to_keycode(XK.XK_v)
    if not control or not paste:
        return False
    root = display.screen().root
    modifiers = X.ShiftMask | X.ControlMask | X.Mod1Mask | X.Mod3Mask | X.Mod4Mask | X.Mod5Mask
    display.grab_server()
    try:
        if (focus_snapshot(display) != target
                or window_id(display.get_selection_owner(selection)) != owner
                or root.query_pointer().mask & modifiers):
            return False
        # Terminal paste shortcuts vary. Leave the text on the clipboard.
        active = display.create_resource_object("window", target[1])
        if any("terminal" in name.lower() or name.lower() in {"xterm", "kitty", "alacritty", "tilix"}
               for name in (active.get_wm_class() or ())):
            return False
        xtest.fake_input(display, X.KeyPress, control)
        xtest.fake_input(display, X.KeyPress, paste)
        xtest.fake_input(display, X.KeyRelease, paste)
        xtest.fake_input(display, X.KeyRelease, control)
        return True
    except error.BadWindow:
        return False
    finally:
        display.ungrab_server()
        display.sync()


def clipboard_worker(*, playback=False):
    import gi
    from Xlib.display import Display

    gi.require_version("Gtk", "3.0")
    gi.require_version("GdkX11", "3.0")
    from gi.repository import Gdk, GdkX11, GLib, Gtk

    target, transcript = json.load(sys.stdin)
    gdk_display = Gdk.Display.get_default()
    if not isinstance(gdk_display, GdkX11.X11Display):
        raise DictationError("Dictation needs an X11 session")
    clipboard = Gtk.Clipboard.get_default(gdk_display)
    clipboard.set_text(transcript, -1)
    gdk_display.sync()
    owner = Gdk.selection_owner_get(Gdk.SELECTION_CLIPBOARD)
    if not owner:
        raise DictationError("Could not take ownership of the clipboard")
    owner_id = owner.get_xid()
    display = Display()
    try:
        selection = display.intern_atom("CLIPBOARD")
        pasted = not playback and guarded_paste(display, target, owner_id, selection)
        # Acknowledge delivery before waiting to serve copy/paste requests.
        sys.stdout.write("1")
        sys.stdout.close()
        if not pasted:
            copied = "Playback transcript" if playback else "Dictation"
            notify(f"{copied} copied to the clipboard", playback=playback)
        if gdk_display.supports_clipboard_persistence():
            clipboard.store()
        loop = GLib.MainLoop()

        def owner_changed(*_):
            if window_id(display.get_selection_owner(selection)) != owner_id:
                loop.quit()

        clipboard.connect("owner-change", owner_changed)
        if window_id(display.get_selection_owner(selection)) == owner_id:
            loop.run()
    finally:
        display.close()


def deliver(target, transcript, *, playback=False):
    # The selection owner may need to outlive the keyboard action when X11
    # has no clipboard manager. Detach it and wait only for its acknowledgement.
    command = [sys.executable, os.path.abspath(__file__), "--clipboard"]
    if playback:
        command.append("--playback")
    worker = subprocess.Popen(
        command,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        with worker.stdin:
            worker.stdin.write(json.dumps([target, transcript]).encode("utf-8"))
        with worker.stdout, selectors.DefaultSelector() as selector:
            selector.register(worker.stdout, selectors.EVENT_READ)
            if not selector.select(8) or worker.stdout.read(1) != b"1":
                copied = "playback transcript" if playback else "dictation"
                raise DictationError(f"Could not copy the {copied} to the clipboard")
    except BaseException:
        stop_process(worker)
        raise


def dictation(control, *, playback=False):
    from Xlib.display import Display

    if not os.access(TRANSCRIBE, os.X_OK):
        raise DictationError("The local npu-transcribe launcher is missing")
    target = None
    if not playback:
        display = Display()
        try:
            target = focus_snapshot(display)
        finally:
            display.close()
    audio = capture_audio(control, playback=playback)
    if audio is None:
        return
    transcript = transcribe(audio) if has_audio_activity(audio) else ""
    if any(char.isalnum() for char in transcript):
        deliver(target, transcript, playback=playback)
    else:
        message = "No speech detected in system playback" if playback else "No speech detected"
        notify(message, playback=playback)


def interrupted(*_):
    raise KeyboardInterrupt


def main():
    from Xlib import error

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    arguments = sys.argv[1:]
    if arguments not in ([], ["--playback"], ["--clipboard"], ["--clipboard", "--playback"]):
        print(f"Usage: {sys.argv[0]} [--playback]", file=sys.stderr)
        return 2
    clipboard = "--clipboard" in arguments
    playback = "--playback" in arguments
    try:
        if clipboard:
            clipboard_worker(playback=playback)
        else:
            dictation(sys.stdin.fileno(), playback=playback)
    except (DictationError, error.DisplayError, error.ConnectionClosedError, error.XError,
            OSError, subprocess.TimeoutExpired) as exc:
        if not clipboard:
            failed = "Playback transcription failed" if playback else "Dictation failed"
            notify(str(exc) if isinstance(exc, DictationError) else failed, playback=playback)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
