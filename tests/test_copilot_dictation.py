import array
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from copilot import dictation


def sound(frames):
    return array.array("h", [1200, -1200] * (dictation.FRAME_SAMPLES * frames // 2)).tobytes()


class DictationTests(unittest.TestCase):
    def test_rejects_silence_clicks_and_short_clips(self):
        quiet = bytes(dictation.RATE * 2)
        self.assertFalse(dictation.has_audio_activity(quiet))
        self.assertFalse(dictation.has_audio_activity(sound(1) + quiet))
        self.assertFalse(dictation.has_audio_activity(sound(10)))
        self.assertFalse(dictation.has_audio_activity(array.array("h", [1500] * dictation.RATE).tobytes()))
        self.assertTrue(dictation.has_audio_activity(sound(20)))

    def test_cancels_without_returning_recorded_audio(self):
        for command in (b"cancel\n", b"", b"unsupported\n"):
            with self.subTest(command=command), patch.object(dictation, "notify"):
                read_fd, write_fd = os.pipe()
                try:
                    os.write(write_fd, command)
                    os.close(write_fd)
                    recorder = [sys.executable, "-c", "import time; time.sleep(10)"]
                    with patch.object(dictation, "microphone_recorder", return_value=recorder):
                        self.assertIsNone(dictation.capture_audio(read_fd))
                finally:
                    os.close(read_fd)

    def test_requires_microphone_instead_of_loopback(self):
        result = subprocess.CompletedProcess([], 0, stdout="desktop_audio.monitor\n")
        with patch.object(dictation.subprocess, "run", return_value=result):
            with self.assertRaisesRegex(dictation.DictationError, "Select a microphone"):
                dictation.microphone_recorder()

    def test_stop_protocol_accepts_split_command(self):
        read_fd, write_fd = os.pipe()
        try:
            pending = bytearray()
            os.write(write_fd, b"st")
            self.assertIsNone(dictation.read_controls(read_fd, pending))
            os.write(write_fd, b"op\n")
            self.assertEqual(dictation.read_controls(read_fd, pending), "stop")
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_transcribes_private_wav_and_removes_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            launcher = Path(tmp) / "transcribe"
            transcript_file = Path(tmp) / "input-path"
            launcher.write_text(
                "#!/usr/bin/python3\n"
                "import json, pathlib, stat, sys, wave\n"
                "file = pathlib.Path(sys.argv[3])\n"
                "assert sys.argv[1:3] == ['--format', 'json']\n"
                "assert stat.S_IMODE(file.parent.stat().st_mode) == 0o700\n"
                "with wave.open(str(file), 'rb') as audio:\n"
                "    assert audio.getframerate() == 16000\n"
                "    assert audio.getnchannels() == 1\n"
                "    assert audio.getsampwidth() == 2\n"
                "    assert audio.getnframes() > 0\n"
                f"pathlib.Path({str(transcript_file)!r}).write_text(str(file))\n"
                "print(json.dumps({'text': ' Guaraní.\\n Next line.\\x00 '}))\n",
            )
            launcher.chmod(0o700)
            with patch.object(dictation, "TRANSCRIBE", launcher):
                self.assertEqual(dictation.transcribe(sound(20) + b"\x00"), "Guaraní. Next line.")
            source = Path(transcript_file.read_text())
            self.assertFalse(source.parent.exists())

    @unittest.skipUnless(shutil.which("xvfb-run") and shutil.which("xauth"), "requires Xvfb and xauth")
    def test_paste_and_focus_change_on_isolated_x11(self):
        result = subprocess.run(
            ["xvfb-run", "-a", sys.executable, "-m", "unittest",
             "test_copilot_dictation.IsolatedDisplay.test_paste_and_fallback"],
            env={
                **os.environ,
                "COPILOT_DICTATION_ISOLATED_TEST": "1",
                "PYTHONPATH": os.pathsep.join(sys.path),
                "GDK_BACKEND": "x11",
                "DBUS_SESSION_BUS_ADDRESS": "unix:path=/dev/null",
            },
            capture_output=True, text=True, timeout=25,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(os.environ.get("COPILOT_DICTATION_ISOLATED_TEST") == "1", "isolated Xvfb child")
class IsolatedDisplay(unittest.TestCase):
    def test_paste_and_fallback(self):
        import gi
        from Xlib import X
        from Xlib.display import Display

        gi.require_version("Gtk", "3.0")
        gi.require_version("GdkX11", "3.0")
        from gi.repository import Gdk, GdkX11, GLib, Gtk

        context = GLib.MainContext.default()
        display = Display()
        widgets = []
        for title in ("Original", "Other"):
            window = Gtk.Window(title=title)
            entry = Gtk.Entry()
            window.add(entry)
            window.show_all()
            entry.grab_focus()
            widgets.append((window, entry))
        Gdk.Display.get_default().sync()

        def focus(window):
            xid = window.get_window().get_xid()
            display.set_input_focus(xid, X.RevertToParent, X.CurrentTime)
            display.sync()

        def spin_until(condition):
            expires = time.monotonic() + 3
            while time.monotonic() < expires:
                while context.pending():
                    context.iteration(False)
                if condition():
                    return
                time.sleep(0.01)
            self.fail("X11 event did not arrive")

        first, first_entry = widgets[0]
        other, other_entry = widgets[1]
        clipboard = Gtk.Clipboard.get_default(Gdk.Display.get_default())
        try:
            focus(first)
            target = dictation.focus_snapshot(display)
            dictation.deliver(target, "Dictado en español")
            spin_until(lambda: first_entry.get_text() == "Dictado en español")

            focus(other)
            dictation.deliver(target, "Sólo al portapapeles")
            self.assertEqual(clipboard.wait_for_text(), "Sólo al portapapeles")
            self.assertEqual(first_entry.get_text(), "Dictado en español")
            self.assertEqual(other_entry.get_text(), "")
        finally:
            clipboard.set_text("test complete", -1)
            Gdk.Display.get_default().sync()
            display.close()
