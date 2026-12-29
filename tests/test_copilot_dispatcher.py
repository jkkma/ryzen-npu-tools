from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch


try:
    from Xlib import X, XK, display
except ImportError:
    X = None


SOURCE = Path(__file__).resolve().parents[1] / "copilot"
PYTHON = "/usr/bin/python3"
STUB = """#!/usr/bin/python3
from pathlib import Path
import sys

name = Path(__file__).name
with (Path.home() / "actions").open("a") as output:
    if name == "voice.py":
        import signal
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        output.write("voice\\n")
        output.flush()
        while command := sys.stdin.read(1):
            output.write({"r": "follow-up", "s": "asked", "i": "interrupt"}[command] + "\\n")
            output.flush()
        output.write("clear\\n")
    elif name == "dictation.py":
        action = {(): "dictate", ("--playback",): "playback"}[tuple(sys.argv[1:])]
        output.write(action + "\\n")
        output.flush()
        output.write(sys.stdin.readline())
    elif name == "screen.py":
        output.write(sys.argv[1] + "\\n")
    else:
        output.write("ocr\\n")
"""


class CinnamonBindingTests(unittest.TestCase):
    def setUp(self):
        try:
            from gi.repository import Gio
        except ImportError:
            self.skipTest("requires python3-gi")
        spec = importlib.util.spec_from_file_location("manage", SOURCE / "manage.py")
        manage = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(manage)
        source = Gio.SettingsSchemaSource.get_default()
        if not source.lookup(manage.BINDING_SCHEMA, True):
            self.skipTest("requires Cinnamon keybinding schemas")

        # Keep test settings off the user's session bus and desktop.
        backend = Gio.memory_settings_backend_new()
        self.shortcuts = Gio.Settings.new_with_backend(manage.SHORTCUTS_SCHEMA, backend)
        self.binding = Gio.Settings.new_with_backend_and_path(
            manage.BINDING_SCHEMA, backend,
            "/org/cinnamon/desktop/keybindings/custom-keybindings/custom0/",
        )
        self.manage = manage
        self.original = ["<Super><Shift>XF86TouchpadOff"]
        self.command = str(manage.OCR)
        self.binding.set_strv("binding", self.original)
        self.binding.set_string("command", self.command)
        self.shortcuts.set_strv("custom-list", ["custom0", "custom7"])
        temporary = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.claim = temporary / "binding-active"
        backup = {"id": "custom0", "command": self.command, "binding": self.original}
        self.enterContext(patch.object(manage, "CLAIM", self.claim))
        self.enterContext(patch.object(manage, "saved_binding", return_value=(self.binding, backup)))
        self.enterContext(patch.object(Gio.Settings, "new", return_value=self.shortcuts))

    def test_take_and_restore_refresh_cinnamons_live_shortcuts(self):
        live = []
        self.shortcuts.connect("changed::custom-list",
                               lambda *_: live.append(self.binding.get_strv("binding")))
        self.manage.take_binding()
        self.assertTrue(self.claim.exists())
        self.assertEqual(live, [[]])
        self.assertEqual(self.shortcuts.get_strv("custom-list"), ["custom0", "custom7", "__dummy__"])
        self.manage.restore_binding()
        self.assertFalse(self.claim.exists())
        self.assertEqual(live, [[], self.original])
        self.assertEqual(self.shortcuts.get_strv("custom-list"), ["custom0", "custom7"])

    def test_silently_failed_restore_can_recover_on_restart(self):
        self.manage.take_binding()
        with patch.object(self.binding, "set_strv", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "did not save the Copilot shortcut"):
                self.manage.restore_binding()
        self.assertTrue(self.claim.exists())
        self.assertEqual(self.binding.get_strv("binding"), [])

        self.manage.take_binding()
        self.assertEqual(self.binding.get_strv("binding"), [])
        self.manage.restore_binding()
        self.assertEqual(self.binding.get_strv("binding"), self.original)
        self.assertFalse(self.claim.exists())

    def test_silently_failed_refresh_can_retry_restoration(self):
        self.manage.take_binding()
        with patch.object(self.shortcuts, "set_strv", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "did not save the keyboard shortcut refresh"):
                self.manage.restore_binding()
        self.assertTrue(self.claim.exists())
        self.assertEqual(self.binding.get_strv("binding"), self.original)

        self.manage.restore_binding()
        self.assertEqual(self.shortcuts.get_strv("custom-list"), ["custom0", "custom7"])
        self.assertFalse(self.claim.exists())

    def test_unclaimed_empty_binding_stays_disabled(self):
        self.binding.set_strv("binding", [])
        with self.assertRaisesRegex(RuntimeError, "saved Cinnamon Copilot shortcut changed"):
            self.manage.take_binding()
        self.manage.restore_binding()
        self.assertEqual(self.binding.get_strv("binding"), [])
        self.assertFalse(self.claim.exists())

    def test_changed_binding_is_left_alone(self):
        self.manage.take_binding()
        replacement = ["<Super>F12"]
        self.binding.set_strv("binding", replacement)
        with self.assertRaisesRegex(RuntimeError, "saved Cinnamon Copilot shortcut changed"):
            self.manage.take_binding()
        self.manage.restore_binding()
        self.assertEqual(self.binding.get_strv("binding"), replacement)
        self.assertFalse(self.claim.exists())

    def test_changed_command_is_left_alone(self):
        self.manage.take_binding()
        self.binding.set_string("command", "/usr/bin/other-tool")
        with self.assertRaisesRegex(RuntimeError, "saved Cinnamon Copilot shortcut changed"):
            self.manage.take_binding()
        self.manage.restore_binding()
        self.assertEqual(self.binding.get_string("command"), "/usr/bin/other-tool")
        self.assertEqual(self.binding.get_strv("binding"), [])
        self.assertFalse(self.claim.exists())

    def test_removed_shortcut_is_left_alone(self):
        self.manage.take_binding()
        self.shortcuts.set_strv("custom-list", ["custom7", "__dummy__"])
        with self.assertRaisesRegex(RuntimeError, "saved Cinnamon Copilot shortcut changed"):
            self.manage.take_binding()
        self.manage.restore_binding()
        self.assertEqual(self.shortcuts.get_strv("custom-list"), ["custom7", "__dummy__"])
        self.assertEqual(self.binding.get_strv("binding"), [])
        self.assertFalse(self.claim.exists())


@unittest.skipUnless(X and shutil.which("Xvfb"), "requires python3-xlib and Xvfb")
class CopilotX11Tests(unittest.TestCase):
    def test_gestures_on_an_isolated_x_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            app = home / "app"
            app.mkdir()
            for name in ("dispatcher.py", "x11.py"):
                shutil.copyfile(SOURCE / name, app / name)
            ocr = home / ".local/bin/npu-ocr"
            ocr.parent.mkdir(parents=True)
            for stub in (ocr, app / "screen.py", app / "dictation.py", app / "voice.py"):
                stub.write_text(STUB, encoding="utf-8")
                stub.chmod(0o755)

            with subprocess.Popen(
                ["Xvfb", "-displayfd", "1", "-nolisten", "tcp", "-screen", "0", "800x600x24"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ) as server:
                try:
                    if not select.select([server.stdout], [], [], 5)[0]:
                        self.fail("Xvfb did not start")
                    display_name = ":" + server.stdout.readline().strip()
                    self.check_dispatcher(home, app, display_name)
                finally:
                    server.terminate()

    def check_dispatcher(self, home, app, display_name):
        env = dict(os.environ, DISPLAY=display_name, HOME=str(home))
        for name in ("XAUTHORITY", "NOTIFY_SOCKET"):
            env.pop(name, None)
        result = home / "actions"
        connection = display.Display(display_name)
        try:
            XK.load_keysym_group("xf86")
            keycode = connection.keysym_to_keycode(XK.string_to_keysym("XF86_TouchpadOff"))
            if not keycode:
                keycode = connection.keysym_to_keycode(XK.string_to_keysym("F23"))
            shift = connection.keysym_to_keycode(XK.string_to_keysym("Shift_L"))
            right_shift = connection.keysym_to_keycode(XK.string_to_keysym("Shift_R"))
            super_key = connection.keysym_to_keycode(XK.string_to_keysym("Super_L"))
            control = connection.keysym_to_keycode(XK.string_to_keysym("Control_L"))
            alt = connection.keysym_to_keycode(XK.string_to_keysym("Alt_L"))
            num_lock = connection.keysym_to_keycode(XK.string_to_keysym("Num_Lock"))

            def key(event, code):
                connection.xtest_fake_input(event, code)
                connection.sync()

            def press():
                key(X.KeyPress, super_key)
                key(X.KeyPress, shift)
                key(X.KeyPress, keycode)

            def release():
                key(X.KeyRelease, keycode)
                key(X.KeyRelease, shift)
                key(X.KeyRelease, super_key)

            def tap(duration=0):
                press()
                if duration:
                    time.sleep(duration)
                release()

            def expect(dispatcher, actions, idle=False):
                deadline = time.monotonic() + 3
                children = Path(f"/proc/{dispatcher.pid}/task/{dispatcher.pid}/children")
                while time.monotonic() < deadline:
                    observed = result.read_text().splitlines() if result.exists() else []
                    if len(observed) >= len(actions):
                        self.assertEqual(observed, actions)
                        if not idle or not children.read_text().strip():
                            return
                    time.sleep(0.02)
                self.fail(f"Expected {actions}, got {observed}")

            @contextmanager
            def dispatching():
                with subprocess.Popen(
                    [PYTHON, app / "dispatcher.py"], env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True,
                ) as dispatcher:
                    try:
                        self.assertTrue(select.select([dispatcher.stdout], [], [], 5)[0])
                        self.assertIn("Listening", dispatcher.stdout.readline())
                        yield dispatcher
                    finally:
                        if dispatcher.poll() is None:
                            dispatcher.terminate()

            prior = []

            def performed(dispatcher, *actions, idle=True):
                prior.extend(actions)
                expect(dispatcher, prior, idle)

            with dispatching() as dispatcher:
                duplicate = subprocess.run(
                    [PYTHON, app / "dispatcher.py", "--check-grabs"],
                    env=env, capture_output=True, text=True, timeout=3,
                )
                self.assertEqual(duplicate.returncode, 1)
                self.assertIn("Another X11 client owns", duplicate.stderr)
                key(X.KeyPress, num_lock)
                key(X.KeyRelease, num_lock)
                for menu_grab in (False, True):
                    with self.subTest(cinnamon_super_grab=menu_grab):
                        if menu_grab:
                            # Simulate Cinnamon grabbing Super before Shift+F23.
                            root = connection.screen().root
                            root.grab_key(super_key, X.AnyModifier, False,
                                          X.GrabModeAsync, X.GrabModeAsync)
                            connection.sync()
                            key(X.KeyPress, super_key)
                            key(X.KeyPress, shift)
                            time.sleep(0.2)
                            key(X.KeyRelease, shift)
                            key(X.KeyRelease, super_key)
                            time.sleep(0.35)
                            performed(dispatcher)

                        tap(0.06)
                        performed(dispatcher, "ocr")
                        tap(0.06)
                        tap(0.06)
                        performed(dispatcher, "translate")
                        tap(0.06)
                        tap(0.06)
                        time.sleep(0.1)
                        performed(dispatcher)
                        tap(0.06)
                        performed(dispatcher, "explain")
                        time.sleep(0.35)
                        performed(dispatcher)

                        # A short Ctrl chord clears a pending tap without acting.
                        tap(0.06)
                        key(X.KeyPress, control)
                        tap(0.06)
                        key(X.KeyRelease, control)
                        time.sleep(0.35)
                        performed(dispatcher)

                        # The Shift sent by the keyboard still works, while a
                        # deliberately pre-held Shift clears the sequence.
                        tap(0.06)
                        key(X.KeyPress, right_shift)
                        time.sleep(0.16)
                        tap(0.45)
                        key(X.KeyRelease, right_shift)
                        time.sleep(0.35)
                        performed(dispatcher)

                        tap(0.06)
                        tap(0.06)
                        press()
                        performed(dispatcher, "dictate", idle=False)
                        if not menu_grab:
                            time.sleep(0.65)
                        release()
                        performed(dispatcher, "stop")

                        key(X.KeyPress, control)
                        press()
                        performed(dispatcher, "playback", idle=False)
                        key(X.KeyRelease, control)
                        release()
                        performed(dispatcher, "stop")
                        tap(0.06)
                        performed(dispatcher, "ocr")

                        # Pre-hold Alt, then release Alt first on a follow-up.
                        key(X.KeyPress, alt)
                        press()
                        performed(dispatcher, "voice", idle=False)
                        release()
                        performed(dispatcher, "asked", idle=False)
                        press()
                        performed(dispatcher, "interrupt", idle=False)
                        performed(dispatcher, "follow-up", idle=False)
                        key(X.KeyRelease, alt)
                        release()
                        performed(dispatcher, "asked", idle=False)
                        key(X.KeyPress, alt)
                        tap(0.06)
                        key(X.KeyRelease, alt)
                        performed(dispatcher, "interrupt", "clear")
                        time.sleep(0.35)
                        performed(dispatcher)

            # Conflicting Alt grabs must leave all original shortcuts usable.
            root.ungrab_key(super_key, X.AnyModifier)
            conflict = X.Mod1Mask | X.Mod4Mask | X.ShiftMask
            root.grab_key(keycode, conflict, False, X.GrabModeAsync, X.GrabModeAsync)
            connection.sync()
            try:
                with dispatching() as dispatcher:
                    tap(0.06)
                    performed(dispatcher, "ocr")
                    key(X.KeyPress, alt)
                    tap(0.42)
                    key(X.KeyRelease, alt)
                    time.sleep(0.35)
                    performed(dispatcher)
            finally:
                root.ungrab_key(keycode, conflict)
                connection.sync()

            for action in ("dictate", "playback"):
                with self.subTest(cancel=action), dispatching() as dispatcher:
                    if action == "playback":
                        key(X.KeyPress, control)
                    press()
                    try:
                        prior.append(action)
                        expect(dispatcher, prior)
                        dispatcher.terminate()
                        self.assertEqual(dispatcher.wait(timeout=3), 0)
                        prior.append("cancel")
                        expect(dispatcher, prior)
                    finally:
                        release()
                        if action == "playback":
                            key(X.KeyRelease, control)
        finally:
            connection.close()
