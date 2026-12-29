#!/usr/bin/python3
"""Route Copilot gestures to the installed local desktop actions."""

import argparse
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import time

from Xlib import X, error

from x11 import STATE_NOTIFY, CopilotKeyboard


APP = Path(__file__).resolve().parent
TAP_WINDOW = 0.28
HOLD_DELAY = 0.32
SHIFT_LEAD_MS = 120
CHORD_WINDOW = 0.15
CHORD_POLL = 0.01
RECORDING_ACTIONS = {"dictate", "playback", "voice"}


class Gestures:
    def __init__(self, run_action, end_recording):
        self.run_action = run_action
        self.end_recording = end_recording
        self.tap_count = 0
        self.tap_deadline = None
        self.hold_deadline = None
        self.pressed = False
        self.hold_started = False
        self.hold_action = None
        self.shift_since = None

    def modifier_state(self, shift_down, timestamp):
        if not shift_down:
            self.shift_since = None
        elif self.shift_since is None:
            self.shift_since = timestamp

    def press(self, now, timestamp, modifiers):
        if self.pressed:
            return
        self.advance(now)
        self.pressed = True
        self.tap_deadline = None
        shift_held = (
            self.shift_since is not None
            and bool(modifiers & X.ShiftMask)
            and SHIFT_LEAD_MS <= (timestamp - self.shift_since) % (1 << 32) < (1 << 31)
        )
        control_held = bool(modifiers & X.ControlMask)
        alt_held = bool(modifiers & X.Mod1Mask)
        if control_held or shift_held or alt_held:
            self.tap_count = 0
        if shift_held or (control_held and alt_held):
            self.hold_action = None
        else:
            self.hold_action = "playback" if control_held else "dictate"
            if alt_held:
                self.hold_action = "voice"
                # Both tap and hold interrupt the answer. Only a confirmed
                # hold may open the microphone.
                self.run_action("interrupt")
            self.hold_deadline = now + HOLD_DELAY

    def release(self, now):
        if not self.pressed:
            return
        self.pressed = False
        self.hold_deadline = None
        if self.hold_started:
            self.hold_started = False
            self.end_recording("stop")
        elif self.hold_action == "voice":
            self.run_action("reset")
        elif self.hold_action == "dictate":
            self.tap_count += 1
            if self.tap_count == 3:
                self.tap_count = 0
                self.run_action("explain")
            else:
                self.tap_deadline = now + TAP_WINDOW

    def advance(self, now):
        if self.hold_deadline is not None and now >= self.hold_deadline:
            self.hold_deadline = None
            self.tap_count = 0
            self.hold_started = True
            self.run_action(self.hold_action)
        if self.tap_deadline is not None and now >= self.tap_deadline:
            self.tap_deadline = None
            action = "ocr" if self.tap_count == 1 else "translate"
            self.tap_count = 0
            self.run_action(action)

    def next_deadline(self):
        return self.hold_deadline if self.pressed else self.tap_deadline


class Actions:
    def __init__(self):
        self.process = None
        self.voice = None

    def close_voice(self):
        if self.voice is None:
            return
        worker, self.voice = self.voice, None
        worker.stdin.close()
        # Wake blocked generation or playback. Before startup the closed
        # control pipe alone is sufficient to prevent recording.
        worker.send_signal(signal.SIGUSR1)
        try:
            worker.wait(timeout=4)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()

    def busy(self):
        if self.voice is not None and self.voice.poll() is not None:
            self.voice.stdin.close()
            self.voice = None
        if self.process is not None and self.process.poll() is not None:
            self.process = None
        return self.process is not None

    def start(self, action):
        if action == "reset":
            self.close_voice()
            return
        if self.busy():
            return
        if action in ("voice", "interrupt") and self.voice is not None:
            try:
                self.voice.stdin.write(b"i" if action == "interrupt" else b"r")
                self.voice.send_signal(signal.SIGUSR1)
                return
            except BrokenPipeError:
                self.close_voice()
        if action == "interrupt":
            return
        if action != "voice":
            self.close_voice()
        if action == "ocr":
            command = [Path.home() / ".local/bin/npu-ocr"]
        elif action == "voice":
            command = [sys.executable, APP / "voice.py"]
        elif action in RECORDING_ACTIONS:
            command = [sys.executable, APP / "dictation.py"]
            if action == "playback":
                command.append("--playback")
        else:
            command = [sys.executable, APP / "screen.py", action]
        try:
            child = subprocess.Popen(
                command,
                stdin=subprocess.PIPE if action in RECORDING_ACTIONS else subprocess.DEVNULL,
                bufsize=0,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if action == "voice":
                self.voice = child
            else:
                self.process = child
        except OSError as problem:
            print(f"Could not start Copilot action {action}: {problem}", file=sys.stderr)

    def finish_recording(self, instruction):
        if self.voice is not None:
            try:
                self.voice.stdin.write(b"s")
            except BrokenPipeError:
                self.close_voice()
            return
        if not self.busy() or self.process.stdin is None or self.process.stdin.closed:
            return
        try:
            self.process.stdin.write((instruction + "\n").encode("ascii"))
            self.process.stdin.close()
        except BrokenPipeError:
            pass


def notify_ready():
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    if address.startswith("@"):
        address = "\0" + address[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notification:
        notification.sendto(b"READY=1", address)


def run(keyboard, actions):
    gestures = Gestures(actions.start, actions.finish_recording)
    connection = keyboard.x
    # Cinnamon's menu grabs Super. When the firmware sends Super before
    # Shift, the first F23 press and release can both go to the menu.
    # Check F23 only briefly after the chord forms, then only until release.
    chord = None
    while True:
        while connection.pending_events():
            event = connection.next_event()
            if event.type == keyboard.xkb_event and event.subtype == STATE_NOTIFY:
                gestures.modifier_state(bool(event.base_mods & X.ShiftMask), event.time)
                if event.base_mods in keyboard.grabs:
                    if chord is None and not gestures.pressed:
                        chord = (event.time, event.base_mods, time.monotonic() + CHORD_WINDOW)
                elif chord is not None:
                    chord = None
                    gestures.release(time.monotonic())
            elif event.type == X.KeyPress and event.detail == keyboard.keycode:
                chord = None
                gestures.press(time.monotonic(), event.time, event.state)
            elif event.type == X.KeyRelease and event.detail == keyboard.keycode:
                chord = None
                gestures.release(time.monotonic())
        now = time.monotonic()
        if chord is not None:
            timestamp, modifiers, until = chord
            if not gestures.pressed and now > until:
                chord = None
            elif keyboard.copilot_down():
                if not gestures.pressed:
                    gestures.press(now, timestamp, modifiers)
            elif gestures.pressed:
                gestures.release(now)
                chord = None
            # A synchronous X11 query may have read more queued events.
            if connection.pending_events():
                continue
        gestures.advance(now)
        deadline = gestures.next_deadline()
        delay = None if deadline is None else max(0, deadline - now)
        if actions.busy() or actions.voice is not None:
            delay = 0.2 if delay is None else min(delay, 0.2)
        if chord is not None:
            delay = CHORD_POLL if delay is None else min(delay, CHORD_POLL)
        select.select([connection.fileno()], [], [], delay)


def terminate(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-display", action="store_true",
                      help="report X11 capabilities without taking over the key")
    mode.add_argument("--check-grabs", action="store_true",
                      help="test the key grab and release it immediately")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, terminate)
    # Ignore wakeups across exec until the voice worker installs its handler.
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    keyboard = None
    actions = Actions()
    try:
        keyboard = CopilotKeyboard()
        if args.check_display:
            print(f"X11 Copilot chord available at keycode {keyboard.keycode}")
            return 0
        keyboard.grab(seconds=3 if not args.check_grabs else 0)
        if not keyboard.voice_grabs:
            print("Alt+Copilot unavailable: check for conflicting X11 shortcuts", file=sys.stderr)
        print(f"Listening for the Copilot chord at keycode {keyboard.keycode}", flush=True)
        if not args.check_grabs:
            notify_ready()
            run(keyboard, actions)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, error.DisplayError, error.ConnectionClosedError) as problem:
        print(f"Copilot shortcuts: {problem}", file=sys.stderr)
        return 1
    finally:
        if keyboard is not None:
            try:
                keyboard.close()
            except error.ConnectionClosedError:
                pass
        actions.close_voice()
        actions.finish_recording("cancel")
    return 0


if __name__ == "__main__":
    sys.exit(main())
