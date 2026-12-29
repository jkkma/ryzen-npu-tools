"""Grab the Copilot chord and subscribe to XKB modifier-state changes."""

from itertools import combinations
import time

from Xlib import X, XK, display, error
from Xlib.protocol import rq


# XKB protocol 1.0, defined in XKBproto.h. python-xlib has no XKB module.
CORE_KEYBOARD = 0x100
STATE_NOTIFY = 2
MODIFIER_BASE = 1 << 1
DETECTABLE_REPEAT = 1


class UseExtension(rq.ReplyRequest):
    _request = rq.Struct(
        rq.Card8("opcode"), rq.Opcode(0), rq.RequestLength(),
        rq.Card16("major"), rq.Card16("minor"),
    )
    _reply = rq.Struct(
        rq.ReplyCode(), rq.Bool("supported"), rq.Card16("sequence_number"),
        rq.ReplyLength(), rq.Pad(24),
    )


class SelectModifierState(rq.Request):
    _request = rq.Struct(
        rq.Card8("opcode"), rq.Opcode(1), rq.RequestLength(),
        rq.Card16("device"), rq.Card16("which"), rq.Pad(8),
        rq.Card16("affect"), rq.Card16("details"),
    )


class PerClientFlags(rq.ReplyRequest):
    _request = rq.Struct(
        rq.Card8("opcode"), rq.Opcode(21), rq.RequestLength(),
        rq.Card16("device"), rq.Pad(2),
        rq.Card32("change"), rq.Card32("value"), rq.Pad(12),
    )
    _reply = rq.Struct(
        rq.ReplyCode(), rq.Pad(1), rq.Card16("sequence_number"),
        rq.ReplyLength(), rq.Card32("supported"), rq.Card32("value"), rq.Pad(16),
    )


class StateNotify(rq.Event):
    _fields = rq.Struct(
        rq.Card8("type"), rq.Card8("subtype"), rq.Card16("sequence_number"),
        rq.Card32("time"), rq.Pad(2), rq.Card8("base_mods"), rq.Pad(21),
    )


def keysym(name):
    return XK.string_to_keysym(name)


class CopilotKeyboard:
    def __init__(self):
        self.x = display.Display()
        try:
            self.configure()
        except BaseException:
            self.x.close()
            raise

    def configure(self):
        XK.load_keysym_group("xf86")
        self.root = self.x.screen().root
        self.keycode = self.x.keysym_to_keycode(keysym("XF86_TouchpadOff"))
        if not self.keycode:
            self.keycode = self.x.keysym_to_keycode(keysym("F23"))
        if not self.keycode:
            raise RuntimeError("The X11 keymap has neither XF86TouchpadOff nor F23")

        modifiers = self.x.get_modifier_mapping()
        super_keys = {self.x.keysym_to_keycode(keysym(name))
                      for name in ("Super_L", "Super_R")} - {0}
        super_masks = [1 << index for index, keys in enumerate(modifiers)
                       if super_keys.intersection(keys)]
        if not super_masks:
            raise RuntimeError("The X11 keymap has no Super modifier")

        lock_keys = {self.x.keysym_to_keycode(keysym(name))
                     for name in ("Num_Lock", "Scroll_Lock", "Caps_Lock")} - {0}
        lock_masks = [1 << index for index, keys in enumerate(modifiers)
                      if lock_keys.intersection(keys)]
        self.grabs = {
            super_mask | X.ShiftMask | control | sum(locks)
            for super_mask in super_masks
            for control in (0, X.ControlMask)
            for count in range(len(lock_masks) + 1)
            for locks in combinations(lock_masks, count)
        }

        self.voice_grabs = {mask | X.Mod1Mask for mask in self.grabs
                            if not mask & X.ControlMask}
        extension = self.x.query_extension("XKEYBOARD")
        if extension is None:
            raise RuntimeError("The X server has no XKB extension")
        request = {"display": self.x.display, "opcode": extension.major_opcode}
        if not UseExtension(**request, major=1, minor=0).supported:
            raise RuntimeError("The X server does not support XKB 1.0")
        self.xkb_event = extension.first_event
        self.x.extension_add_event(self.xkb_event, StateNotify)
        repeat = PerClientFlags(**request, device=CORE_KEYBOARD,
                                change=DETECTABLE_REPEAT, value=DETECTABLE_REPEAT)
        if not repeat.value & DETECTABLE_REPEAT:
            raise RuntimeError("The X server does not support detectable autorepeat")
        SelectModifierState(**request, device=CORE_KEYBOARD,
                            which=1 << STATE_NOTIFY, affect=MODIFIER_BASE,
                            details=MODIFIER_BASE)
        self.x.sync()

    def grab(self, seconds=0):
        deadline = time.monotonic() + seconds
        while True:
            attempts = {mask: error.CatchError() for mask in self.grabs}
            for mask, result in attempts.items():
                self.root.grab_key(self.keycode, mask, False, X.GrabModeAsync,
                                   X.GrabModeAsync, onerror=result)
            self.x.sync()
            failures = [result.get_error() for result in attempts.values() if result.get_error()]
            if not failures:
                break
            for mask, result in attempts.items():
                if result.get_error() is None:
                    self.root.ungrab_key(self.keycode, mask)
            self.x.sync()
            if time.monotonic() >= deadline or any(not isinstance(f, error.BadAccess) for f in failures):
                raise RuntimeError("Another X11 client owns a Copilot chord")
            time.sleep(0.10)

        # A desktop shortcut conflict should disable only voice. Never take
        # just some lock variants of the chord.
        voice = {mask: error.CatchError() for mask in self.voice_grabs}
        for mask, result in voice.items():
            self.root.grab_key(self.keycode, mask, False, X.GrabModeAsync,
                               X.GrabModeAsync, onerror=result)
        self.x.sync()
        if any(result.get_error() for result in voice.values()):
            for mask, result in voice.items():
                if result.get_error() is None:
                    self.root.ungrab_key(self.keycode, mask)
            self.x.sync()
            self.voice_grabs.clear()
        self.grabs.update(self.voice_grabs)

    def copilot_down(self):
        # Only the F23 bit matters. A grab on Super can hide the accompanying
        # F23 press from other X clients without changing its logical state.
        byte, bit = divmod(self.keycode, 8)
        return bool(self.x.query_keymap()[byte] & (1 << bit))

    def close(self):
        self.x.close()
