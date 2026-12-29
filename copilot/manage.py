#!/usr/bin/python3
"""Install, remove or manage the Cinnamon binding for Copilot shortcuts."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from gi.repository import Gio


HOME = Path.home()
APP = HOME / ".local/opt/npu-copilot"
BIN = HOME / ".local/bin/npu-copilot"
CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", HOME / ".config"))
STATE = Path(os.environ.get("XDG_STATE_HOME", HOME / ".local/state")) / "npu-copilot"
SERVICE = "npu-copilot.service"
UNIT = CONFIG / "systemd/user" / SERVICE
MODEL_TIMER = "npu-copilot-model.timer"
MODEL_SERVICE = "npu-copilot-model.service"
MODEL_UNITS = (MODEL_SERVICE, MODEL_TIMER)
AUTOSTART = CONFIG / "autostart/npu-copilot.desktop"
SAVED = STATE / "cinnamon-binding.json"
CLAIM = STATE / "binding-active"
FILES = ("dispatcher.py", "dictation.py", "screen.py", "x11.py", "manage.py", "defer_model.py",
         "voice.py", "voice_backend.py")
AUTOSTART_ENTRY = """[Desktop Entry]
Type=Application
Name=NPU Copilot shortcuts
Exec=systemctl --user start npu-copilot.service
OnlyShowIn=X-Cinnamon;Cinnamon;
Terminal=false
"""
BINDING_SCHEMA = "org.cinnamon.desktop.keybindings.custom-keybinding"
SHORTCUTS_SCHEMA = "org.cinnamon.desktop.keybindings"
OCR = HOME / ".local/bin/npu-ocr"


def cinnamon_settings(binding_id):
    return Gio.Settings.new_with_path(
        BINDING_SCHEMA,
        f"/org/cinnamon/desktop/keybindings/custom-keybindings/{binding_id}/",
    )


def save_binding():
    source = Gio.SettingsSchemaSource.get_default()
    if source.lookup(BINDING_SCHEMA, True) is None:
        raise RuntimeError("Cinnamon custom shortcut settings are unavailable")
    for binding_id in Gio.Settings.new(SHORTCUTS_SCHEMA).get_strv("custom-list"):
        settings = cinnamon_settings(binding_id)
        binding = settings.get_strv("binding")
        command = settings.get_string("command")
        if command != str(OCR) or len(binding) != 1:
            continue
        if binding[0] not in ("<Super><Shift>XF86TouchpadOff", "<Shift><Super>XF86TouchpadOff"):
            continue
        STATE.mkdir(parents=True, exist_ok=True)
        SAVED.write_text(json.dumps(
            {"id": binding_id, "command": command, "binding": binding}, indent=2,
        ) + "\n", encoding="utf-8")
        return
    raise RuntimeError("Could not find the Cinnamon Copilot shortcut for the installed npu-ocr")


def saved_binding():
    backup = json.loads(SAVED.read_text(encoding="utf-8"))
    return cinnamon_settings(backup["id"]), backup


def matches_saved_shortcut(settings, shortcuts, backup):
    return (backup["id"] in shortcuts.get_strv("custom-list")
            and settings.get_string("command") == backup["command"])


def set_binding(settings, shortcuts, binding):
    if not settings.set_strv("binding", binding):
        raise RuntimeError("Cinnamon refused to update the Copilot shortcut")
    Gio.Settings.sync()
    if settings.get_strv("binding") != binding:
        raise RuntimeError("Cinnamon did not save the Copilot shortcut")

    # Cinnamon watches custom-list, not each custom shortcut's binding.
    # Use the same refresh marker as Cinnamon Settings' KeybindingTable.py.
    entries = shortcuts.get_strv("custom-list")
    if "__dummy__" in entries:
        entries.remove("__dummy__")
    else:
        entries.append("__dummy__")
    if not shortcuts.set_strv("custom-list", entries):
        raise RuntimeError("Cinnamon refused to refresh its keyboard shortcuts")
    Gio.Settings.sync()
    if shortcuts.get_strv("custom-list") != entries:
        raise RuntimeError("Cinnamon did not save the keyboard shortcut refresh")


def take_binding():
    settings, backup = saved_binding()
    shortcuts = Gio.Settings.new(SHORTCUTS_SCHEMA)
    current = settings.get_strv("binding")
    already_claimed = not current and CLAIM.exists()
    if (not matches_saved_shortcut(settings, shortcuts, backup)
            or (current != backup["binding"] and not already_claimed)):
        raise RuntimeError("The saved Cinnamon Copilot shortcut changed")
    CLAIM.touch()
    set_binding(settings, shortcuts, [])


def restore_binding():
    if not CLAIM.exists():
        return
    settings, backup = saved_binding()
    shortcuts = Gio.Settings.new(SHORTCUTS_SCHEMA)
    if (matches_saved_shortcut(settings, shortcuts, backup)
            and settings.get_strv("binding") in ([], backup["binding"])):
        # A previous restore may have saved the binding but failed to refresh Cinnamon.
        set_binding(settings, shortcuts, backup["binding"])
    CLAIM.unlink()


def systemctl(*arguments):
    return subprocess.run(["systemctl", "--user", *arguments], check=True)


def preflight():
    from gi import require_version
    from PIL import features

    require_version("Gtk", "3.0")
    from gi.repository import Gtk

    if not features.check_feature("xcb") or not Gtk.init_check()[0]:
        raise RuntimeError("Pillow screen capture and GTK 3 both require the live X11 display")
    for command in (OCR, HOME / ".local/bin/npu-transcribe"):
        if not os.access(command, os.X_OK):
            raise RuntimeError(f"Missing local launcher {command}")
    if shutil.which("parec") is None:
        raise RuntimeError("Missing parec from pulseaudio-utils")
    installer_dir = Path(__file__).resolve().parent
    subprocess.run([sys.executable, installer_dir / "dispatcher.py", "--check-display"],
                   check=True)


def install(defer_12b):
    source = Path(__file__).resolve().parent
    if source == APP or not (source / SERVICE).is_file():
        raise RuntimeError("Run the installer from the Ryzen NPU Tools checkout")
    for name in (*FILES, *MODEL_UNITS):
        if not (source / name).is_file():
            raise RuntimeError(f"Missing Copilot source file {name}")
    if BIN.exists() or BIN.is_symlink():
        if not BIN.is_symlink() or BIN.resolve() != APP / "dispatcher.py":
            raise RuntimeError(f"An unrelated launcher already exists at {BIN}")
    preflight()
    if UNIT.exists():
        if b"/.local/bin/npu-copilot" not in UNIT.read_bytes():
            raise RuntimeError(f"An unrelated service already exists at {UNIT}")
        systemctl("stop", SERVICE)
        restore_binding()
    elif (APP.exists() and any(APP.iterdir())) or AUTOSTART.exists():
        raise RuntimeError("An existing Copilot installation needs to be removed first")
    save_binding()
    for directory in (APP, BIN.parent, UNIT.parent, AUTOSTART.parent):
        directory.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copyfile(source / name, APP / name)
        (APP / name).chmod(0o755 if name == "dispatcher.py" else 0o644)
    for name in (SERVICE, *MODEL_UNITS):
        shutil.copyfile(source / name, UNIT.parent / name)
    if not BIN.is_symlink():
        BIN.symlink_to("../opt/npu-copilot/dispatcher.py")

    systemctl("daemon-reload")
    try:
        systemctl("start", SERVICE)
    except subprocess.CalledProcessError:
        systemctl("stop", SERVICE)
        restore_binding()
        raise
    AUTOSTART.write_text(AUTOSTART_ENTRY, encoding="utf-8")
    if defer_12b:
        systemctl("enable", "--now", MODEL_TIMER)
    print(f"Installed Copilot shortcuts in {APP}. The former binding is saved in {SAVED}.")


def uninstall():
    if not UNIT.is_file() or b"/.local/bin/npu-copilot" not in UNIT.read_bytes():
        raise RuntimeError(f"Could not find the installed Copilot service at {UNIT}")
    if (UNIT.parent / MODEL_TIMER).is_file():
        systemctl("disable", "--now", MODEL_TIMER)
        systemctl("stop", MODEL_SERVICE)
    systemctl("stop", SERVICE)
    restore_binding()
    if AUTOSTART.is_file() and AUTOSTART.read_text(encoding="utf-8") == AUTOSTART_ENTRY:
        AUTOSTART.unlink()
    UNIT.unlink()
    for name in MODEL_UNITS:
        (UNIT.parent / name).unlink(missing_ok=True)
    if BIN.is_symlink() and BIN.resolve() == APP / "dispatcher.py":
        BIN.unlink()
    for name in FILES:
        (APP / name).unlink(missing_ok=True)
    if not any(APP.iterdir()):
        APP.rmdir()
    systemctl("daemon-reload")
    print("Removed Copilot shortcuts and restored the Cinnamon OCR binding.")


def main():
    commands = {"uninstall": uninstall, "take-binding": take_binding,
                "restore-binding": restore_binding}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("install", *commands))
    parser.add_argument("--defer-12b", action="store_true",
                        help="enable the automatic unmetered Gemma 4 12B download")
    args = parser.parse_args()
    if args.defer_12b and args.command != "install":
        parser.error("--defer-12b requires install")
    try:
        if args.command == "install":
            install(args.defer_12b)
        else:
            commands[args.command]()
    except (OSError, RuntimeError, subprocess.CalledProcessError, ImportError) as problem:
        print(f"Copilot setup: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
