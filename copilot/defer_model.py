#!/usr/bin/python3
"""One-time, unmetered FastFlowLM download for the optional Copilot 12B model."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile


HOME = Path.home()
FLM = HOME / ".local/bin/flm"
CATALOG = HOME / ".local/opt/fastflowlm/current/share/flm/model_info.json"
STATE = Path(os.getenv("XDG_STATE_HOME") or HOME / ".local/state") / "npu-copilot"
VERIFIED = STATE / "gemma4-12b-verified.json"
TIMER = "npu-copilot-model.timer"
TAG = "gemma4-it:12b"
PACKAGE = "Gemma4-12B-IT-NPU2"
FILES = {"config.json", "model.q4nx", "tokenizer.json", "tokenizer_config.json",
         "chat_template.jinja", "image_audio_weights.q4nx"}


def model_dir():
    root = Path(os.getenv("FLM_MODEL_PATH") or HOME / ".local/share/fastflowlm")
    return root / "models" / PACKAGE


def catalog():
    records = json.loads(CATALOG.read_text(encoding="utf-8"))[TAG]
    entries = {item["path"]: (item["size"], item.get("lfs", item)["oid"])
               for item in records}
    if entries.keys() != FILES or len(records) != len(FILES):
        raise ValueError("Unexpected 12B model catalog. Check the FastFlowLM installation.")
    return entries


def fingerprint(entries):
    result = {}
    for name, (size, digest) in entries.items():
        metadata = (model_dir() / name).lstat()
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size:
            raise ValueError(f"Unexpected file type or size for {name}")
        result[name] = [digest, size, metadata.st_dev, metadata.st_ino,
                        metadata.st_mtime_ns, metadata.st_ctime_ns]
    return result


def is_verified():
    """Cheap selection check. Only a complete, previously verified set can match."""
    try:
        stamp = json.loads(VERIFIED.read_text(encoding="utf-8"))
        return stamp == fingerprint(catalog())
    except (OSError, KeyError, TypeError, ValueError):
        return False


def verify(entries):
    before = fingerprint(entries)
    for name, (size, expected) in entries.items():
        # FastFlowLM records a SHA-256 for LFS content and a Git blob ID otherwise.
        digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(f"blob {size}\0".encode())
        with (model_dir() / name).open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"FastFlowLM checksum mismatch for {name}")
    if before != fingerprint(entries):
        raise ValueError("The 12B model changed during verification.")
    with tempfile.NamedTemporaryFile("w", dir=STATE, delete=False, encoding="utf-8") as temp:
        json.dump(before, temp)
    os.replace(temp.name, VERIFIED)


def network():
    # Lazy import keeps NM and its D-Bus connection out of the screen tools.
    import gi
    gi.require_version("NM", "1.0")
    from gi.repository import NM
    client = NM.Client.new(None)

    def current_route():
        context = client.get_main_context()
        while context.iteration(False):
            pass
        return allowed_route(client, NM)

    return current_route


def allowed_route(client, nm):
    """Fail closed unless the primary and every IPv4/IPv6 default route qualify."""
    unmetered = (nm.Metered.NO, nm.Metered.GUESS_NO)
    primary = client.get_primary_connection()
    if (not client.get_nm_running() or not primary
            or client.get_state() != nm.State.CONNECTED_GLOBAL
            or client.get_connectivity() != nm.ConnectivityState.FULL
            or client.get_metered() not in unmetered):
        return None
    routes = []
    for connection in client.get_active_connections():
        if not (connection.get_default() or connection.get_default6()):
            continue
        devices = connection.get_devices()
        if (connection.get_state() != nm.ActiveConnectionState.ACTIVATED
                or connection.get_vpn() or len(devices) != 1):
            return None
        device = devices[0]
        driver = device.get_driver() or "unknown"
        if (device.get_state() != nm.DeviceState.ACTIVATED
                or device.get_metered() not in unmetered
                or device.get_device_type() not in (nm.DeviceType.WIFI, nm.DeviceType.ETHERNET)
                or driver.startswith(("unknown", "rndis", "cdc_", "ipheth", "usbnet", "qmi_"))):
            return None
        routes.append((connection.get_path(), device.get_iface()))
    if any(path == primary.get_path() for path, _ in routes):
        return tuple(sorted(routes))
    return None


def download(current_route, initial):
    """Leave FLM's resumable .part in place if NetworkManager changes routes."""
    if not initial or current_route() != initial:
        return False
    with subprocess.Popen([FLM, "pull", TAG], stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT) as process:
        try:
            while process.poll() is None:
                if current_route() != initial:
                    print("Connection changed. Pausing the 12B download.")
                    return False
                try:
                    process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
            if process.returncode:
                raise RuntimeError(f"FastFlowLM download exited with code {process.returncode}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
    return True


def attempt():
    if is_verified():
        return True
    entries = catalog()
    folder = model_dir()
    missing = [name for name in entries if not (folder / name).is_file()]
    if missing:
        current_route = network()
        initial = current_route()
        if not initial:
            print("Waiting for an unmetered connection.")
            return False
        folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(folder).free < sum(entries[name][0] for name in missing) + 2**30:
            raise RuntimeError("Free disk space is too low for the remaining 12B files.")
        if not download(current_route, initial):
            return False
    verify(entries)
    return True


def status():
    if is_verified():
        print(f"{TAG} verified in {model_dir()}")
        return
    entries = catalog()
    saved = 0
    for name, (size, _) in entries.items():
        for suffix in ("", ".part"):
            path = model_dir() / (name + suffix)
            if path.is_file():
                saved += min(size, path.stat().st_size)
                break
    print(f"{TAG} unverified, {saved:,} of {sum(n for n, _ in entries.values()):,} bytes on disk.")
    print("Unmetered route available." if network()() else "Waiting for an unmetered connection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "status"))
    args = parser.parse_args()
    try:
        if args.command == "status":
            status()
            return 0
        STATE.mkdir(parents=True, exist_ok=True)
        with (STATE / "gemma4-12b.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0
            if attempt():
                print(f"Verified {TAG}. Disabling the one-time download timer.")
                subprocess.run(["systemctl", "--user", "disable", "--now", TIMER], check=True)
    except (ImportError, OSError, KeyError, TypeError, ValueError, RuntimeError,
            subprocess.CalledProcessError) as error:
        print(f"Copilot 12B setup: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
