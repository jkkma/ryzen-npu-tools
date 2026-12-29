#!/usr/bin/python3
"""Opt-in NPU benchmark. No audio leaves the private PipeWire graph or enters a file."""

import argparse
import array
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import select
import subprocess as sp
import sys
import tempfile
import time

from Xlib import X, XK, display


QUESTIONS = (
    "Remember that my favorite color is purple. What is my favorite color?",
    "What color did I tell you before? Please answer in one sentence.",
    "Explain why the sky is blue in two short sentences.",
    "Count from one to ten slowly.",
    "What was my favorite color? Answer in one sentence.",
)
CLOCK = time.monotonic


@contextmanager
def running(*args, **kwargs):
    with sp.Popen(args, **kwargs) as child:
        try:
            yield child
        finally:
            child.terminate()
            try:
                child.wait(timeout=6)
            except sp.TimeoutExpired:
                child.kill()


def pulse(*args):
    return sp.check_output(["pactl", *args]).strip()


def wait_for(predicate, timeout=10):
    deadline = CLOCK() + timeout
    while not predicate():
        if CLOCK() >= deadline:
            raise RuntimeError("Timed out waiting for Copilot or the private sound server")
        time.sleep(0.03)


@contextmanager
def audio_graph():
    # Mint 22 / WirePlumber 0.4. Disable hardware discovery *before* starting
    # the policy manager. Never use the desktop's session manager or sockets.
    directory = Path(os.environ["XDG_RUNTIME_DIR"])
    if (not (directory / "isolated-copilot-benchmark").exists()
            or os.environ.get("PULSE_SERVER") != f"unix:{directory}/pulse/native"
            or os.environ.get("XDG_CONFIG_HOME") != str(directory)
            or not os.environ.get("DISPLAY", "").startswith(":")):
        raise RuntimeError("Run the benchmark using its normal entry point")
    if (b"Linked with libwireplumber 0.4." not in sp.check_output(["wireplumber", "--version"])
            or not Path("/usr/share/wireplumber/main.lua.d/90-enable-all.lua").exists()):
        raise RuntimeError("This isolated benchmark requires WirePlumber 0.4 on Mint 22")
    config = directory / "wireplumber/main.lua.d"
    config.mkdir(parents=True)
    (config / "89-disable-devices.lua").write_text(
        "alsa_monitor.enabled = false\nv4l2_monitor.enabled = false\nlibcamera_monitor.enabled = false\n"
    )
    with ExitStack() as stack:
        stack.enter_context(running("pipewire"))
        wait_for(lambda: (directory / "pipewire-0").is_socket())
        for mode in ("main.conf", "policy.conf"):
            stack.enter_context(running("wireplumber", "-c", mode))
        stack.enter_context(running("pipewire-pulse"))
        wait_for(lambda: (directory / "pulse/native").is_socket())
        for name in ("reply", "question"):
            pulse("load-module", "module-null-sink", f"sink_name={name}")
        pulse("load-module", "module-remap-source", "master=question.monitor", "source_name=synthetic")
        time.sleep(.5)
        pulse("set-default-source", "synthetic")
        pulse("set-default-sink", "reply")
        if (pulse("get-default-source") != b"synthetic" or pulse("get-default-sink") != b"reply"
                or len(pulse("list", "short", "sources").splitlines()) != 3
                or len(pulse("list", "short", "sinks").splitlines()) != 2):
            raise RuntimeError("Unexpected audio device in the private test session")
        yield


def question(text):
    return sp.check_output([
        "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"flite=text={text}:voice=slt",
        "-f", "s16le", "-ar", "16000", "-ac", "1", "-",
    ])


def measure(released, press, interrupt):
    # Watch the virtual speaker, including pacat's startup and output buffers.
    with running("parec", "--device=reply.monitor", "--raw", "--format=s16le", "--rate=24000",
                 "--channels=1", "--latency-msec=30", stdout=sp.PIPE) as monitor:
        first = interrupted_at = None
        while CLOCK() - released < 100:
            if select.select([monitor.stdout], [], [], .03)[0]:
                data = os.read(monitor.stdout.fileno(), 4096)
                if not data:
                    raise RuntimeError("Lost reply monitor")
                if max(map(abs, array.array("h", data)), default=0) > 350:
                    last = CLOCK()
                    if first is None:
                        first = last
            if first is None:
                continue
            if interrupt and CLOCK() - first >= .36:
                interrupted_at = CLOCK()
                press(True)
                break
            if CLOCK() - last > .15 and b"Copilot Voice" not in pulse("list", "sink-inputs"):
                break
        else:
            raise RuntimeError("No completed reply within 100 seconds")
    return first - released, last - released, interrupted_at


def benchmark(app, runs):
    connection = display.Display()
    XK.load_keysym_group("xf86")
    keys = [connection.keysym_to_keycode(XK.string_to_keysym(name)) for name in
            ("Alt_L", "Super_L", "Shift_L", "XF86_TouchpadOff")]
    keys[-1] = keys[-1] or connection.keysym_to_keycode(XK.string_to_keysym("F23"))
    if not all(keys):
        raise RuntimeError("Missing Copilot key on Xvfb")

    def press(down):
        for key in (keys if down else reversed(keys)):
            connection.xtest_fake_input(X.KeyPress if down else X.KeyRelease, key)
        connection.sync()

    clips = [question(text) for text in QUESTIONS]
    print("session,turn,mic_ready_s,release_to_first_s,release_to_last_s,interrupted", flush=True)
    for run in range(runs):
        with running(sys.executable, app / "dispatcher.py", stdout=sp.PIPE) as dispatcher:
            if not dispatcher.stdout.readline():
                raise RuntimeError("Dispatcher did not start")
            held = None
            for index, clip in enumerate(clips):
                if held is None:
                    held = CLOCK()
                    press(True)
                wait_for(lambda: b"Copilot Voice" in pulse("list", "source-outputs"))
                ready = CLOCK() - held
                time.sleep(.18)
                sp.run(["pacat", "--playback", "--device=question", "--raw", "--format=s16le",
                        "--rate=16000", "--channels=1"], input=clip, check=True)
                time.sleep(.3)
                press(False)
                released = CLOCK()
                wait_for(lambda: b"Copilot Voice" not in pulse("list", "source-outputs"), 2)
                first, last, held = measure(released, press, index == 3)
                print(f"{run + 1},{index + 1},{ready:.3f},{first:.3f},{last:.3f},{held is not None}", flush=True)
            press(True)
            time.sleep(.06)
            press(False)
            children = Path(f"/proc/{dispatcher.pid}/task/{dispatcher.pid}/children")
            wait_for(lambda: not children.read_text().strip())
    connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--app", type=Path, default=Path(__file__).resolve().parents[1] / "copilot")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    with tempfile.TemporaryDirectory(prefix="copilot-bench-") as workspace:
        Path(workspace, "isolated-copilot-benchmark").touch()
        env = dict(os.environ, XDG_RUNTIME_DIR=workspace, XDG_CONFIG_HOME=workspace,
                   XDG_STATE_HOME=workspace, PULSE_SERVER=f"unix:{workspace}/pulse/native")
        for key in ("NOTIFY_SOCKET", "PIPEWIRE_REMOTE", "PIPEWIRE_RUNTIME_DIR", "DISPLAY",
                    "PULSE_SINK", "PULSE_SOURCE", "PIPEWIRE_CONFIG_DIR", "PIPEWIRE_CONFIG_NAME",
                    "WIREPLUMBER_CONFIG_DIR", "WIREPLUMBER_DATA_DIR", "PIPEWIRE_CORE"):
            env.pop(key, None)
        sp.run(["dbus-run-session", "--", "xvfb-run", "-a", sys.executable, __file__,
                str(args.app.resolve()), str(args.runs), "--private"], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[-1] == "--private":
        with audio_graph():
            benchmark(Path(sys.argv[1]), int(sys.argv[2]))
    else:
        main()
