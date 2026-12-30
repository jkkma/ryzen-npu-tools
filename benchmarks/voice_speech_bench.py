#!/usr/bin/python3
"""Comprehensive local benchmark harness for Copilot Voice cold start and speech continuity.

Runs real local FastFlowLM models on the NPU inside an isolated private PipeWire
and Xvfb/D-Bus session so no audio reaches physical speakers and no user service
or settings are modified.

Subcommands:
  e2e      Black-box end-to-end benchmark through dispatcher.py -> voice.py ->
           FLM -> audio playback -> isolated virtual speaker (reply.monitor).
           Measures cold-cache vs hot-cache fresh starts, warm follow-ups,
           short/medium/long/punctuated speech continuity, and barge-in stop
           latency. Fair across any voice implementation; supports --compare-app
           for alternating A/B and B/A pairs.
  backend  Single-process FLM diagnostic for server startup, per-model load
           times, first-TTS lazy init vs warm TTFC, SSE chunk inter-arrival
           timing, real-time factor (RTF), simulated underruns, and raw FLM PCM
           vs virtual speaker (reply.monitor) comparison.
"""

import argparse
import array
import base64
from contextlib import ExitStack, contextmanager
import ctypes
import http.client
import json
import math
import multiprocessing
import os
from pathlib import Path
import select
import shutil
import socket
import statistics
import subprocess as sp
import sys
import tempfile
import threading
import time


CLOCK = time.monotonic
SAMPLE_RATE = 24000
BYTES_PER_MS = SAMPLE_RATE * 2 / 1000.0  # 48.0 bytes/ms for 24 kHz s16le mono
FLM = Path.home() / ".local/bin/flm"
HOST = "127.0.0.1"
ASR = "cohere-transcribe2:nano"
CHAT = "gemma4-it:e4b"
TTS = "qwen3-tts:1.7b-customvoice"
MODEL_ROOT = Path(os.environ.get("FLM_MODEL_PATH") or (Path.home() / ".local/share/fastflowlm")) / "models"
MODEL_DIRS = (
    MODEL_ROOT / "Gemma4-E4B-IT-NPU2",
    MODEL_ROOT / "Cohere-Transcribe-2.0-Nano-NPU2",
    MODEL_ROOT / "Qwen3-TTS-12Hz-1.7B-CustomVoice-NPU2",
)
DEFAULT_PLAYER = [
    "/usr/bin/pacat", "--playback", "--raw", "--format=s16le", "--rate=24000",
    "--channels=1", "--latency-msec=80", "--client-name=Copilot Voice",
    "--stream-name=Gemma reply",
]

# Representative E2E conversation turns (all verified to finish cleanly within max_tokens=96).
E2E_TURNS = (
    {
        "id": "cold_short_fact",
        "kind": "short_cold_start",
        "question": "Remember that my favorite color is purple. What is my favorite color?",
        "interrupt": False,
        "expect_word": "purple",
    },
    {
        "id": "warm_short_recall",
        "kind": "short_warm",
        "question": "What color did I tell you before? Please answer in one sentence.",
        "interrupt": False,
        "expect_word": "purple",
    },
    {
        "id": "warm_medium_explain",
        "kind": "medium_warm",
        "question": "Explain why the sky is blue in two short sentences.",
        "interrupt": False,
        "expect_word": None,
    },
    {
        "id": "warm_long_explain",
        "kind": "long_warm",
        "question": "Explain how the water cycle works from ocean evaporation to rain in three concise sentences.",
        "interrupt": False,
        "expect_word": None,
    },
    {
        "id": "warm_punctuated_count",
        "kind": "punctuated_warm",
        "question": "Count from one to twelve, saying each number clearly separated by commas.",
        "interrupt": False,
        "expect_word": None,
    },
    {
        "id": "warm_barge_in",
        "kind": "barge_in_interrupt",
        "question": "Explain why the ocean is salty in two clear sentences.",
        "interrupt": True,
        "expect_word": None,
    },
    {
        "id": "post_interrupt_recall",
        "kind": "post_interrupt_warm",
        "question": "What was my favorite color? Answer in one sentence.",
        "interrupt": False,
        "expect_word": "purple",
    },
)

BACKEND_TTS_CASES = (
    ("first_short_1sent", "Your favorite color is purple."),
    (
        "warm_med_2sent",
        "The sky looks blue because molecules in Earth's atmosphere scatter shorter blue "
        "wavelengths of sunlight much more strongly than longer red wavelengths. When you "
        "look up during the day, that scattered blue light reaches your eyes from every direction.",
    ),
    ("warm_punctuated_count", "One, two, three, four, five, six, seven, eight, nine, ten."),
    (
        "warm_long_4sent",
        "Cold start latency happens when a local voice assistant has to read gigabytes of model "
        "weights from storage and initialize the neural processing unit before it can answer. "
        "Once the models stay resident in memory, follow-up questions feel much quicker because "
        "only inference runs. However, if text to speech delivers audio chunks unevenly or slower "
        "than real time, playback buffers can run dry and create awkward pauses mid-sentence. "
        "Careful streaming and buffering eliminate those gaps while keeping the first word fast.",
    ),
)

NOTIFICATIONS_XML = """
<node>
  <interface name="org.freedesktop.Notifications">
    <method name="Notify">
      <arg type="s" name="app_name" direction="in"/>
      <arg type="u" name="replaces_id" direction="in"/>
      <arg type="s" name="app_icon" direction="in"/>
      <arg type="s" name="summary" direction="in"/>
      <arg type="s" name="body" direction="in"/>
      <arg type="as" name="actions" direction="in"/>
      <arg type="a{sv}" name="hints" direction="in"/>
      <arg type="i" name="expire_timeout" direction="in"/>
      <arg type="u" name="id" direction="out"/>
    </method>
    <method name="GetCapabilities">
      <arg type="as" name="capabilities" direction="out"/>
    </method>
    <method name="GetServerInformation">
      <arg type="s" name="name" direction="out"/>
      <arg type="s" name="vendor" direction="out"/>
      <arg type="s" name="version" direction="out"/>
      <arg type="s" name="spec_version" direction="out"/>
    </method>
  </interface>
</node>
"""


def summarize_numbers(values):
    nums = sorted(float(v) for v in values if v is not None)
    if not nums:
        return None
    n = len(nums)
    p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return {
        "n": n,
        "min": round(nums[0], 3),
        "median": round(statistics.median(nums), 3),
        "mean": round(statistics.fmean(nums), 3),
        "p95": round(nums[p95_idx], 3),
        "max": round(nums[-1], 3),
        "samples": [round(float(v), 3) for v in values if v is not None],
    }


def analyze_pcm_continuity(
    pcm_bytes,
    *,
    sample_rate=SAMPLE_RATE,
    frame_ms=10,
    active_rms_threshold=150.0,
    zero_sample_tolerance=1,
    min_zero_gap_ms=15.0,
    min_acoustic_pause_ms=100.0,
    min_combined_gap_ms=50.0,
):
    """Classify starvation digital-zero gaps vs acoustic/punctuation silence in s16le PCM.

    Qwen3-TTS neural vocoder output stays non-zero throughout active speech (including
    natural punctuation pauses), whereas PipeWire/pacat underruns or inter-request dead air
    insert contiguous digital-zero spans (|sample| <= zero_sample_tolerance).
    """
    usable = len(pcm_bytes) & ~1
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    n = len(samples)
    total_ms = 1000.0 * n / sample_rate
    step = sample_rate * frame_ms // 1000
    if n < step or step <= 0:
        return {
            "total_captured_ms": round(total_ms, 1),
            "first_active_ms": None,
            "last_active_ms": None,
            "active_span_ms": 0.0,
            "peak_sample": max((abs(s) for s in samples), default=0),
            "starvation_zero_gaps": [],
            "starvation_gap_count": 0,
            "starvation_gap_ge50ms_count": 0,
            "starvation_gap_ge150ms_count": 0,
            "starvation_total_ms": 0.0,
            "starvation_max_ms": 0.0,
            "starvation_pct_of_span": 0.0,
            "acoustic_pauses": [],
            "acoustic_pause_count": 0,
            "acoustic_pause_total_ms": 0.0,
            "acoustic_pause_max_ms": 0.0,
            "long_acoustic_pause_ge700ms_count": 0,
            "combined_audible_gaps": [],
            "audible_gap_ge50ms_count": 0,
            "audible_gap_ge150ms_count": 0,
            "audible_gap_total_ms": 0.0,
            "audible_gap_max_ms": 0.0,
        }

    n_frames = n // step
    rms_list = []
    for idx in range(n_frames):
        off = idx * step
        seg = samples[off : off + step]
        rms_list.append(math.sqrt(sum(x * x for x in seg) / step))

    active_frames = [i for i, r in enumerate(rms_list) if r >= active_rms_threshold]
    peak = max(abs(s) for s in samples)
    if not active_frames:
        return {
            "total_captured_ms": round(total_ms, 1),
            "first_active_ms": None,
            "last_active_ms": None,
            "active_span_ms": 0.0,
            "peak_sample": peak,
            "starvation_zero_gaps": [],
            "starvation_gap_count": 0,
            "starvation_gap_ge50ms_count": 0,
            "starvation_gap_ge150ms_count": 0,
            "starvation_total_ms": 0.0,
            "starvation_max_ms": 0.0,
            "starvation_pct_of_span": 0.0,
            "acoustic_pauses": [],
            "acoustic_pause_count": 0,
            "acoustic_pause_total_ms": 0.0,
            "acoustic_pause_max_ms": 0.0,
            "long_acoustic_pause_ge700ms_count": 0,
            "combined_audible_gaps": [],
            "audible_gap_ge50ms_count": 0,
            "audible_gap_ge150ms_count": 0,
            "audible_gap_total_ms": 0.0,
            "audible_gap_max_ms": 0.0,
        }

    first_f, last_f = active_frames[0], active_frames[-1]
    a_start = first_f * step
    a_end = min(n, (last_f + 1) * step)
    active_span_ms = (last_f - first_f + 1) * frame_ms

    # 1. Sample-accurate digital-zero starvation runs strictly inside [a_start, a_end)
    min_zero_samples = int(round(sample_rate * min_zero_gap_ms / 1000.0))
    zero_gaps = []
    starvation_frames = set()
    zstart = None
    for i in range(a_start, a_end):
        if abs(samples[i]) <= zero_sample_tolerance:
            if zstart is None:
                zstart = i
        elif zstart is not None:
            zlen = i - zstart
            if zlen >= min_zero_samples:
                zero_gaps.append((
                    round(1000.0 * (zstart - a_start) / sample_rate, 1),
                    round(1000.0 * zlen / sample_rate, 1),
                ))
                for f_idx in range(zstart // step, (i - 1) // step + 1):
                    starvation_frames.add(f_idx)
            zstart = None
    if zstart is not None and (a_end - zstart) >= min_zero_samples:
        zlen = a_end - zstart
        zero_gaps.append((
            round(1000.0 * (zstart - a_start) / sample_rate, 1),
            round(1000.0 * zlen / sample_rate, 1),
        ))
        for f_idx in range(zstart // step, (a_end - 1) // step + 1):
            starvation_frames.add(f_idx)

    # 2. Non-zero acoustic / punctuation / model silence runs (excluding starvation frames)
    acoustic_pauses = []
    astart = None
    for f_idx in range(first_f, last_f + 1):
        is_acoustic_sil = rms_list[f_idx] < active_rms_threshold and f_idx not in starvation_frames
        if is_acoustic_sil:
            if astart is None:
                astart = f_idx
        elif astart is not None:
            dur = (f_idx - astart) * frame_ms
            if dur >= min_acoustic_pause_ms:
                acoustic_pauses.append(((astart - first_f) * frame_ms, dur))
            astart = None

    # 3. Combined audible silence gaps (all low-RMS frames regardless of digital-zero status)
    combined_gaps = []
    cstart = None
    for f_idx in range(first_f, last_f + 1):
        if rms_list[f_idx] < active_rms_threshold:
            if cstart is None:
                cstart = f_idx
        elif cstart is not None:
            dur = (f_idx - cstart) * frame_ms
            if dur >= min_combined_gap_ms:
                combined_gaps.append(((cstart - first_f) * frame_ms, dur))
            cstart = None

    zero_total = sum(d for _, d in zero_gaps)
    acoustic_total = sum(d for _, d in acoustic_pauses)
    combined_total = sum(d for _, d in combined_gaps)
    return {
        "total_captured_ms": round(total_ms, 1),
        "first_active_ms": first_f * frame_ms,
        "last_active_ms": (last_f + 1) * frame_ms,
        "active_span_ms": float(active_span_ms),
        "peak_sample": peak,
        "starvation_zero_gaps": zero_gaps,
        "starvation_gap_count": len(zero_gaps),
        "starvation_gap_ge50ms_count": sum(1 for _, d in zero_gaps if d >= 50.0),
        "starvation_gap_ge150ms_count": sum(1 for _, d in zero_gaps if d >= 150.0),
        "starvation_total_ms": round(zero_total, 1),
        "starvation_max_ms": round(max((d for _, d in zero_gaps), default=0.0), 1),
        "starvation_pct_of_span": round(100.0 * zero_total / active_span_ms, 2) if active_span_ms else 0.0,
        "acoustic_pauses": acoustic_pauses,
        "acoustic_pause_count": len(acoustic_pauses),
        "acoustic_pause_total_ms": round(acoustic_total, 1),
        "acoustic_pause_max_ms": round(max((d for _, d in acoustic_pauses), default=0.0), 1),
        "long_acoustic_pause_ge700ms_count": sum(1 for _, d in acoustic_pauses if d >= 700.0),
        "combined_audible_gaps": combined_gaps,
        "audible_gap_ge50ms_count": len(combined_gaps),
        "audible_gap_ge150ms_count": sum(1 for _, d in combined_gaps if d >= 150.0),
        "audible_gap_total_ms": round(combined_total, 1),
        "audible_gap_max_ms": round(max((d for _, d in combined_gaps), default=0.0), 1),
    }


def simulate_playhead_underruns(chunks, prebuffer_ms=0.0):
    """Simulate real-time 1x playback underruns from (arrival_ms, audio_dur_ms) chunks."""
    if not chunks:
        return {"play_start_ms": None, "underrun_count": 0, "total_stall_ms": 0.0, "max_stall_ms": 0.0}
    play_start = None
    buffered = 0.0
    playhead_wall = None
    stalls = []
    for arr_ms, dur_ms in chunks:
        if play_start is None:
            buffered += dur_ms
            if buffered >= prebuffer_ms:
                play_start = arr_ms
                playhead_wall = arr_ms + buffered
        else:
            if arr_ms > playhead_wall:
                stalls.append(arr_ms - playhead_wall)
                playhead_wall = arr_ms + dur_ms
            else:
                playhead_wall += dur_ms
    if play_start is None:
        play_start = chunks[-1][0]
    return {
        "play_start_ms": round(play_start, 1),
        "underrun_count": len(stalls),
        "total_stall_ms": round(sum(stalls), 1),
        "max_stall_ms": round(max(stalls, default=0.0), 1),
    }


def classify_notification(summary):
    """Map Copilot Voice notification text to a canonical stage name or error."""
    text = (summary or "").strip()
    lower = text.lower()
    if lower.startswith("listening"):
        return "listening"
    if "loading local voice models" in lower:
        return "starting"
    if "transcribing" in lower:
        return "transcribing"
    if "is thinking" in lower:
        return "thinking"
    if "is speaking" in lower:
        return "speaking"
    if "ask a follow-up" in lower:
        return "done"
    if "conversation cleared" in lower:
        return "cleared"
    if "no speech" in lower or "failed" in lower or "check " in lower or "could not" in lower or "incomplete" in lower or "invalid" in lower or "install " in lower or "lost " in lower or "reached the one-minute" in lower:
        return "error"
    return "other"


def extract_stage_timings(events, release_ts, first_audible_ts):
    """Compute non-intrusive stage durations from D-Bus notification timestamps."""
    relevant = [(ts, classify_notification(msg), msg) for ts, msg in events if ts >= release_ts - 0.5]
    by_stage = {}
    errors = []
    for ts, stage, msg in relevant:
        if stage == "error":
            errors.append(msg)
        if ts >= release_ts - 0.05 and stage not in by_stage:
            by_stage[stage] = ts

    def delta(a, b):
        if a is None or b is None:
            return None
        return round(max(0.0, b - a), 3)

    t_trans = by_stage.get("transcribing")
    t_think = by_stage.get("thinking")
    t_speak = by_stage.get("speaking")
    return {
        "release_to_transcribing_s": delta(release_ts, t_trans),
        "transcribing_s": delta(t_trans, t_think),
        "thinking_to_speaking_notify_s": delta(t_think, t_speak),
        "speaking_notify_to_first_audible_s": delta(t_speak, first_audible_ts),
        "saw_starting_stage": "starting" in by_stage,
        "errors": errors,
        "stages_seen": [stage for _, stage, _ in relevant if stage != "listening"],
    }


def model_files():
    files = []
    for d in MODEL_DIRS:
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.stat().st_size > 0:
                    files.append(p)
    return files


def page_cache_residency(paths=None):
    """Sample Linux page cache residency across model files via mmap(PROT_NONE)+mincore."""
    paths = model_files() if paths is None else paths
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.mincore.restype = ctypes.c_int
    map_failed = ctypes.c_void_p(-1).value
    ps = os.sysconf("SC_PAGESIZE")
    vec = (ctypes.c_ubyte * 1)()
    total_c = total_r = 0
    per_model = {}
    for p in paths:
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if sz < ps:
            continue
        nsamp = min(64, max(1, sz // (16 * 1024 * 1024) + 1))
        c = r = 0
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                for i in range(nsamp):
                    off = ((sz * i) // nsamp) & ~(ps - 1)
                    addr = libc.mmap(None, ps, 0, 1, fd, off)
                    if addr is None or addr == map_failed:
                        continue
                    try:
                        if libc.mincore(addr, ps, vec) == 0:
                            c += 1
                            if vec[0] & 1:
                                r += 1
                    finally:
                        libc.munmap(addr, ps)
            finally:
                os.close(fd)
        except OSError:
            continue
        total_c += c
        total_r += r
        key = p.relative_to(MODEL_ROOT).parts[0] if MODEL_ROOT in p.parents else p.parent.name
        c0, r0 = per_model.get(key, (0, 0))
        per_model[key] = (c0 + c, r0 + r)
    return {
        "sample_count": total_c,
        "resident_samples": total_r,
        "overall_pct": round(100.0 * total_r / max(1, total_c), 1),
        "per_model_pct": {k: round(100.0 * r / max(1, c), 1) for k, (c, r) in per_model.items()},
        "per_model_sample_count": {k: c for k, (c, _) in per_model.items()},
    }


def evict_model_cache():
    """Ask Linux to drop clean page-cache pages for the local voice model files."""
    for p in model_files():
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def read_cpu_ticks():
    fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    vals = [int(x) for x in fields]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return sum(vals), idle


def cpu_busy_pct(start_ticks, end_ticks):
    dt = end_ticks[0] - start_ticks[0]
    di = end_ticks[1] - start_ticks[1]
    if dt <= 0:
        return None
    return round(100.0 * (dt - di) / dt, 1)


def read_mem_mib():
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "Cached:", "SwapFree:")):
            k, v = line.split()[:2]
            out[k.rstrip(":")] = round(int(v) / 1024.0, 1)
    return out


def read_loadavg():
    parts = Path("/proc/loadavg").read_text().split()
    return [float(parts[0]), float(parts[1]), float(parts[2])]


def collect_host_metadata(repo_root):
    def cmd_out(*args):
        try:
            return sp.check_output(args, stderr=sp.STDOUT, text=True, timeout=5).strip()
        except (OSError, sp.SubprocessError):
            return None

    cpu_model = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    gov = None
    try:
        gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        pass

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kernel": cmd_out("uname", "-r"),
        "cpu_model": cpu_model,
        "cpu_logical_count": os.cpu_count(),
        "cpu_governor": gov,
        "flm_version": cmd_out(str(FLM), "version"),
        "git_head": cmd_out("git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"),
        "git_dirty": bool(cmd_out("git", "-C", str(repo_root), "status", "--porcelain")),
        "models": {"asr": ASR, "chat": CHAT, "tts": TTS},
        "mem_mib": read_mem_mib(),
        "loadavg": read_loadavg(),
    }


def _cpu_burner(stop_event):
    x = 1.000001
    while not stop_event.is_set():
        for _ in range(50000):
            x = (x * 1.0000003) % 10000.0 + 1.0


@contextmanager
def cpu_stress(workers):
    if workers <= 0:
        yield
        return
    stop_event = multiprocessing.Event()
    procs = [multiprocessing.Process(target=_cpu_burner, args=(stop_event,), daemon=True)
             for _ in range(workers)]
    for p in procs:
        p.start()
    time.sleep(0.2)
    try:
        yield
    finally:
        stop_event.set()
        for p in procs:
            p.join(timeout=3)
            if p.is_alive():
                p.kill()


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
                child.wait()


def pulse(*args):
    return sp.check_output(["pactl", *args], stderr=sp.DEVNULL).strip()


def wait_for(predicate, timeout=15, label="condition"):
    deadline = CLOCK() + timeout
    while not predicate():
        if CLOCK() >= deadline:
            raise RuntimeError(f"Timed out waiting for {label}")
        time.sleep(0.02)


@contextmanager
def audio_graph(need_mic=True):
    """Start a completely isolated PipeWire + WirePlumber 0.4 audio graph."""
    directory = Path(os.environ["XDG_RUNTIME_DIR"])
    if (not (directory / "isolated-copilot-benchmark").exists()
            or os.environ.get("PULSE_SERVER") != f"unix:{directory}/pulse/native"
            or os.environ.get("XDG_CONFIG_HOME") != str(directory)):
        raise RuntimeError("Refusing to start PipeWire outside isolated benchmark runtime dir")
    if (b"Linked with libwireplumber 0.4." not in sp.check_output(["wireplumber", "--version"])
            or not Path("/usr/share/wireplumber/main.lua.d/90-enable-all.lua").exists()):
        raise RuntimeError("This isolated benchmark requires WirePlumber 0.4 on Mint 22")
    config = directory / "wireplumber/main.lua.d"
    config.mkdir(parents=True, exist_ok=True)
    (config / "89-disable-devices.lua").write_text(
        "alsa_monitor.enabled = false\nv4l2_monitor.enabled = false\nlibcamera_monitor.enabled = false\n"
    )
    with ExitStack() as stack:
        stack.enter_context(running("pipewire", stdout=sp.DEVNULL, stderr=sp.DEVNULL))
        wait_for(lambda: (directory / "pipewire-0").is_socket(), label="pipewire socket")
        for mode in ("main.conf", "policy.conf"):
            stack.enter_context(running("wireplumber", "-c", mode, stdout=sp.DEVNULL, stderr=sp.DEVNULL))
        stack.enter_context(running("pipewire-pulse", stdout=sp.DEVNULL, stderr=sp.DEVNULL))
        wait_for(lambda: (directory / "pulse/native").is_socket(), label="pipewire-pulse socket")
        pulse("load-module", "module-null-sink", "sink_name=reply")
        if need_mic:
            pulse("load-module", "module-null-sink", "sink_name=question")
            pulse("load-module", "module-remap-source", "master=question.monitor", "source_name=synthetic")
        time.sleep(0.5)
        pulse("set-default-sink", "reply")
        if need_mic:
            pulse("set-default-source", "synthetic")
            if (pulse("get-default-source") != b"synthetic"
                    or pulse("get-default-sink") != b"reply"
                    or len(pulse("list", "short", "sources").splitlines()) != 3
                    or len(pulse("list", "short", "sinks").splitlines()) != 2):
                raise RuntimeError("Unexpected audio device in private test session")
        else:
            if (pulse("get-default-sink") != b"reply"
                    or len(pulse("list", "short", "sinks").splitlines()) != 1):
                raise RuntimeError("Unexpected audio sink in private test session")
        yield


class NotificationSpy:
    """In-session mock org.freedesktop.Notifications receiver for black-box stage timings."""

    def __init__(self):
        self.events = []
        self._lock = threading.Lock()
        self._next_id = 1
        self._loop = None
        self._thread = None
        self._ready = threading.Event()

    def clear(self):
        with self._lock:
            self.events.clear()

    def snapshot(self):
        with self._lock:
            return list(self.events)

    def __enter__(self):
        from gi.repository import Gio, GLib

        node_info = Gio.DBusNodeInfo.new_for_xml(NOTIFICATIONS_XML)
        iface_info = node_info.interfaces[0]
        self._loop = GLib.MainLoop()
        reg_id = [None]
        owner_id = [None]

        def on_method_call(_conn, _sender, _path, _iface, method, params, invocation):
            if method == "Notify":
                summary = params.unpack()[3]
                with self._lock:
                    self.events.append((CLOCK(), summary))
                    nid = self._next_id
                    self._next_id += 1
                invocation.return_value(GLib.Variant("(u)", (nid,)))
            elif method == "GetCapabilities":
                invocation.return_value(GLib.Variant("(as)", ([],)))
            elif method == "GetServerInformation":
                invocation.return_value(GLib.Variant("(ssss)", ("bench-spy", "bench", "1.0", "1.2")))

        def on_bus_acquired(conn, _name):
            reg_id[0] = conn.register_object(
                "/org/freedesktop/Notifications", iface_info, on_method_call, None, None,
            )

        def on_name_acquired(_conn, _name):
            self._ready.set()

        def run_loop():
            owner_id[0] = Gio.bus_own_name(
                Gio.BusType.SESSION,
                "org.freedesktop.Notifications",
                Gio.BusNameOwnerFlags.NONE,
                on_bus_acquired,
                on_name_acquired,
                None,
            )
            self._loop.run()
            if owner_id[0]:
                Gio.bus_unown_name(owner_id[0])

        self._thread = threading.Thread(target=run_loop, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5):
            raise RuntimeError("NotificationSpy failed to own org.freedesktop.Notifications")
        return self

    def __exit__(self, *_):
        if self._loop is not None:
            self._loop.quit()
        if self._thread is not None:
            self._thread.join(timeout=3)


def synth_question_pcm(text):
    escaped = (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace(",", "\\,")
        .replace("'", "\\'")
    )
    return sp.check_output([
        "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"flite=text={escaped}:voice=slt",
        "-f", "s16le", "-ar", "16000", "-ac", "1", "-",
    ])


def record_reply_turn(released_ts, press_fn, interrupt, spy, timeout_s=110.0):
    """Capture continuous 24 kHz s16le from reply.monitor until reply completes or interrupts."""
    captured = bytearray()
    odd_tail = b""
    first_audible = None
    last_audible = None
    interrupted_at = None
    stop_after_interrupt = None

    with running(
        "parec", "--device=reply.monitor", "--raw", "--format=s16le", "--rate=24000",
        "--channels=1", "--latency-msec=20", stdout=sp.PIPE, stderr=sp.DEVNULL,
    ) as monitor:
        fd = monitor.stdout.fileno()
        os.set_blocking(fd, False)
        while CLOCK() - released_ts < timeout_s:
            ready, _, _ = select.select([fd], [], [], 0.02)
            now = CLOCK()
            if ready:
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    chunk = None
                if chunk == b"":
                    raise RuntimeError("Lost reply.monitor stream")
                if chunk:
                    buf = odd_tail + chunk
                    usable = len(buf) & ~1
                    odd_tail = buf[usable:]
                    aligned = buf[:usable]
                    if aligned:
                        captured.extend(aligned)
                        arr = array.array("h")
                        arr.frombytes(aligned)
                        if max((abs(x) for x in arr), default=0) > 350:
                            last_audible = now
                            if first_audible is None:
                                first_audible = now

            if interrupted_at is not None:
                if now >= stop_after_interrupt:
                    break
                continue

            # Fail fast if voice worker emitted an error notification
            ev_now = spy.snapshot()
            err_msgs = [msg for ts, msg in ev_now if ts >= released_ts and classify_notification(msg) == "error"]
            if err_msgs:
                return {
                    "error": err_msgs[-1],
                    "pcm": bytes(captured),
                    "first_audible_ts": first_audible,
                    "last_audible_ts": last_audible,
                    "interrupted_at": None,
                }

            if first_audible is None:
                continue

            if interrupt and now - first_audible >= 0.40:
                interrupted_at = CLOCK()
                press_fn(True)
                # Keep capturing for 300 ms to measure exact interrupt-to-silence stop latency.
                stop_after_interrupt = interrupted_at + 0.30
                continue

            if now - last_audible > 0.25 and b"Copilot Voice" not in pulse("list", "sink-inputs"):
                break
        else:
            raise RuntimeError(f"No completed reply within {timeout_s:.0f}s")

    return {
        "error": None,
        "pcm": bytes(captured),
        "first_audible_ts": first_audible,
        "last_audible_ts": last_audible,
        "interrupted_at": interrupted_at,
    }


def verify_clips_with_asr(clips_by_key):
    """Run one local Cohere ASR server after timed benchmarks to check spoken recall."""
    if not clips_by_key:
        return {}
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, FLM_LOG_CONTENT="0", FLM_LOG_RAW_OUTPUT="0", FLM_DISABLE_UPDATE_CHECK="1",
               COHERE_ASR_THREADS="16", COHERE_ASR_DECODE_BATCH="8", OMP_PROC_BIND="spread")
    proc = sp.Popen(
        ["/usr/bin/setpriv", "--pdeathsig", "KILL", str(FLM), "serve", "-a", ASR,
         "--host", HOST, "--port", str(port), "--cors", "0", "--socket", "2", "--q-len", "2"],
        stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=sp.DEVNULL, env=env, start_new_session=True,
    )
    results = {}
    try:
        wait_for(lambda: owns_listener(proc.pid, port), timeout=45, label="ASR verifier bind")
        conn = http.client.HTTPConnection(HOST, port, timeout=45)
        conn.request("GET", "/v1/models")
        conn.getresponse().read()
        conn.close()
        for key, (pcm24k, expected) in clips_by_key.items():
            wav16k = sp.check_output([
                "ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
                "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1",
            ], input=pcm24k)
            boundary = "benchverifyboundary"
            body = (
                f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{ASR}\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="reply.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'
            ).encode() + wav16k + f"\r\n--{boundary}--\r\n".encode()
            c = http.client.HTTPConnection(HOST, port, timeout=45)
            c.request("POST", "/v1/audio/transcriptions", body,
                      {"Content-Type": f"multipart/form-data; boundary={boundary}"})
            text = json.load(c.getresponse()).get("text", "").strip()
            c.close()
            results[key] = {
                "transcript": text,
                "expected_substring": expected,
                "matched": (expected.lower() in text.lower()) if expected else bool(text),
            }
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    return results


def run_e2e_session(app_dir, cache_mode, clips, connection, keys, spy, verify_queue=None, session_tag=""):
    from Xlib import X

    def press(down):
        for key in (keys if down else reversed(keys)):
            connection.xtest_fake_input(X.KeyPress if down else X.KeyRelease, key)
        connection.sync()

    if cache_mode == "cold":
        evict_model_cache()
        time.sleep(0.1)

    cache_before = page_cache_residency()
    mem_before = read_mem_mib()
    load_before = read_loadavg()
    cpu_start = read_cpu_ticks()
    session_t0 = CLOCK()

    turns_out = []
    with running(sys.executable, str(app_dir / "dispatcher.py"), stdout=sp.PIPE, stderr=sp.DEVNULL) as dispatcher:
        if not dispatcher.stdout.readline():
            raise RuntimeError(f"Dispatcher in {app_dir} did not start")
        held = None
        for idx, (turn_spec, clip) in enumerate(zip(E2E_TURNS, clips)):
            spy.clear()
            if held is None:
                held = CLOCK()
                press(True)
            wait_for(lambda: b"Copilot Voice" in pulse("list", "source-outputs"),
                     timeout=15, label=f"mic stream turn {idx + 1}")
            mic_ready_s = CLOCK() - held
            time.sleep(0.18)
            sp.run([
                "pacat", "--playback", "--device=question", "--raw", "--format=s16le",
                "--rate=16000", "--channels=1",
            ], input=clip, check=True, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
            time.sleep(0.30)
            press(False)
            released = CLOCK()
            wait_for(lambda: b"Copilot Voice" not in pulse("list", "source-outputs"),
                     timeout=4, label=f"mic stop turn {idx + 1}")

            rec = record_reply_turn(released, press, turn_spec["interrupt"], spy)
            ev_snap = spy.snapshot()
            stages = extract_stage_timings(ev_snap, released, rec["first_audible_ts"])
            cont = analyze_pcm_continuity(rec["pcm"])
            held = rec["interrupted_at"]

            first_s = round(rec["first_audible_ts"] - released, 3) if rec["first_audible_ts"] else None
            last_s = round(rec["last_audible_ts"] - released, 3) if rec["last_audible_ts"] else None
            int_stop_ms = (
                round(max(0.0, (rec["last_audible_ts"] - rec["interrupted_at"]) * 1000.0), 1)
                if (rec["interrupted_at"] and rec["last_audible_ts"])
                else None
            )

            min_span = 150.0 if turn_spec["interrupt"] else 300.0
            ok = (rec["error"] is None and not stages["errors"]
                  and first_s is not None and cont["active_span_ms"] >= min_span)

            turn_record = {
                "turn": idx + 1,
                "id": turn_spec["id"],
                "kind": turn_spec["kind"],
                "interrupted": turn_spec["interrupt"],
                "ok": ok,
                "error": rec["error"] or (stages["errors"][-1] if stages["errors"] else None),
                "mic_ready_s": round(mic_ready_s, 3),
                "release_to_first_audible_s": first_s,
                "release_to_last_audible_s": last_s,
                "interrupt_to_last_audible_ms": int_stop_ms,
                "stages": stages,
                "continuity": {k: v for k, v in cont.items()
                               if k not in ("starvation_zero_gaps", "acoustic_pauses", "combined_audible_gaps")},
                "starvation_zero_gaps": cont["starvation_zero_gaps"][:25],
                "acoustic_pauses": cont["acoustic_pauses"][:25],
            }
            turns_out.append(turn_record)
            if verify_queue is not None and turn_spec["expect_word"] and ok:
                verify_queue[f"{session_tag}:{turn_spec['id']}"] = (rec["pcm"], turn_spec["expect_word"])

        # Alt + tap to stop & clear voice session cleanly
        press(True)
        time.sleep(0.06)
        press(False)
        children = Path(f"/proc/{dispatcher.pid}/task/{dispatcher.pid}/children")
        wait_for(lambda: not children.read_text().strip(), timeout=15, label="voice worker exit")

    cpu_end = read_cpu_ticks()
    return {
        "app": str(app_dir),
        "cache_mode": cache_mode,
        "duration_s": round(CLOCK() - session_t0, 2),
        "host_cpu_busy_pct": cpu_busy_pct(cpu_start, cpu_end),
        "loadavg_before": load_before,
        "loadavg_after": read_loadavg(),
        "mem_before_mib": mem_before,
        "mem_after_mib": read_mem_mib(),
        "page_cache_before": cache_before,
        "page_cache_after": page_cache_residency(),
        "all_turns_ok": all(t["ok"] for t in turns_out),
        "turns": turns_out,
    }


def summarize_e2e_sessions(sessions):
    by_turn = {}
    for sess in sessions:
        for t in sess["turns"]:
            by_turn.setdefault(t["id"], []).append(t)

    turn_summaries = {}
    for spec in E2E_TURNS:
        tid = spec["id"]
        rows = by_turn.get(tid, [])
        if not rows:
            continue
        turn_summaries[tid] = {
            "kind": spec["kind"],
            "n": len(rows),
            "ok_count": sum(1 for r in rows if r["ok"]),
            "mic_ready_s": summarize_numbers([r["mic_ready_s"] for r in rows]),
            "release_to_first_audible_s": summarize_numbers([r["release_to_first_audible_s"] for r in rows]),
            "release_to_last_audible_s": summarize_numbers([r["release_to_last_audible_s"] for r in rows]),
            "interrupt_to_last_audible_ms": summarize_numbers([r["interrupt_to_last_audible_ms"] for r in rows]) if spec["interrupt"] else None,
            "release_to_transcribing_s": summarize_numbers([r["stages"]["release_to_transcribing_s"] for r in rows]),
            "transcribing_s": summarize_numbers([r["stages"]["transcribing_s"] for r in rows]),
            "thinking_to_speaking_notify_s": summarize_numbers([r["stages"]["thinking_to_speaking_notify_s"] for r in rows]),
            "speaking_notify_to_first_audible_s": summarize_numbers([r["stages"]["speaking_notify_to_first_audible_s"] for r in rows]),
            "active_span_ms": summarize_numbers([r["continuity"]["active_span_ms"] for r in rows]),
            "starvation_gap_count": summarize_numbers([r["continuity"]["starvation_gap_count"] for r in rows]),
            "starvation_gap_ge50ms_count": summarize_numbers([r["continuity"]["starvation_gap_ge50ms_count"] for r in rows]),
            "starvation_total_ms": summarize_numbers([r["continuity"]["starvation_total_ms"] for r in rows]),
            "starvation_max_ms": summarize_numbers([r["continuity"]["starvation_max_ms"] for r in rows]),
            "starvation_pct_of_span": summarize_numbers([r["continuity"]["starvation_pct_of_span"] for r in rows]),
            "acoustic_pause_count": summarize_numbers([r["continuity"]["acoustic_pause_count"] for r in rows]),
            "acoustic_pause_total_ms": summarize_numbers([r["continuity"]["acoustic_pause_total_ms"] for r in rows]),
            "acoustic_pause_max_ms": summarize_numbers([r["continuity"]["acoustic_pause_max_ms"] for r in rows]),
            "audible_gap_ge50ms_count": summarize_numbers([r["continuity"]["audible_gap_ge50ms_count"] for r in rows]),
            "audible_gap_total_ms": summarize_numbers([r["continuity"]["audible_gap_total_ms"] for r in rows]),
        }

    # Aggregate warm non-interrupted turns (Turns 2, 3, 4, 5, 7)
    warm_turns = [t for s in sessions for t in s["turns"]
                  if t["turn"] != 1 and not t["interrupted"] and t["ok"]]
    long_turns = [t for s in sessions for t in s["turns"]
                  if t["id"] in ("warm_medium_explain", "warm_long_explain", "warm_punctuated_count") and t["ok"]]
    cold_turns = [t for s in sessions for t in s["turns"] if t["turn"] == 1 and t["ok"]]
    barge_turns = [t for s in sessions for t in s["turns"] if t["interrupted"] and t["ok"]]

    return {
        "session_count": len(sessions),
        "all_sessions_ok": all(s["all_turns_ok"] and s.get("recall_verified", True)
                               for s in sessions),
        "host_cpu_busy_pct": summarize_numbers([s["host_cpu_busy_pct"] for s in sessions]),
        "cold_turn1_release_to_first_s": summarize_numbers([t["release_to_first_audible_s"] for t in cold_turns]),
        "warm_all_release_to_first_s": summarize_numbers([t["release_to_first_audible_s"] for t in warm_turns]),
        "barge_in_stop_ms": summarize_numbers([t["interrupt_to_last_audible_ms"] for t in barge_turns]),
        "long_speech_starvation_total_ms": summarize_numbers([t["continuity"]["starvation_total_ms"] for t in long_turns]),
        "long_speech_starvation_max_ms": summarize_numbers([t["continuity"]["starvation_max_ms"] for t in long_turns]),
        "long_speech_starvation_count": summarize_numbers([t["continuity"]["starvation_gap_count"] for t in long_turns]),
        "long_speech_starvation_pct": summarize_numbers([t["continuity"]["starvation_pct_of_span"] for t in long_turns]),
        "turns": turn_summaries,
    }


def owns_listener(pid, port):
    address = f"0100007F:{port:04X}"
    with open("/proc/net/tcp") as table:
        for row in table:
            fields = row.split()
            if len(fields) > 9 and fields[1] == address and fields[3] == "0A":
                target = f"socket:[{fields[9]}]"
                for fd in Path(f"/proc/{pid}/fd").iterdir():
                    try:
                        if os.readlink(fd) == target:
                            return True
                    except FileNotFoundError:
                        continue
    return False


def proc_mem_mib(pid):
    out = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            for k in ("VmRSS", "VmHWM", "VmSwap", "Threads"):
                if line.startswith(k + ":"):
                    parts = line.split()
                    out[k] = round(int(parts[1]) / 1024.0, 1) if k != "Threads" else int(parts[1])
    except OSError:
        pass
    return out


def default_flm_env():
    env = dict(os.environ, FLM_LOG_CONTENT="0", FLM_LOG_RAW_OUTPUT="0", FLM_DISABLE_UPDATE_CHECK="1")
    env.setdefault("OMP_PROC_BIND", "false")
    env.setdefault("COHERE_ASR_THREADS", "16")
    env.setdefault("COHERE_ASR_DECODE_BATCH", "8")
    env.setdefault("OMP_NUM_THREADS", str(min(10, len(os.sched_getaffinity(0)))))
    env.setdefault("FLM_GEMMA4E_THREADS", env["OMP_NUM_THREADS"])
    return env


def run_backend_profile_once(cache_mode, measure_speaker=True):
    if cache_mode == "cold":
        evict_model_cache()
        time.sleep(0.1)

    cache_before = page_cache_residency()
    load_before = read_loadavg()
    cpu_start = read_cpu_ticks()
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]

    cmd = [
        "/usr/bin/setpriv", "--pdeathsig", "KILL", str(FLM), "serve", CHAT,
        "--asr", ASR, "--tts", TTS, "--backend", "flm",
        "--host", HOST, "--port", str(port), "--cors", "0",
        "--ctx-len", "8192", "--prefix-slots", "0", "--socket", "2", "--q-len", "2",
    ]
    milestones = {}
    warnings = []
    flm_tts_lines = []
    t0 = CLOCK()
    proc = sp.Popen(cmd, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT,
                    env=default_flm_env(), start_new_session=True)

    def reader():
        for raw in iter(proc.stdout.readline, b""):
            dt = round(CLOCK() - t0, 3)
            line = raw.decode("utf-8", "replace").rstrip()
            if "Warning:" in line:
                warnings.append((dt, line))
            if "Loading Qwen3-TTS:" in line:
                milestones["qwen_tts_start_s"] = dt
            elif "Loading Cohere Transcribe:" in line:
                milestones["cohere_start_s"] = dt
            elif "Loading model:" in line:
                milestones["gemma_start_s"] = dt
            elif "Model loaded in " in line:
                milestones["gemma_done_s"] = dt
            elif "WebServer started" in line:
                milestones["webserver_started_s"] = dt
            elif "talker prompt attention" in line:
                milestones["first_tts_talker_init_s"] = dt
            elif "Qwen3-TTS:" in line:
                flm_tts_lines.append((dt, line))

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    try:
        wait_for(lambda: owns_listener(proc.pid, port), timeout=30, label="FLM bind")
        bind_s = round(CLOCK() - t0, 3)
        conn = http.client.HTTPConnection(HOST, port, timeout=90)
        conn.request("GET", "/v1/models")
        conn.getresponse().read()
        conn.close()
        ready_s = round(CLOCK() - t0, 3)
        mem_load = proc_mem_mib(proc.pid)

        tts_profiles = []
        for label, text in BACKEND_TTS_CASES:
            captured = bytearray()
            odd_tail = b""
            first_spk = last_spk = None
            stop_cap = threading.Event()
            with ExitStack() as stack:
                cap_th = None
                if measure_speaker:
                    mon = stack.enter_context(running(
                        "parec", "--device=reply.monitor", "--raw", "--format=s16le", "--rate=24000",
                        "--channels=1", "--latency-msec=20", stdout=sp.PIPE, stderr=sp.DEVNULL,
                    ))
                    time.sleep(0.15)
                    mfd = mon.stdout.fileno()
                    os.set_blocking(mfd, False)
                    while True:
                        try:
                            if not os.read(mfd, 65536):
                                break
                        except BlockingIOError:
                            break

                    def cap_loop():
                        nonlocal first_spk, last_spk, odd_tail
                        while not stop_cap.is_set():
                            r, _, _ = select.select([mfd], [], [], 0.02)
                            if not r:
                                continue
                            try:
                                d = os.read(mfd, 4096)
                            except BlockingIOError:
                                continue
                            if not d:
                                break
                            now = CLOCK()
                            buf = odd_tail + d
                            usable = len(buf) & ~1
                            odd_tail = buf[usable:]
                            aligned = buf[:usable]
                            if aligned:
                                captured.extend(aligned)
                                arr = array.array("h")
                                arr.frombytes(aligned)
                                if max((abs(x) for x in arr), default=0) > 350:
                                    if first_spk is None:
                                        first_spk = now
                                    last_spk = now

                    cap_th = threading.Thread(target=cap_loop, daemon=True)
                    cap_th.start()

                body = json.dumps({
                    "model": TTS, "input": text, "voice": "ryan",
                    "language": "auto", "stream_format": "sse",
                }).encode()
                t_req = CLOCK()
                c = http.client.HTTPConnection(HOST, port, timeout=120)
                c.request("POST", "/v1/audio/speech", body, {"Content-Type": "application/json"})
                resp = c.getresponse()
                player = None
                chunks = []
                raw_pcm = bytearray()
                while True:
                    line = resp.readline(512 * 1024)
                    if not line:
                        break
                    if not line.startswith(b"data:"):
                        continue
                    ev = json.loads(line[5:])
                    t_ev = CLOCK()
                    if ev["type"] == "speech.audio.delta":
                        b = base64.b64decode(ev["audio"])
                        raw_pcm.extend(b)
                        chunks.append(((t_ev - t_req) * 1000.0, len(b) / BYTES_PER_MS))
                        if measure_speaker:
                            if player is None:
                                player = sp.Popen(DEFAULT_PLAYER, stdin=sp.PIPE, stdout=sp.DEVNULL,
                                                  stderr=sp.DEVNULL, bufsize=0)
                            rem = memoryview(b)
                            while rem:
                                rem = rem[os.write(player.stdin.fileno(), rem):]
                    elif ev["type"] == "speech.audio.done":
                        break
                c.close()
                t_sse_done_ms = (CLOCK() - t_req) * 1000.0
                if player is not None:
                    player.stdin.close()
                    player.wait(timeout=90)
                if cap_th is not None:
                    time.sleep(0.25)
                    stop_cap.set()
                    cap_th.join(timeout=2)

            iats = [chunks[i][0] - chunks[i - 1][0] for i in range(1, len(chunks))]
            durs = [d for _, d in chunks]
            total_audio_ms = sum(durs)
            stream_wall_ms = (chunks[-1][0] - chunks[0][0]) if len(chunks) > 1 else 0.0
            stream_audio_ms = sum(durs[1:]) if len(durs) > 1 else 0.0
            raw_cont = analyze_pcm_continuity(bytes(raw_pcm))
            spk_cont = analyze_pcm_continuity(bytes(captured)) if measure_speaker else None
            tts_profiles.append({
                "label": label,
                "chars": len(text),
                "ttfc_sse_ms": round(chunks[0][0], 1) if chunks else None,
                "first_audible_speaker_ms": round((first_spk - t_req) * 1000.0, 1) if first_spk else None,
                "speaker_minus_sse_ms": round((first_spk - t_req) * 1000.0 - chunks[0][0], 1) if (first_spk and chunks) else None,
                "sse_total_wall_ms": round(t_sse_done_ms, 1),
                "raw_audio_ms": round(total_audio_ms, 1),
                "overall_rtf": round(t_sse_done_ms / total_audio_ms, 3) if total_audio_ms else None,
                "stream_rtf": round(stream_wall_ms / stream_audio_ms, 3) if stream_audio_ms else None,
                "num_chunks": len(chunks),
                "chunk_dur_ms": summarize_numbers(durs),
                "iat_ms": summarize_numbers(iats),
                "chunks_slower_than_realtime": sum(
                    1 for i in range(1, len(chunks)) if (chunks[i][0] - chunks[i - 1][0]) > chunks[i - 1][1]
                ),
                "sim_prebuf_0ms": simulate_playhead_underruns(chunks, 0.0),
                "sim_prebuf_640ms": simulate_playhead_underruns(chunks, 640.0),
                "sim_prebuf_960ms": simulate_playhead_underruns(chunks, 960.0),
                "chunks_arr_dur_ms": [[round(a, 1), round(d, 1)] for a, d in chunks],
                "raw_pcm": {k: v for k, v in raw_cont.items()
                            if k not in ("starvation_zero_gaps", "acoustic_pauses", "combined_audible_gaps")},
                "speaker_pcm": ({k: v for k, v in spk_cont.items()
                                 if k not in ("starvation_zero_gaps", "acoustic_pauses", "combined_audible_gaps")}
                                if spk_cont else None),
            })

        mem_after = proc_mem_mib(proc.pid)
        cpu_end = read_cpu_ticks()
        q_s = milestones.get("qwen_tts_start_s")
        c_s = milestones.get("cohere_start_s")
        g_s = milestones.get("gemma_start_s")
        g_d = milestones.get("gemma_done_s")
        return {
            "cache_mode": cache_mode,
            "host_cpu_busy_pct": cpu_busy_pct(cpu_start, cpu_end),
            "loadavg_before": load_before,
            "loadavg_after": read_loadavg(),
            "page_cache_before": cache_before,
            "page_cache_after": page_cache_residency(),
            "startup": {
                "bind_s": bind_s,
                "qwen_tts_load_s": round(c_s - q_s, 3) if (q_s is not None and c_s is not None) else None,
                "cohere_load_s": round(g_s - c_s, 3) if (c_s is not None and g_s is not None) else None,
                "gemma_load_s": round(g_d - g_s, 3) if (g_s is not None and g_d is not None) else None,
                "ready_s": ready_s,
                "warnings": warnings,
                "mem_after_load_mib": mem_load,
                "mem_after_tts_mib": mem_after,
            },
            "tts_cases": tts_profiles,
            "flm_tts_logs": flm_tts_lines,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        th.join(timeout=2)


def check_e2e_recall(results_by_group, verify_queue):
    """Report every expected reply, including missing clips and verifier failures."""
    verifier_error = "ASR verifier returned no result"
    try:
        verified = verify_clips_with_asr(verify_queue)
    except (OSError, RuntimeError, sp.SubprocessError, http.client.HTTPException, ValueError) as exc:
        verified = {}
        verifier_error = f"ASR verification failed ({type(exc).__name__})"

    recall_turns = [(t["id"], t["expect_word"]) for t in E2E_TURNS if t["expect_word"]]
    results = {}
    for sessions in results_by_group.values():
        for session in sessions:
            checks = {}
            for turn_id, expected in recall_turns:
                key = f"{session['session_tag']}:{turn_id}"
                if key in verified:
                    checks[key] = verified[key]
                else:
                    reason = verifier_error if key in verify_queue else "No successful reply to verify"
                    checks[key] = {"transcript": None, "expected_substring": expected,
                                   "matched": False, "error": reason}
            session["recall_verified"] = bool(checks) and all(check["matched"] for check in checks.values())
            results.update(checks)
    return results


def format_cache(cache):
    if cache["sample_count"] == 0:
        return "unsampled"
    return f"{cache['overall_pct']}% ({cache['resident_samples']}/{cache['sample_count']})"


def run_private_e2e(cfg):
    from Xlib import XK, display

    connection = display.Display()
    XK.load_keysym_group("xf86")
    keys = [connection.keysym_to_keycode(XK.string_to_keysym(name))
            for name in ("Alt_L", "Super_L", "Shift_L", "XF86_TouchpadOff")]
    keys[-1] = keys[-1] or connection.keysym_to_keycode(XK.string_to_keysym("F23"))
    if not all(keys):
        raise RuntimeError("Missing Copilot key on Xvfb")

    clips = [synth_question_pcm(t["question"]) for t in E2E_TURNS]
    apps = [("target", Path(cfg["app"]))]
    if cfg.get("compare_app"):
        apps = [("baseline", Path(cfg["compare_app"])), ("candidate", Path(cfg["app"]))]
        if cfg.get("candidate_first"):
            apps = apps[::-1]

    cache_modes = ["cold", "hot"] if cfg["cache_mode"] == "both" else [cfg["cache_mode"]]
    results_by_group = {}
    verify_queue = {} if cfg.get("verify_recall") else None

    with audio_graph(need_mic=True), NotificationSpy() as spy, cpu_stress(cfg["stress_cpu"]):
        for mode in cache_modes:
            if mode == "hot" and not cfg.get("no_warmup"):
                # Warm the OS page cache immediately before the hot-file group.
                run_e2e_session(apps[0][1], mode, clips[:1], connection, keys, spy)
            for run in range(1, cfg["runs"] + 1):
                ordered_apps = apps if run % 2 else apps[::-1]
                order = [label for label, _ in ordered_apps]
                for position, (label, app_dir) in enumerate(ordered_apps, 1):
                    gkey = f"{label}:{mode}"
                    session_tag = f"{gkey}#r{run}"
                    sess = run_e2e_session(
                        app_dir, mode, clips, connection, keys, spy,
                        verify_queue=verify_queue, session_tag=session_tag,
                    )
                    sess["run"] = run
                    sess["label"] = label
                    sess["session_tag"] = session_tag
                    sess["pair_order"] = order
                    sess["position_in_pair"] = position
                    results_by_group.setdefault(gkey, []).append(sess)
                    t1 = sess["turns"][0]
                    t4 = sess["turns"][3]
                    t6 = sess["turns"][5]
                    print(
                        f"[{gkey} run {run}/{cfg['runs']}, position {position}/{len(order)}] "
                        f"timing_ok={sess['all_turns_ok']} cpu={sess['host_cpu_busy_pct']}% "
                        f"cache_before={format_cache(sess['page_cache_before'])} "
                        f"cache_after={format_cache(sess['page_cache_after'])} "
                        f"t1_first={t1['release_to_first_audible_s']}s "
                        f"long_starv={t4['continuity']['starvation_total_ms']}ms "
                        f"({t4['continuity']['starvation_gap_count']} gaps, max {t4['continuity']['starvation_max_ms']}ms) "
                        f"barge_stop={t6['interrupt_to_last_audible_ms']}ms",
                        file=sys.stderr, flush=True,
                    )
    connection.close()

    recall_checks = check_e2e_recall(results_by_group, verify_queue) if verify_queue is not None else None
    report = {
        "mode": "e2e",
        "config": cfg,
        "host": collect_host_metadata(Path(__file__).resolve().parents[1]),
        "groups": {
            gkey: {
                "summary": summarize_e2e_sessions(sessions),
                "sessions": sessions,
            }
            for gkey, sessions in results_by_group.items()
        },
        "recall_verification": recall_checks,
    }
    Path(cfg["result_file"]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def run_private_backend(cfg):
    cache_modes = ["cold", "hot"] if cfg["cache_mode"] == "both" else [cfg["cache_mode"]]
    runs_by_mode = {}
    with audio_graph(need_mic=False), cpu_stress(cfg["stress_cpu"]):
        for mode in cache_modes:
            for run_idx in range(cfg["runs"]):
                rec = run_backend_profile_once(mode, measure_speaker=not cfg.get("no_speaker"))
                rec["run"] = run_idx + 1
                runs_by_mode.setdefault(mode, []).append(rec)
                st = rec["startup"]
                c0 = rec["tts_cases"][0]
                c1 = rec["tts_cases"][1]
                print(
                    f"[backend:{mode} run {run_idx + 1}/{cfg['runs']}] "
                    f"cpu={rec['host_cpu_busy_pct']}% cache0={rec['page_cache_before']['overall_pct']}% "
                    f"ready={st['ready_s']}s (tts={st['qwen_tts_load_s']}s asr={st['cohere_load_s']}s llm={st['gemma_load_s']}s) "
                    f"tts1_ttfc={c0['ttfc_sse_ms']}ms med_rtf={c1['stream_rtf']} "
                    f"med_spk_starv={c1['speaker_pcm']['starvation_total_ms'] if c1['speaker_pcm'] else 'n/a'}ms",
                    file=sys.stderr, flush=True,
                )

    summaries = {}
    for mode, items in runs_by_mode.items():
        case_summaries = {}
        for idx, (label, _) in enumerate(BACKEND_TTS_CASES):
            cases = [it["tts_cases"][idx] for it in items]
            case_summaries[label] = {
                "ttfc_sse_ms": summarize_numbers([c["ttfc_sse_ms"] for c in cases]),
                "first_audible_speaker_ms": summarize_numbers([c["first_audible_speaker_ms"] for c in cases]),
                "speaker_minus_sse_ms": summarize_numbers([c["speaker_minus_sse_ms"] for c in cases]),
                "stream_rtf": summarize_numbers([c["stream_rtf"] for c in cases]),
                "overall_rtf": summarize_numbers([c["overall_rtf"] for c in cases]),
                "sim_prebuf_0ms_stall_ms": summarize_numbers([c["sim_prebuf_0ms"]["total_stall_ms"] for c in cases]),
                "sim_prebuf_0ms_count": summarize_numbers([c["sim_prebuf_0ms"]["underrun_count"] for c in cases]),
                "speaker_starvation_ms": summarize_numbers([c["speaker_pcm"]["starvation_total_ms"] for c in cases if c["speaker_pcm"]]),
                "speaker_starvation_max_ms": summarize_numbers([c["speaker_pcm"]["starvation_max_ms"] for c in cases if c["speaker_pcm"]]),
                "speaker_starvation_count": summarize_numbers([c["speaker_pcm"]["starvation_gap_count"] for c in cases if c["speaker_pcm"]]),
                "raw_pcm_starvation_count": summarize_numbers([c["raw_pcm"]["starvation_gap_count"] for c in cases]),
                "raw_pcm_acoustic_pause_ms": summarize_numbers([c["raw_pcm"]["acoustic_pause_total_ms"] for c in cases]),
            }
        summaries[mode] = {
            "runs": len(items),
            "host_cpu_busy_pct": summarize_numbers([it["host_cpu_busy_pct"] for it in items]),
            "ready_s": summarize_numbers([it["startup"]["ready_s"] for it in items]),
            "qwen_tts_load_s": summarize_numbers([it["startup"]["qwen_tts_load_s"] for it in items]),
            "cohere_load_s": summarize_numbers([it["startup"]["cohere_load_s"] for it in items]),
            "gemma_load_s": summarize_numbers([it["startup"]["gemma_load_s"] for it in items]),
            "tts_cases": case_summaries,
        }

    report = {
        "mode": "backend",
        "server_processes": 1,
        "config": cfg,
        "host": collect_host_metadata(Path(__file__).resolve().parents[1]),
        "summaries": summaries,
        "runs": runs_by_mode,
    }
    Path(cfg["result_file"]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def print_e2e_summary(report):
    print(f"=== Copilot Voice E2E Benchmark ({report['host']['flm_version']}, "
          f"stress_cpu={report['config']['stress_cpu']}) ===")
    for gkey, gdata in report["groups"].items():
        s = gdata["summary"]
        cpu = s["host_cpu_busy_pct"]["median"] if s["host_cpu_busy_pct"] else None
        print(f"\nGroup: {gkey} (sessions={s['session_count']}, all_ok={s['all_sessions_ok']}, median_cpu={cpu}%)")
        print(f"{'Turn':24s} {'FirstAud(s)':>11s} {'MicRdy(s)':>9s} {'Span(ms)':>9s} "
              f"{'Starv(ms)':>10s} {'StarvCnt':>8s} {'MaxStv':>8s} {'Acoust(ms)':>10s} {'Barge(ms)':>9s}")
        for spec in E2E_TURNS:
            ts = s["turns"].get(spec["id"])
            if not ts:
                continue
            def med(k):
                v = ts.get(k)
                return f"{v['median']:.3f}" if v and isinstance(v["median"], (int, float)) else "-"
            def med1(k):
                v = ts.get(k)
                return f"{v['median']:.1f}" if v and isinstance(v["median"], (int, float)) else "-"
            print(
                f"{spec['id']:24s} {med('release_to_first_audible_s'):>11s} "
                f"{med('mic_ready_s'):>9s} {med1('active_span_ms'):>9s} "
                f"{med1('starvation_total_ms'):>10s} {med1('starvation_gap_count'):>8s} "
                f"{med1('starvation_max_ms'):>8s} {med1('acoustic_pause_total_ms'):>10s} "
                f"{med1('interrupt_to_last_audible_ms'):>9s}"
            )
    if report["recall_verification"] is not None:
        checks = report["recall_verification"]
        matched = sum(check["matched"] for check in checks.values())
        print(f"\nSpoken recall verification: {matched}/{len(checks)} matched")


def print_backend_summary(report):
    print(f"=== Single-process FastFlowLM diagnostic ({report['host']['flm_version']}, "
          f"stress_cpu={report['config']['stress_cpu']}) ===")
    for mode, s in report["summaries"].items():
        print(
            f"\nMode: {mode} (runs={s['runs']}, median_cpu={s['host_cpu_busy_pct']['median']}%) "
            f"ready={s['ready_s']['median']:.3f}s "
            f"[tts={s['qwen_tts_load_s']['median']:.3f}s, "
            f"asr={s['cohere_load_s']['median']:.3f}s, "
            f"llm={s['gemma_load_s']['median']:.3f}s]"
        )
        print(f"{'Case':22s} {'SSE_TTFC':>9s} {'Spk_TTFA':>9s} {'StreamRTF':>9s} "
              f"{'SimStall':>9s} {'SpkStarv':>9s} {'SpkCnt':>7s} {'RawZero':>8s} {'AcoustMs':>9s}")
        for label, _ in BACKEND_TTS_CASES:
            c = s["tts_cases"][label]
            def m(k, fmt="{:.1f}"):
                v = c.get(k)
                return fmt.format(v["median"]) if v else "-"
            print(
                f"{label:22s} {m('ttfc_sse_ms'):>9s} {m('first_audible_speaker_ms'):>9s} "
                f"{m('stream_rtf', '{:.3f}'):>9s} {m('sim_prebuf_0ms_stall_ms'):>9s} "
                f"{m('speaker_starvation_ms'):>9s} {m('speaker_starvation_count'):>7s} "
                f"{m('raw_pcm_starvation_count'):>8s} {m('raw_pcm_acoustic_pause_ms'):>9s}"
            )


def launch_isolated(mode, cfg):
    workspace = tempfile.mkdtemp(prefix="copilot-speech-bench-")
    try:
        Path(workspace, "isolated-copilot-benchmark").touch()
        result_file = Path(workspace) / "result.json"
        cfg["result_file"] = str(result_file)
        cfg_file = Path(workspace) / "config.json"
        cfg_file.write_text(json.dumps(cfg), encoding="utf-8")

        env = dict(
            os.environ,
            XDG_RUNTIME_DIR=workspace,
            XDG_CONFIG_HOME=workspace,
            XDG_STATE_HOME=workspace,
            PULSE_SERVER=f"unix:{workspace}/pulse/native",
            GIO_USE_VFS="local",
            GVFS_DISABLE_FUSE="1",
        )
        for key in (
            "NOTIFY_SOCKET", "PIPEWIRE_REMOTE", "PIPEWIRE_RUNTIME_DIR", "DISPLAY",
            "PULSE_SINK", "PULSE_SOURCE", "PIPEWIRE_CONFIG_DIR", "PIPEWIRE_CONFIG_NAME",
            "WIREPLUMBER_CONFIG_DIR", "WIREPLUMBER_DATA_DIR", "PIPEWIRE_CORE",
        ):
            env.pop(key, None)

        cmd = ["dbus-run-session", "--"]
        if mode == "e2e":
            cmd.extend(["xvfb-run", "-a"])
        cmd.extend([sys.executable, __file__, "--_private", mode, str(cfg_file)])
        sp.run(cmd, env=env, check=True)
        return json.loads(result_file.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    e2e = sub.add_parser("e2e", help="End-to-end black-box benchmark via X11 + isolated PipeWire")
    e2e.add_argument("--runs", type=int, default=3, help="Sessions per cache mode (default: 3)")
    e2e.add_argument("--cache-mode", choices=("cold", "hot", "both"), default="hot")
    e2e.add_argument("--app", type=Path, default=Path(__file__).resolve().parents[1] / "copilot")
    e2e.add_argument("--compare-app", type=Path, default=None,
                     help="Baseline Copilot directory for alternating A/B and B/A pairs")
    e2e.add_argument("--candidate-first", action="store_true",
                     help="Start each cache mode with the candidate first in its initial comparison pair")
    e2e.add_argument("--stress-cpu", type=int, default=0,
                     help="Extra CPU contender workers for controlled under-load testing")
    e2e.add_argument("--verify-recall", action="store_true",
                     help="Back-transcribe recorded recall replies after timed sessions")
    e2e.add_argument("--no-warmup", action="store_true",
                     help="Skip the untimed warmup turn before hot-cache sessions")
    e2e.add_argument("--output", type=Path, default=None, help="Optional JSON output path")

    be = sub.add_parser("backend", help="Single-process FastFlowLM startup and speech diagnostic")
    be.add_argument("--runs", type=int, default=3, help="Runs per cache mode (default: 3)")
    be.add_argument("--cache-mode", choices=("cold", "hot", "both"), default="both")
    be.add_argument("--stress-cpu", type=int, default=0)
    be.add_argument("--no-speaker", action="store_true",
                    help="Profile SSE chunks only without pacat/PipeWire speaker capture")
    be.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 3 and argv[0] == "--_private":
        mode = argv[1]
        cfg = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        if mode == "e2e":
            run_private_e2e(cfg)
        elif mode == "backend":
            run_private_backend(cfg)
        else:
            raise SystemExit(f"Unknown private mode: {mode}")
        return 0

    args = build_parser().parse_args(argv)
    if args.runs < 1:
        raise SystemExit("--runs must be >= 1")
    if args.stress_cpu < 0:
        raise SystemExit("--stress-cpu must be >= 0")

    cfg = {
        "runs": args.runs,
        "cache_mode": args.cache_mode,
        "stress_cpu": args.stress_cpu,
    }
    if args.command == "e2e":
        cfg["app"] = str(args.app.resolve())
        cfg["compare_app"] = str(args.compare_app.resolve()) if args.compare_app else None
        if args.candidate_first and not cfg["compare_app"]:
            raise SystemExit("--candidate-first requires --compare-app")
        cfg["candidate_first"] = args.candidate_first
        cfg["verify_recall"] = args.verify_recall
        cfg["no_warmup"] = args.no_warmup
    else:
        cfg["no_speaker"] = args.no_speaker

    report = launch_isolated(args.command, cfg)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.command == "e2e":
        print_e2e_summary(report)
        if args.verify_recall:
            checks = report["recall_verification"]
            return int(not checks or not all(check["matched"] for check in checks.values()))
    else:
        print_backend_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
