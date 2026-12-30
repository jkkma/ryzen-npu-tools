"""Unit tests for the Copilot Voice speech benchmark harness."""

import array
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch


BENCH_PATH = Path(__file__).resolve().parents[1] / "benchmarks/voice_speech_bench.py"


def load_bench():
    spec = importlib.util.spec_from_file_location("voice_speech_bench", BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_bench()


def tone_pcm(ms, amplitude=4000, freq_hz=440.0, rate=24000):
    n = int(round(rate * ms / 1000.0))
    samples = array.array(
        "h",
        (int(amplitude * math.sin(2.0 * math.pi * freq_hz * i / rate)) for i in range(n)),
    )
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def quiet_noise_pcm(ms, amplitude=35, rate=24000):
    """Non-zero quiet room-tone / vocoder floor (below active RMS, above zero tolerance)."""
    n = int(round(rate * ms / 1000.0))
    samples = array.array("h", (amplitude if (i % 2 == 0) else -amplitude for i in range(n)))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def digital_zero_pcm(ms, rate=24000):
    return bytes(int(round(rate * ms / 1000.0)) * 2)


class ContinuityAnalysisTests(unittest.TestCase):
    def test_distinguishes_starvation_zeros_from_punctuation_silence(self):
        # Leading zero (80 ms, like Qwen3-TTS start) + speech (400 ms)
        # + punctuation silence (300 ms non-zero low noise) + speech (400 ms)
        # + PipeWire underrun (120 ms exact zeros) + speech (400 ms) + trailing zero (100 ms)
        pcm = (
            digital_zero_pcm(80)
            + tone_pcm(400)
            + quiet_noise_pcm(300)
            + tone_pcm(400)
            + digital_zero_pcm(120)
            + tone_pcm(400)
            + digital_zero_pcm(100)
        )
        res = bench.analyze_pcm_continuity(pcm)
        # Leading & trailing zeros must NOT count as internal starvation.
        self.assertEqual(res["first_active_ms"], 80)
        self.assertEqual(res["active_span_ms"], 1620.0)
        self.assertEqual(res["starvation_gap_count"], 1)
        self.assertEqual(res["starvation_gap_ge50ms_count"], 1)
        self.assertEqual(res["starvation_gap_ge150ms_count"], 0)
        self.assertAlmostEqual(res["starvation_total_ms"], 120.0, delta=2.0)
        self.assertAlmostEqual(res["starvation_max_ms"], 120.0, delta=2.0)
        # Punctuation silence must be classified separately from starvation zeros.
        self.assertEqual(res["acoustic_pause_count"], 1)
        self.assertAlmostEqual(res["acoustic_pause_total_ms"], 300.0, delta=10.0)
        # Combined audible gaps capture both (300 ms + 120 ms).
        self.assertEqual(res["audible_gap_ge50ms_count"], 2)
        self.assertEqual(res["audible_gap_ge150ms_count"], 1)
        self.assertAlmostEqual(res["audible_gap_total_ms"], 420.0, delta=20.0)

    def test_starvation_adjacent_to_punctuation_pause_does_not_double_count(self):
        pcm = (
            tone_pcm(300)
            + quiet_noise_pcm(200)
            + digital_zero_pcm(80)
            + tone_pcm(300)
        )
        res = bench.analyze_pcm_continuity(pcm)
        self.assertEqual(res["starvation_gap_count"], 1)
        self.assertAlmostEqual(res["starvation_total_ms"], 80.0, delta=2.0)
        self.assertEqual(res["acoustic_pause_count"], 1)
        self.assertAlmostEqual(res["acoustic_pause_total_ms"], 200.0, delta=10.0)
        self.assertEqual(res["audible_gap_ge50ms_count"], 1)
        self.assertAlmostEqual(res["audible_gap_total_ms"], 280.0, delta=20.0)

    def test_clean_continuous_speech_has_zero_gaps(self):
        pcm = digital_zero_pcm(80) + tone_pcm(1500) + digital_zero_pcm(40)
        res = bench.analyze_pcm_continuity(pcm)
        self.assertEqual(res["starvation_gap_count"], 0)
        self.assertEqual(res["starvation_total_ms"], 0.0)
        self.assertEqual(res["acoustic_pause_count"], 0)
        self.assertEqual(res["audible_gap_ge50ms_count"], 0)

    def test_empty_or_silent_buffer_returns_zero_span(self):
        for buf in (b"", digital_zero_pcm(200), quiet_noise_pcm(200)):
            res = bench.analyze_pcm_continuity(buf)
            self.assertEqual(res["active_span_ms"], 0.0)
            self.assertEqual(res["starvation_gap_count"], 0)
            self.assertIsNone(res["first_active_ms"])


class PlayheadSimulationTests(unittest.TestCase):
    def test_realtime_stream_has_no_underruns(self):
        chunks = [(500.0, 320.0), (760.0, 320.0), (1020.0, 320.0), (1280.0, 320.0)]
        sim = bench.simulate_playhead_underruns(chunks, prebuffer_ms=0.0)
        self.assertEqual(sim["underrun_count"], 0)
        self.assertEqual(sim["total_stall_ms"], 0.0)

    def test_slower_than_realtime_stream_quantifies_stalls_and_prebuffer_effect(self):
        chunks = [(500.0, 320.0), (880.0, 320.0), (1260.0, 320.0), (1640.0, 320.0)]
        sim0 = bench.simulate_playhead_underruns(chunks, prebuffer_ms=0.0)
        self.assertEqual(sim0["underrun_count"], 3)
        self.assertAlmostEqual(sim0["total_stall_ms"], 180.0, delta=0.5)
        self.assertAlmostEqual(sim0["max_stall_ms"], 60.0, delta=0.5)

        sim640 = bench.simulate_playhead_underruns(chunks, prebuffer_ms=640.0)
        self.assertEqual(sim640["play_start_ms"], 880.0)
        self.assertEqual(sim640["underrun_count"], 0)


class NotificationStageTests(unittest.TestCase):
    def test_extracts_stage_timings_and_detects_errors(self):
        events = [
            (10.0, "Listening · release Copilot to ask Gemma"),
            (12.0, "Loading local voice models"),
            (15.5, "Transcribing your question"),
            (15.8, "Gemma is thinking"),
            (17.9, "Gemma is speaking · Alt + tap Copilot to stop"),
            (21.0, "Hold Alt + Copilot to ask a follow-up"),
        ]
        st = bench.extract_stage_timings(events, release_ts=12.0, first_audible_ts=18.6)
        self.assertTrue(st["saw_starting_stage"])
        self.assertAlmostEqual(st["release_to_transcribing_s"], 3.5, delta=0.01)
        self.assertAlmostEqual(st["transcribing_s"], 0.3, delta=0.01)
        self.assertAlmostEqual(st["thinking_to_speaking_notify_s"], 2.1, delta=0.01)
        self.assertAlmostEqual(st["speaking_notify_to_first_audible_s"], 0.7, delta=0.01)
        self.assertEqual(st["errors"], [])

        err_events = [(20.0, "Gemma could not finish · try a shorter question")]
        err_st = bench.extract_stage_timings(err_events, release_ts=19.9, first_audible_ts=None)
        self.assertEqual(len(err_st["errors"]), 1)


class SummaryStatsTests(unittest.TestCase):
    def test_summarize_numbers_handles_p95_and_nones(self):
        s = bench.summarize_numbers([1.0, None, 2.0, 3.0, 4.0, 10.0])
        self.assertEqual(s["n"], 5)
        self.assertEqual(s["min"], 1.0)
        self.assertEqual(s["median"], 3.0)
        self.assertEqual(s["max"], 10.0)
        self.assertEqual(s["p95"], 10.0)
        self.assertIsNone(bench.summarize_numbers([None]))

class ComparisonOrderTests(unittest.TestCase):
    def test_alternates_in_each_cache_mode_without_relabeling_apps(self):
        xlib = Mock()
        xlib.display.Display.return_value.keysym_to_keycode.return_value = 201
        cache = {"sample_count": 7, "resident_samples": 1, "overall_pct": 14.3}

        def session(_app, _mode, _clips, *_args, **_kwargs):
            return {
                "all_turns_ok": True,
                "host_cpu_busy_pct": 10.0,
                "page_cache_before": cache,
                "page_cache_after": cache,
                "turns": [
                    {"id": spec["id"], "turn": n, "interrupted": spec["interrupt"],
                     "ok": True, "mic_ready_s": 0.1,
                     "release_to_first_audible_s": 1.0, "release_to_last_audible_s": 2.0,
                     "interrupt_to_last_audible_ms": 10.0,
                     "stages": bench.extract_stage_timings([], 0, None),
                     "continuity": bench.analyze_pcm_continuity(b"")}
                    for n, spec in enumerate(bench.E2E_TURNS, 1)
                ],
            }

        with TemporaryDirectory() as temp, ExitStack() as stack:
            result_file = Path(temp) / "result.json"
            stack.enter_context(patch.dict(sys.modules, Xlib=xlib))
            for attr in ("audio_graph", "NotificationSpy", "cpu_stress"):
                stack.enter_context(patch.object(bench, attr, return_value=nullcontext(Mock())))
            stack.enter_context(patch.object(bench, "collect_host_metadata", return_value={}))
            stack.enter_context(patch.object(bench, "synth_question_pcm", return_value=b"fixture"))
            run = stack.enter_context(patch.object(bench, "run_e2e_session", side_effect=session))
            progress = stack.enter_context(redirect_stderr(io.StringIO()))
            config = {"app": "/candidate", "compare_app": "/baseline", "cache_mode": "both",
                      "runs": 3, "stress_cpu": 0, "result_file": str(result_file)}
            with self.subTest(candidate_first=False):
                bench.run_private_e2e(config)
                calls = [(args[0].name, args[1], len(args[2])) for args, _ in run.call_args_list]
                turns = len(bench.E2E_TURNS)
                order = ["baseline", "candidate", "candidate", "baseline", "baseline", "candidate"]
                self.assertEqual(calls, [(app, "cold", turns) for app in order]
                                 + [("baseline", "hot", 1)] + [(app, "hot", turns) for app in order])
                candidate = json.loads(result_file.read_text())["groups"]["candidate:cold"]["sessions"]
                self.assertEqual([s["position_in_pair"] for s in candidate], [2, 1, 2])
                self.assertEqual(candidate[1]["pair_order"], ["candidate", "baseline"])
                self.assertEqual(candidate[1]["session_tag"], "candidate:cold#r2")
                self.assertIn("cache_before=14.3% (1/7)", progress.getvalue())
            with self.subTest(candidate_first=True):
                run.reset_mock()
                bench.run_private_e2e(dict(config, candidate_first=True, runs=2, no_warmup=True))
                calls = [(args[0].name, args[1]) for args, _ in run.call_args_list]
                order = ["candidate", "baseline", "baseline", "candidate"]
                self.assertEqual(calls, [(app, mode) for mode in ("cold", "hot") for app in order])

    def test_no_page_samples_are_reported_as_unsampled(self):
        cache = bench.page_cache_residency([])
        self.assertEqual(cache["sample_count"], 0)
        self.assertEqual(cache["per_model_sample_count"], {})
        self.assertEqual(bench.format_cache(cache), "unsampled")


class RecallVerificationTests(unittest.TestCase):
    def test_mismatch_missing_clip_and_missing_asr_result_are_visible(self):
        session = {"session_tag": "target:cold#r1", "all_turns_ok": True,
                   "host_cpu_busy_pct": 10.0, "turns": []}
        groups = {"target:cold": [session]}
        missed_word = "target:cold#r1:cold_short_fact"
        no_result = "target:cold#r1:warm_short_recall"
        missing_clip = "target:cold#r1:post_interrupt_recall"
        queue = {missed_word: (b"reply", "purple"), no_result: (b"reply", "purple")}
        mismatch = {"transcript": "blue", "expected_substring": "purple", "matched": False}

        with patch.object(bench, "verify_clips_with_asr", return_value={missed_word: mismatch}):
            checks = bench.check_e2e_recall(groups, queue)
        self.assertEqual(checks[missed_word], mismatch)
        self.assertEqual(checks[no_result]["error"], "ASR verifier returned no result")
        self.assertEqual(checks[missing_clip]["error"], "No successful reply to verify")
        self.assertTrue(session["all_turns_ok"])
        summary = bench.summarize_e2e_sessions([session])
        self.assertFalse(summary["all_sessions_ok"])

        report = {"host": {"flm_version": "fixture"}, "config": {"stress_cpu": 0},
                  "groups": {"target:cold": {"summary": summary}},
                  "recall_verification": checks}
        with patch.object(bench, "launch_isolated", return_value=report), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(bench.main(["e2e", "--verify-recall"]), 1)
        self.assertIn("all_ok=False", out.getvalue())
        self.assertIn("0/3 matched", out.getvalue())

    def test_verifier_failure_retains_expected_reply_records(self):
        session = {"session_tag": "target:hot#r1"}
        key = "target:hot#r1:post_interrupt_recall"
        groups = {"target:hot": [session]}
        with patch.object(bench, "verify_clips_with_asr", side_effect=TimeoutError):
            checks = bench.check_e2e_recall(groups, {key: (b"reply", "purple")})
        self.assertEqual(len(checks), 3)
        self.assertEqual(checks[key]["error"], "ASR verification failed (TimeoutError)")
        self.assertFalse(session["recall_verified"])


if __name__ == "__main__":
    unittest.main()
