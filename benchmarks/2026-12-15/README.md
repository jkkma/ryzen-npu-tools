# Ryzen NPU Tools benchmarks · 15 December 2026

[Raw results](bench_results.json) · [SHA-256 checksum](SHA256SUMS) · [Project overview](../../README.md#benchmarks)

This snapshot covers **85 timed runs across 11 workloads** on an AMD Ryzen AI 9 365 (XDNA 2) running Linux Mint 22.3, XRT 2.25 and FastFlowLM 1.0.16. The tables show medians in seconds. Total times include CLI startup and exit.

Each cell represents three runs, except for the two warm 12.4-second transcription results, which each represent five. A dash means that combination was not measured.

## Transcription

| Recording | File cache | Baseline (s) | One-shot (s) | First call (s) | Warm (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 12.4 s WAV | Cold | 2.5471 | 1.7385 | 1.6497 | — |
| 12.4 s WAV | Hot | 1.7431 | 1.6613 | — | 0.3836 |
| 12.4 s M4A | Hot | 1.7600 | — | — | 0.4358 |
| 65.3 s M4A | Hot | 2.5463 | 2.4068 | — | 1.2465 |
| 196 s WAV | Hot | 3.4577 | 3.3031 | — | 2.0820 |

The [main README](../../README.md#benchmarks) compares **one-shot** with **warm** calls using the same updated CLI and a hot file cache. The baseline column records the earlier CLI, which started a fresh Cohere process for every call.

- **One-shot** starts and stops Cohere for each request (`NPU_TRANSCRIBE_IDLE_SECONDS=0`).
- **First call** starts Cohere and leaves it available for another request.
- **Warm** reuses the loaded Cohere process after an untimed call. Each request transcribes the audio again.

All recordings used synthetic speech. The 65.3-second M4A used `-l en -f verbose_json`. The other cases used plain text. Transcript text matched across the measured modes for each recording.

## Questions about recordings

Both `--ask` cases used the 12.4-second M4A and the question “When and where does the review start?” The times include transcription and Gemma's answer. Gemma started afresh for every call.

| File cache | Baseline (s) | Updated, fresh Cohere (s) | Updated, warm Cohere (s) |
| --- | ---: | ---: | ---: |
| Cold | 11.2753 | 6.3198 | — |
| Hot | 6.9311 | 6.3208 | 5.2782 |

## Gemma text and vision

These measurements predate the current multi-turn chat client. Both versions used FastFlowLM's native chat interface with a 32,768-token context. Each run started a new process, submitted one prompt and exited. Model loading is included in total time.

| Prompt | File cache | Baseline total (s) | Updated total (s) | Baseline load (s) | Updated load (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Short arithmetic | Cold | 7.5189 | 4.3766 | 5.97 | 2.87 |
| Short arithmetic | Hot | 4.4110 | 4.2856 | 2.80 | 2.76 |
| Long log summary | Hot | 6.4258 | 6.2624 | 2.80 | 2.76 |
| Read a 1080p screenshot | Hot | 6.8249 | 6.7146 | 2.78 | 2.76 |

## Reading the data

- **Models** — `gemma4-it:e4b` and `cohere-transcribe2:nano` stayed the same across the baseline and updated launchers.
- **File cache** — Before cold runs, the harness asked Linux to evict the relevant weight and tokenizer files with `POSIX_FADV_DONTNEED`. Hot runs used previously accessed files. File caching is independent of whether a model process is still running.
- **Samples** — Each JSON case groups results by launcher and mode. For example, `tr_hot_short_wav.after_warm.wall_s.samples` contains the five timings behind the 384 ms figure. Each metric includes the sample count, minimum, maximum, mean and median.
- **Gemma metrics** — `load_s` measures model loading in seconds, `ttft_ms` measures time to the first token in milliseconds, and `prefill_tps` and `decode_tps` report tokens per second.

Run `sha256sum -c SHA256SUMS` in this directory to verify the original JSON. The [local comparison instructions](../../docs/usage.md#compare-transcription-modes) show how to compare one-shot and warm calls with your own recording.
