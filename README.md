# Ryzen NPU Tools

Ask questions about a meeting recording, explain an error on screen, or dictate into a Linux app. Once the models are installed, the tools run offline on the neural processing unit (NPU) in supported AMD Ryzen AI processors.

![Triple-tap Copilot and select the terminal error “bash: ./deploy.sh: Permission denied” to get a local plain-English explanation](docs/copilot.svg)

[Get started](docs/setup.md) · [Usage and configuration](docs/usage.md) · [Benchmarks](#benchmarks) · [How it works](#how-it-works)

## From recording to answer

```console
$ npu-transcribe meeting.m4a
The budget was approved. The next meeting is on Friday at 10 in the morning.

$ npu-transcribe --ask "When is the next meeting? Give only the day and time." meeting.m4a
Friday at 10 in the morning
```

Cohere Transcribe 2 Nano transcribes the recording, then Gemma 4 E4B answers from the transcript. You can also produce plain text, subtitles, or JSON with [`npu-transcribe`](docs/usage.md#transcribe), or use [`npu-gemma`](docs/usage.md#chat) for multi-turn chat with screenshots, text files, and audio.

## Benchmarks

### Transcription

On a **Ryzen AI 9 365**, reusing a loaded transcription model reduced median command time for a 12.4-second WAV from **1.661 s to 0.384 s**. The default supervisor keeps Cohere loaded for 60 seconds after a request. Every call still transcribes the recording again.

| Synthetic recording | Start and stop model | Reuse loaded model | Time saved |
| --- | ---: | ---: | ---: |
| 12.4 s WAV | 1.661 s | 0.384 s | 77% |
| 65.3 s M4A | 2.407 s | 1.247 s | 48% |
| 196 s WAV | 3.303 s | 2.082 s | 37% |

Times include CLI startup and exit, with model weights already in the Linux file cache. Each median uses three runs, except the warm 12.4-second WAV with five. The M4A includes conversion and uses verbose JSON. Transcript text matched between the measured modes. Measurements were made on Linux Mint 22.3 with XRT 2.25 and FastFlowLM 1.0.16.

[Full benchmark report and raw data](benchmarks/2026-12-15/README.md) · [Compare modes on your own recording](docs/usage.md#compare-transcription-modes)

### Copilot voice latency

For short follow-ups and longer explanations, median time from releasing Copilot to the first audible reply fell from **5.027 s to 2.373 s (53%)** across six turns per version. Copilot now lets Gemma use multiple CPU cores for prompt processing and keeps the models loaded when you interrupt a reply.

| Voice turn | Before | After | Time saved |
| --- | ---: | ---: | ---: |
| First question in a fresh session | 14.606 s | 6.777 s | 54% |
| Short follow-up | 4.535 s | 2.092 s | 54% |
| Longer explanation | 5.304 s | 2.551 s | 52% |
| Counting aloud before interruption | 4.663 s | 2.018 s | 57% |
| Follow-up after interrupting Gemma | 16.442 s | 1.655 s | 90% |

Each row shows the median of three matched sessions per version on a **Ryzen AI 9 365** with FastFlowLM 1.0.18. Both versions used the same synthetic questions, Cohere Transcribe 2 Nano, Gemma 4 E4B and Qwen3-TTS. A virtual PipeWire speaker captured the first audible output.

In a separate interruption test, the time from pressing **Alt + Copilot** to the last audible sample fell from **365 ms to 23 ms (94%)**.

Copilot now also loads the three models side by side while you speak and holds back a little speech before playing it. A later comparison with the version above measured the first question of a fresh conversation:

| First question | Conditions | Before | After | Time saved |
| --- | --- | ---: | ---: | ---: |
| 4.5 s long | Model files not in the Linux file cache | 7.83 s | 1.93 s | 75% |
| 4.5 s long | Shortly after an earlier conversation | 2.18 s | 1.85 s | 15% |
| 4.5 s long | Same, with six busy CPU workers | 5.22 s | 3.67 s | 30% |
| 1.9 s long | Model files not in the Linux file cache | 10.42 s | 4.30 s | 59% |
| 1.9 s long | Shortly after an earlier conversation | 4.56 s | 3.52 s | 23% |
| 1.9 s long | Same, with six busy CPU workers | 7.52 s | 5.76 s | 23% |

Each row shows medians of four fresh starts per version, with the optional [prefetch helper](docs/setup.md#install) installed. Uncached starts are slower without it. A shorter question leaves less time to load the models, so its answer takes longer. Shortly after an earlier conversation, about two-thirds of the model files were still cached. Error handling for an audio player that can't start changed after these measurements. Normal playback did not.

The same comparison ran seven-question conversations, four per version with the six busy workers and two per version without:

- **Pauses:** with the busy workers, 17 of 28 replies had playback gaps before, up to 148 ms long. None of 28 did after. Without them, neither version had gaps in 14 replies. Under heavier load, a long reply [can still pause](docs/usage.md#talk-to-gemma).
- **Follow-ups:** answers now start about 0.25 s later without load and 0.8 s later with the busy workers, because of the speech held back. In a later check with the busy workers, one long reply started about 3 s later.

[Measure voice latency on your machine](docs/usage.md#measure-voice-latency) · [Latency benchmark](benchmarks/voice_latency.py) · [Cold start and pause benchmark](benchmarks/voice_speech_bench.py)

## Copilot shortcuts

The optional integration for **Cinnamon on X11** adds shortcuts to a laptop's Copilot key. It uses the separately installed [NPU OCR](https://github.com/jkkma/npu-ocr) for selection and single-tap text recognition.

| Gesture | Action |
| --- | --- |
| Tap | Select text on screen and copy it with NPU OCR. |
| Double-tap | Translate a selected region between English and Spanish. |
| Triple-tap | Explain a selected error, chart, or code snippet. |
| Hold | Dictate from the microphone into the focused app when safe. |
| Ctrl + hold | Transcribe the default audio output to the clipboard. |
| Alt + hold | [Talk to Gemma](docs/usage.md#talk-to-gemma) and hear the answer through your speakers or headphones. |
| Alt + tap | Stop the reply and clear voice history. |
| Esc | Cancel a screen selection. |

For both voice shortcuts, hold **left Alt** before pressing **Copilot**. To interrupt Gemma and ask a follow-up, hold **Alt + Copilot** again while Gemma is speaking. Wait for **Listening**, then speak and release Copilot. Voice history clears automatically after **two minutes of inactivity**.

[Enable the integration](docs/setup.md#enable-the-copilot-key) or explore [gesture behavior and limits](docs/usage.md#copilot-key-on-cinnamon). The terminal tools work independently of Cinnamon.

## How it works

[FastFlowLM](https://github.com/ROCm/FastFlowLM) supplies the NPU runtime and model execution. This repository adds the workflows and process management around it using Python, shell, and C.

- **Conversation history.** The [chat client](lib/gemma_chat.py) sends prior turns with each request and commits a reply only after streaming completes. [Tests](tests/test_gemma_chat.py) cover cancellation and context errors.
- **Shared transcription.** The [supervisor](npu-transcribe) uses file locks to coordinate requests and model shutdown. For `--ask`, it can load Gemma during transcription when at least 9,500 MiB of memory is available.
- **Faster startup.** An [optional C helper](lib/npu-prefetch.c) samples the page cache and fetches selected model weights while the runtime initializes.
- **Desktop input.** The [gesture dispatcher](copilot/dispatcher.py) distinguishes taps and holds. The [X11 handler](copilot/x11.py) handles the modifier sequence seen on the tested laptop, while [dictation](copilot/dictation.py) guards automatic paste against focus changes.

## Tests

The Copilot suite runs on Linux without NPU hardware. It exercises gestures and clipboard behavior using Xvfb and in-memory Cinnamon schemas. The [CI workflow](.github/workflows/checks.yml) lists the dependencies and also checks CLI syntax, compiles the C helper, and verifies the benchmark checksum. The chat regression suite uses a real NPU and installed models.

```sh
/usr/bin/python3 -m unittest discover -v -s tests -p 'test_copilot*.py'
```

## Get started

The CLI tools target x86-64 Linux PCs with a supported AMD XDNA 2 NPU. They were tested on a Ryzen AI 9 365 with Linux Mint 22.3 and FastFlowLM 1.0.16. Follow the [setup guide](docs/setup.md) to install the tools and verify NPU activity.
