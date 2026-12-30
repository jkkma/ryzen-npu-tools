# Usage and configuration

[Project overview](../README.md) · [Setup and verification](setup.md)

## Copilot key on Cinnamon

Triple-tap **Copilot** and drag over an error message to get an explanation without leaving the app. The other gestures let you copy text, translate a selection, dictate into a text field or transcribe whatever is playing on your computer.

| Gesture | What happens |
| --- | --- |
| **Tap** | Drag over text in an image, PDF or window. [NPU OCR](https://github.com/jkkma/npu-ocr) copies the recognized text to the clipboard. |
| **Double-tap** | Drag over text to translate between English and Spanish. |
| **Triple-tap** | Drag over a chart, code snippet or error. Gemma explains the selection in a window with a **Copy** button. |
| **Hold** | Wait for the recording notification, speak into the microphone, then release. Cohere transcribes your speech locally, copies it to the clipboard and pastes it into the focused app when safe. |
| **Ctrl + hold** | Hold Ctrl, then hold Copilot to record the default audio output. On release, Cohere transcribes it locally and copies the text to the clipboard for manual pasting. |
| **Alt + hold** | Ask Gemma a question through the microphone and hear a spoken answer. |
| **Alt + tap** | Interrupt the current reply and forget the conversation. |

Press **Esc** to cancel a selection. Explanations and translations leave the clipboard unchanged until you choose **Copy**.

**Keep recordings under 60 seconds.** Recordings that reach the limit are discarded. If you switch windows or dictate into a terminal, paste the transcript manually.

Playback capture requires PipeWire's PulseAudio compatibility service (`pipewire-pulse`). It uses the default output monitor to record the combined audio of apps playing through that output.

[Enable the Copilot key](setup.md#enable-the-copilot-key) on Linux Mint Cinnamon with X11.

### Talk to Gemma

[Set up spoken replies](setup.md#enable-spoken-replies), then hold **left Alt first** and press and hold **Copilot**. Keep both keys down. When **Listening** appears, ask a question such as “What is the capital of Paraguay?” Release Copilot, then Alt. The models start loading as soon as recording is triggered, so the first reply of a conversation takes longer than follow-ups.

- **Follow up** by holding Alt + Copilot again and asking “What river is it on?” Pressing Alt + Copilot interrupts the current reply immediately. Keep holding to record your next question. Only fully played replies enter the conversation.
- **Stop and clear** by holding Alt and tapping Copilot briefly. A different Copilot action also ends the voice session. After two minutes of inactivity the worker releases the models and clears its last four exchanges.
- **Keep Alt down before pressing Copilot.** A plain hold starts dictation and may paste into the focused app. Voice chat leaves the clipboard and focused app alone. Recording starts after a 320 ms hold and stops on release or at the one-minute limit.

Cohere transcribes your question, Gemma 4 E4B answers and Qwen3-TTS speaks through the default audio output. Qwen3-TTS runs the speech model (the talker) on the NPU. Its code predictor and audio decoder run on the CPU. The worker keeps speech and conversation history in memory. Status notifications omit your question and answer. Anyone near your speakers can hear the reply.

Each model runs in its own local process, so all three load side by side. Copilot waits until all three have loaded, then sends them one request at a time, because separate processes that load or run at once can stall the NPU. If a process fails, or Copilot can't confirm that an interrupted request has left the NPU, it shows an error and stops all three. The next question then loads the models in a single process, which Copilot keeps using until the conversation ends.

To prevent pauses mid-sentence, Copilot holds back some generated speech before it starts playing. When speech arrives comfortably faster than it plays, that is about 0.6 seconds. On a busy computer it is at least 1.3 seconds, and more for a long reply if speech arrives slower than it plays. Copilot stops building this reserve about four seconds after requesting the speech. A long reply can therefore still pause if other programs keep the processor at its heat or power limit.

#### Measure voice latency

The optional [voice benchmark](../benchmarks/voice_latency.py) runs real models on the NPU. It uses Xvfb, a private D-Bus session and a private PipeWire server with synthetic speech and a virtual speaker. It requires Linux Mint 22 with WirePlumber 0.4, `pipewire-pulse`, `pulseaudio-utils`, FFmpeg with the `flite` filter, `xvfb`, `xauth` and `python3-xlib`. Close other NPU jobs before measuring.

```sh
/usr/bin/python3 benchmarks/voice_latency.py --runs 3
```

Each run starts a fresh dispatcher, asks about a favorite color, checks recall, requests a longer explanation and interrupts a count to ask about the color again. Output is CSV. Times start at key release and end at the first and last audible samples observed on the virtual speaker. The fourth reply stops after about 360 ms of speech, so its last sample measures the interruption point. Microphone readiness starts at key press and includes the hold threshold. Use `--app` to test a different Copilot directory with the same prompts. Audio stays in memory.

[`voice_speech_bench.py`](../benchmarks/voice_speech_bench.py) runs in the same kind of isolated session and also measures cold starts and pauses during speech. To compare two versions, export the older one:

```sh
mkdir -p /tmp/copilot-before
git archive bff5539 copilot | tar -x -C /tmp/copilot-before
/usr/bin/python3 benchmarks/voice_speech_bench.py e2e --runs 2 --cache-mode cold --no-warmup \
  --compare-app /tmp/copilot-before/copilot --verify-recall --output cold.json
```

`--cache-mode cold` drops only the voice models' files from the Linux file cache. Use `--cache-mode hot --stress-cpu 6` to measure with cached files and six busy CPU workers. The two versions swap places after every pair, so use an even number of runs. The command fails if a spoken recall check doesn't match. It reports playback gaps, meaning at least 15 ms of digital silence inside a reply, separately from natural pauses at punctuation, where the generated voice still contains faint noise. The `backend` command profiles FastFlowLM with all models in a single process, not Copilot's usual three.

## Chat

Start [`npu-gemma`](../npu-gemma) and use `/input` to attach a file. In this example, both questions refer to the same screenshot.

```text
>>> /input "report screenshot.png" What is the report title? Give only the title.
QUARTERLY NPU PERFORMANCE REPORT 2026
>>> Which processor is listed? Give only the model name.
AMD RYZEN AI 9 365 XDNA2
```

Each session starts a local FastFlowLM process on a temporary loopback port. Conversation history lasts until you clear it or exit. Piped input uses one turn per line.

| Command | Action |
| --- | --- |
| `/history` | Show the completed exchanges. |
| `/save` | Write a text transcript under `$FLM_MODEL_PATH/history` or `~/.local/share/fastflowlm/history`. Media appears as placeholders. |
| `/clear` | Start over in the same session. |
| `/?` | List all chat commands. |
| `/bye` | Exit and stop the local chat process. |

Ctrl+C cancels the current reply. Use `npu-gemma --native` for the original FastFlowLM terminal interface, which may forget earlier turns on FastFlowLM 1.0.16.

## Transcribe

```sh
npu-transcribe interview.wav
npu-transcribe -l es entrevista.mp3
npu-transcribe -f srt talk.mp4 > captions.srt
npu-transcribe -f verbose_json interview.wav > transcript.json
```

The default output is plain text. Other formats are `json`, `verbose_json`, `srt` and `vtt`. Language detection is automatic unless you pass `-l`. Use `npu-transcribe --help` to list language codes.

The local transcription process stays loaded for 60 seconds after the last request. To release the model after a single call, run `NPU_TRANSCRIBE_IDLE_SECONDS=0 npu-transcribe interview.wav`.

### Ask a question about a recording

`npu-transcribe --ask "QUESTION" FILE` prints **only Gemma's answer**. Cohere first transcribes the speech, then Gemma reads the transcript and your question. Both models run locally. For video files, Gemma can answer questions about what people said, but it cannot see the video frames.

Use a prompt to summarize a meeting or extract action items. Redirect the answer to save it to a file.

```sh
npu-transcribe --ask "List each action item, its owner and any deadline mentioned." meeting.m4a > actions.txt
```

Each call transcribes the file again and answers one question. It shares no history with `npu-gemma`. Use `-l` to specify the spoken language. To save the transcript as well, run a separate command such as `npu-transcribe -f srt meeting.m4a > captions.srt`. The `--ask` and `--format` options cannot be combined.

## Configuration

| Environment variable | Default | Effect |
| --- | --- | --- |
| `FLM_GEMMA_CONTEXT` | `32768` | Token budget shared by chat history, attachments and the reply. Also applies to `--ask`. |
| `NPU_TRANSCRIBE_IDLE_SECONDS` | `60` | Idle lifetime for the transcription process. Set to `0` for one-shot use. |
| `NPU_TRANSCRIBE_PARALLEL_ASK` | `1` | Allow Gemma to start while transcription runs when enough memory is available. |
| `NPU_PREFETCH` | `1` | Use the prefetch helper if installed. Voice chat also reads its speech model ahead. Set to `0` to turn both off. |
| `NPU_TCMALLOC` | `1` | Use the optional tcmalloc library for Gemma when available. |

## Compare transcription modes

One-shot mode starts and stops Cohere for each request. Warm mode reuses the loaded process while still transcribing the audio on every call. To compare them with your own recording, run these commands in order. The first call warms the file cache. The third loads the model for the final call.

```sh
NPU_TRANSCRIBE_IDLE_SECONDS=0 npu-transcribe interview.wav > /dev/null
time env NPU_TRANSCRIBE_IDLE_SECONDS=0 npu-transcribe interview.wav
npu-transcribe interview.wav > /dev/null
time npu-transcribe interview.wav
```
