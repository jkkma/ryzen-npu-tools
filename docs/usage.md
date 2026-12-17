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

Press **Esc** to cancel a selection. Explanations and translations leave the clipboard unchanged until you choose **Copy**.

**Keep recordings under 60 seconds.** Recordings that reach the limit are discarded. If you switch windows or dictate into a terminal, paste the transcript manually.

Playback capture requires PipeWire's PulseAudio compatibility service (`pipewire-pulse`). It uses the default output monitor to record the combined audio of apps playing through that output.

[Enable the Copilot key](setup.md#enable-the-copilot-key) on Linux Mint Cinnamon with X11.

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
| `NPU_PREFETCH` | `1` | Use the prefetch helper if installed. |
| `NPU_TCMALLOC` | `1` | Use the optional tcmalloc library for Gemma when available. |

## Compare transcription modes

One-shot mode starts and stops Cohere for each request. Warm mode reuses the loaded process while still transcribing the audio on every call. To compare them with your own recording, run these commands in order. The first call warms the file cache. The third loads the model for the final call.

```sh
NPU_TRANSCRIBE_IDLE_SECONDS=0 npu-transcribe interview.wav > /dev/null
time env NPU_TRANSCRIBE_IDLE_SECONDS=0 npu-transcribe interview.wav
npu-transcribe interview.wav > /dev/null
time npu-transcribe interview.wav
```
