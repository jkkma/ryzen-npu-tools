# Ryzen NPU tools

Two Linux command-line tools for running local AI on an AMD Ryzen AI NPU with [FastFlowLM](https://github.com/ROCm/FastFlowLM).

- **`npu-gemma`** chats with Gemma 4 E4B. Follow-up questions can refer to earlier messages, replies, images, text files and audio clips.
- **`npu-transcribe`** transcribes a local audio or video file with Cohere Transcribe 2 Nano. Use `--ask` to have Gemma answer a question about the transcript.

## Requirements

Tested on x86-64 Linux with a Ryzen AI 9 365 (XDNA2), FastFlowLM 1.0.16 and Python 3.12. You need a working NPU driver and FastFlowLM installation, including its runtime libraries. The tools expect `/usr/bin/python3` with readline, `/usr/bin/setpriv` from util-linux and `/usr/bin/ffmpeg` for media conversion.

Both commands call `~/.local/bin/flm`. If FastFlowLM is installed elsewhere, link its working launcher there. Make sure `~/.local/bin` is on your PATH.

```sh
mkdir -p "$HOME/.local/bin"
if [ ! -e "$HOME/.local/bin/flm" ]; then
    launcher=$(command -v flm) && ln -s "$launcher" "$HOME/.local/bin/flm"
fi
export PATH="$HOME/.local/bin:$PATH"
```

Check access to the NPU and install the models you plan to use. Plain transcription only needs Cohere. The `--ask` option needs both models.

```sh
flm validate
flm pull gemma4-it:e4b
flm pull cohere-transcribe2:nano
flm list --filter installed
```

## Install

Run these commands from the repository root as your regular user. They replace any existing copies of the two commands and the chat helper.

```sh
base="$HOME/.local/opt/fastflowlm"
install -d "$HOME/.local/bin" "$base"
install -m 644 lib/gemma_chat.py "$base/"
install -m 755 npu-gemma npu-transcribe "$HOME/.local/bin/"
```

The optional prefetch helper reads selected model weights during startup. Build it locally with a C11 compiler and POSIX threads.

```sh
cc -std=c11 -O2 -pthread lib/npu-prefetch.c -o npu-prefetch
install -m 755 npu-prefetch "$HOME/.local/opt/fastflowlm/"
```

## Chat

Start `npu-gemma` and enter one message at a time.

```text
My project is called Maple. Reply with OK.
What is my project called?
/input "report screenshot.png" What year appears in the title?
What else is shown in the screenshot?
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
npu-transcribe --ask "What decisions were made?" meeting.m4a
```

The default output is plain text. Other formats are `json`, `verbose_json`, `srt` and `vtt`. Language detection is automatic unless you pass `-l`. Use `npu-transcribe --help` to list language codes.

The local transcription process stays loaded for 60 seconds after the last request. To release the model after a single call, run `NPU_TRANSCRIBE_IDLE_SECONDS=0 npu-transcribe interview.wav`.

## Configuration

| Environment variable | Default | Effect |
| --- | --- | --- |
| `FLM_GEMMA_CONTEXT` | `32768` | Token budget shared by chat history, attachments and the reply. Also applies to `--ask`. |
| `NPU_TRANSCRIBE_IDLE_SECONDS` | `60` | Idle lifetime for the transcription process. Set to `0` for one-shot use. |
| `NPU_TRANSCRIBE_PARALLEL_ASK` | `1` | Allow Gemma to start while transcription runs when enough memory is available. |
| `NPU_PREFETCH` | `1` | Use the prefetch helper if installed. |
| `NPU_TCMALLOC` | `1` | Use the optional tcmalloc library for Gemma when available. |

## Check the installation

Run `python3 tests/test_gemma_chat.py` with `pexpect` installed to test multi-turn recall, clearing, cancellation and piped input on the NPU. The tests use a temporary home for chat data and the existing models. For transcription, try a short recording and compare the text to the original speech.
