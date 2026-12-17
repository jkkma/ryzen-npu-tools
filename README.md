<img src="docs/npu.svg" alt="" width="88" align="right">

# Ryzen NPU Tools

**Transcribe recordings, ask questions about screenshots and put the Copilot key to work on Linux.** The terminal tools and optional Cinnamon shortcuts run inference on the neural processing unit (NPU) built into AMD Ryzen AI processors. Once the models are installed, you can work offline.

[Copilot key](#copilot-key-on-cinnamon) · [Benchmarks](#benchmarks) · [Engineering decisions](#engineering-decisions) · [Chat](#chat) · [Transcription](#transcribe) · [Setup](#requirements) · [Verification](#check-the-installation)

```console
$ npu-transcribe meeting.m4a
The budget was approved. The next meeting is on Friday at 10 in the morning.

$ npu-transcribe --ask "When is the next meeting? Give only the day and time." meeting.m4a
Friday at 10 in the morning
```

- **[`npu-transcribe`](#transcribe)** turns speech into text, subtitles or JSON with Cohere Transcribe 2 Nano. Add [`--ask`](#ask-a-question-about-a-recording) to have Gemma read the transcript and print just the answer.
- **[`npu-gemma`](#chat)** lets you chat with Gemma 4 E4B about screenshots, text files and audio clips. Attach a file once, then ask follow-up questions in the same session.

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

[Enable the Copilot key](#enable-the-copilot-key) on Linux Mint Cinnamon with X11.

## Benchmarks

On a **Ryzen AI 9 365**, keeping the model loaded cut the time to transcribe a 12.4-second clip from **1.66 seconds to 384 ms**. By default, the CLI keeps the model in memory for 60 seconds after each call. It transcribes the audio again on every request.

| Recording | Load model each time | Reuse loaded model | Time saved |
| --- | ---: | ---: | ---: |
| 12.4 s WAV | 1.661 s | **0.384 s** | 77% |
| 65.3 s M4A | 2.407 s | **1.247 s** | 48% |
| 196 s WAV | 3.303 s | **2.082 s** | 37% |

See [all 11 benchmark cases](benchmarks/2026-12-15/README.md) or [view the raw results](benchmarks/2026-12-15/bench_results.json) from 15 December 2026.

<details>
<summary>How the measurements were taken</summary>

These are median wall-clock times for the full `npu-transcribe` command on synthetic speech. Both modes used the same recordings, with model weights already in the Linux file cache. The first timing includes starting and stopping the model process. The second excludes one warm-up call.

- **Hardware and software** — AMD Ryzen AI 9 365 (XDNA 2), Linux Mint 22.3, XRT 2.25 and FastFlowLM 1.0.16.
- **Samples** — Three runs per case, except for five runs with the loaded model on the 12.4-second clip. The WAV files used plain text output. The M4A used `-l en -f verbose_json`, including media conversion.
- **Correctness** — Transcript text matched across both modes on all three recordings.

To compare the two modes with your own recording, run these commands in order. The first call warms the file cache. The third loads the model for the final call.

```sh
NPU_TRANSCRIBE_IDLE_SECONDS=0 npu-transcribe interview.wav > /dev/null
time env NPU_TRANSCRIBE_IDLE_SECONDS=0 npu-transcribe interview.wav
npu-transcribe interview.wav > /dev/null
time npu-transcribe interview.wav
```

</details>

## Engineering decisions

[FastFlowLM](https://github.com/ROCm/FastFlowLM) runs the models on the NPU. The CLI tools use Python, POSIX shell and C to manage chat history, concurrent requests and model loading.

- **Conversation memory.** The native chat in FastFlowLM 1.0.16 could lose earlier messages. The [Python chat client](lib/gemma_chat.py) sends the conversation with each request and adds a turn to history only after the streamed reply finishes. [Regression tests](tests/test_gemma_chat.py) check that cancellation and context errors leave earlier turns intact.
- **Concurrent requests.** The [transcription supervisor](npu-transcribe) uses Linux file locks to share one Cohere process and prevent shutdown during active requests. For `--ask`, the CLI loads Gemma while Cohere transcribes if at least 9,500 MiB of memory is available. Otherwise it runs the steps in sequence.
- **Model startup.** The [optional C11 helper](lib/npu-prefetch.c) reads tensor offsets from model headers and samples the Linux page cache with `mincore()`. Worker threads fetch selected weights from disk while FastFlowLM initializes the NPU.
- **Copilot key handling.** The [dispatcher](copilot/dispatcher.py) waits 280 ms after the first and second taps for another press. Recording starts after a 320 ms hold. Cinnamon can intercept the Super key before the rest of the Copilot chord arrives. The [X11 handler](copilot/x11.py) checks the F23 key state when the modifiers appear so the first press still counts.

## Chat

Start [`npu-gemma`](npu-gemma) and use `/input` to attach a file. In this example, both questions refer to the same screenshot.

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

## Requirements

These tools target x86-64 Linux PCs with an **AMD XDNA 2 NPU**. Check your processor against [FastFlowLM's supported hardware](https://github.com/ROCm/FastFlowLM/blob/v1.0.16/docs/docs/install_lin.md#supported-processors) before downloading models. The CLI tools were tested on a Ryzen AI 9 365 running Linux Mint 22.3 with Python 3.12, XRT 2.25 and FastFlowLM 1.0.16.

The launchers expect `/usr/bin/python3` with readline, `/usr/bin/setpriv` from util-linux and `/usr/bin/ffmpeg` for media conversion.

Already running FastFlowLM on your NPU? Skip to [connecting the CLI tools](#4-connect-the-cli-tools-to-fastflowlm). On distributions other than Ubuntu 24.04 and Linux Mint 22.x, start with the [upstream Linux setup guide](https://lemonade-server.ai/flm_npu_linux.html), then continue at step 4.

## Set up the AMD NPU and FastFlowLM

The commands below target **Ubuntu 24.04 LTS and Linux Mint 22.x** (Ubuntu Noble base, amd64). Run them from a regular user account. Only the system package and driver steps need administrator access.

### 1. Install the driver, firmware and XRT

Enable the NPU in the computer's UEFI settings if the firmware offers a switch. Keep AMD IOMMU enabled. Check the distribution, CPU and architecture.

```sh
cat /etc/os-release
lscpu | grep 'Model name'
dpkg --print-architecture
```

Install the [Ubuntu hardware enablement kernel and headers](https://github.com/amd/xdna-driver#ubuntu-2404), firmware and CLI dependencies. The last line adds build tools for the optional prefetch helper and `python3-pexpect` for the chat tests.

```sh
sudo apt update
sudo apt install linux-generic-hwe-24.04 linux-firmware software-properties-common \
    ca-certificates curl git pciutils kmod python3 util-linux ffmpeg
sudo apt install build-essential python3-pexpect
```

FastFlowLM's [Ubuntu instructions](https://github.com/ROCm/FastFlowLM/blob/v1.0.16/docs/linux-getting-started.md) use the [Lemonade team's stable PPA](https://launchpad.net/~lemonade-team/+archive/ubuntu/stable). Adding this third-party repository lets APT install and update the NPU packages. XRT is the runtime that lets applications use the driver. The NPU plugin and the `xrt-smi` diagnostic tool are separate packages.

```sh
sudo add-apt-repository ppa:lemonade-team/stable
sudo apt update
sudo apt install libxrt-npu2 libxrt-utils amdxdna-dkms
```

The Noble `amdxdna-dkms` package supplies NPU firmware as well as driver source. The running kernel determines which driver loads.

- **Linux 7.0 or later** uses the kernel's own `amdxdna` driver. A skipped DKMS build is expected on 7.x.
- **Linux 6.17–6.19** can use the backport in the current Noble package. DKMS needs matching kernel headers. If a fresh installation is still running 6.8, boot the new hardware enablement (HWE) kernel before testing.

**Save your work and reboot** to load the driver and firmware. If Ubuntu prompts you to enroll a Machine Owner Key for a DKMS module, complete [Secure Boot enrollment](https://documentation.ubuntu.com/security/security-features/platform-protections/secure-boot/) during the restart.

### 2. Check device access after reboot

```sh
uname -r
modinfo -F filename amdxdna
ls -l /dev/accel/
cat /sys/class/accel/accel*/device/fw_version
test -r /dev/accel/accel0 && test -w /dev/accel/accel0 && echo "NPU accessible"
```

Look for an accelerator device (usually `accel0`), firmware **1.1.0.0 or newer**, and the access confirmation. If your device has a different number, substitute it in the access check.

If access fails and the device belongs to the `render` group with group read/write permissions, add your account to that group. **Log out completely and log back in** before continuing.

```sh
sudo usermod -aG render "$(id -un)"
```

Run `xrt-smi examine` as your regular user. The NPU should appear under **Device(s) Present**. If the device is missing or the firmware is too old, see [Troubleshooting](#troubleshooting) before continuing.

### 3. Install FastFlowLM

Use the standard amd64 package from the [FastFlowLM 1.0.16 release](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.16). A text-only build lacks the transcription engine. This block verifies the release checksum before asking APT to install the package and its dependencies.

```sh
(
    set -e
    deb=$(mktemp --suffix=.deb)
    trap 'rm -f "$deb"' EXIT
    curl -fL -o "$deb" https://github.com/ROCm/FastFlowLM/releases/download/v1.0.16/fastflowlm_1.0.16_ubuntu24.04_amd64.deb
    echo "67f9b4620b887e7eba874d4e55f2a049f2856e00fb47ff600505a52ba3e76a1f  $deb" | sha256sum -c -
    chmod 644 "$deb"
    sudo apt install "$deb"
)
```

### 4. Connect the CLI tools to FastFlowLM

Both tools call `~/.local/bin/flm` directly. The Ubuntu package provides `/usr/bin/flm`. Link the launcher on your PATH without replacing an existing one.

```sh
mkdir -p "$HOME/.local/bin"
if [ ! -e "$HOME/.local/bin/flm" ] && [ ! -L "$HOME/.local/bin/flm" ]; then
    launcher=$(command -v flm) && ln -s "$launcher" "$HOME/.local/bin/flm"
fi
"$HOME/.local/bin/flm" version
"$HOME/.local/bin/flm" validate
```

Validation should report an NPU, its firmware and a locked-memory limit. For a fresh setup, use the same model directory for FastFlowLM and the prefetch helper. Run the following lines now and add them to `~/.profile` for future logins. If you already have models, keep your existing model root. The stock Linux build of FastFlowLM 1.0.16 defaults to [`~/.config/flm`](https://github.com/ROCm/FastFlowLM/blob/v1.0.16/src/common/utils.cpp). `FLM_MODEL_PATH` points to the directory **containing** `models/`.

```sh
export PATH="$HOME/.local/bin:$PATH"
export FLM_MODEL_PATH="$HOME/.local/share/fastflowlm"
```

### 5. Download the models

Run the pulls as your regular user. Chat needs Gemma (about 8.5 GiB), transcription needs Cohere (about 0.9 GiB), and `npu-transcribe --ask` needs both. Skip the model you won't use. Add `--dry-run` to a pull to preview its download size.

```sh
flm pull gemma4-it:e4b
flm pull cohere-transcribe2:nano
flm list --filter installed
```

## Install

Clone the repository or change into an existing checkout.

```sh
git clone https://github.com/jkkma/ryzen-npu-tools.git
cd ryzen-npu-tools
```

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

### Enable the Copilot key

This optional integration targets **Cinnamon on X11**. The tested laptop sends Super + Shift + F23 when you press Copilot. Cinnamon names that shortcut `<Super><Shift>XF86TouchpadOff`. Key mappings vary by laptop.

1. Install [both command-line tools](#install) and [download Gemma 4 E4B and Cohere](#5-download-the-models).
2. Follow the [NPU OCR installation guide](https://github.com/jkkma/npu-ocr#installation) to install MiniCPM-OCR and register the default Cinnamon shortcut with `./install.sh --shortcut` in the NPU OCR checkout. Confirm that a single tap opens the text selector.
3. From this repository's root, run the following commands in your Cinnamon session.

```sh
sudo apt install python3-xlib pulseaudio-utils
/usr/bin/python3 copilot/manage.py install
systemctl --user is-active npu-copilot.service
```

The [installer](copilot/manage.py) saves the original OCR shortcut, installs the app in `~/.local/opt/npu-copilot` and starts the user service now and at login. Double-tap Copilot to check the installation. The banner should read **Drag to translate**. Press **Esc** to dismiss it.

<details>
<summary>Change the language or enable Gemma 4 12B</summary>

Explanations default to English. Gemma translates Spanish into English and other languages into Spanish. To override either behavior, put the corresponding line in `~/.config/npu-copilot/environment` and run `systemctl --user restart npu-copilot.service`.

```ini
NPU_COPILOT_EXPLANATION_LANGUAGE=Spanish
NPU_COPILOT_TRANSLATION_LANGUAGE=English
```

Gemma 4 E4B needs at least 6 GiB of available memory for screen actions. The optional 12B downloader requires NetworkManager, `gir1.2-nm-1.0` and the FastFlowLM catalog at `~/.local/opt/fastflowlm/current/share/flm/model_info.json`. Check that path before opting in. The standard package installation may place the catalog elsewhere.

```sh
/usr/bin/python3 copilot/manage.py install --defer-12b
/usr/bin/python3 ~/.local/opt/npu-copilot/defer_model.py status
```

The timer checks every ten minutes for an unmetered Wi-Fi or Ethernet connection. It pauses the 9.4 GB download if the route changes and disables itself after file verification. Screen actions prefer the verified 12B model when at least 11.5 GiB of memory is available. Otherwise they use E4B. The 12B threshold is an estimate.

To cancel a pending download, run `systemctl --user disable --now npu-copilot-model.timer` followed by `systemctl --user stop npu-copilot-model.service`.

</details>

<details>
<summary>Restore the original OCR shortcut</summary>

Run `systemctl --user stop npu-copilot.service` to restore the original shortcut for this session. To re-enable all four gestures, run `systemctl --user start npu-copilot.service`.

To remove the integration and its download timer, run `/usr/bin/python3 ~/.local/opt/npu-copilot/manage.py uninstall`. The OCR app and downloaded models stay installed.

</details>

## Configuration

| Environment variable | Default | Effect |
| --- | --- | --- |
| `FLM_GEMMA_CONTEXT` | `32768` | Token budget shared by chat history, attachments and the reply. Also applies to `--ask`. |
| `NPU_TRANSCRIBE_IDLE_SECONDS` | `60` | Idle lifetime for the transcription process. Set to `0` for one-shot use. |
| `NPU_TRANSCRIBE_PARALLEL_ASK` | `1` | Allow Gemma to start while transcription runs when enough memory is available. |
| `NPU_PREFETCH` | `1` | Use the prefetch helper if installed. |
| `NPU_TCMALLOC` | `1` | Use the optional tcmalloc library for Gemma when available. |

## Check the installation

Run the checks for the models you installed. The first command tests a follow-up question and should end with `Maple`. For transcription, substitute a short recording and compare the output with the speech.

```sh
printf '%s\n' 'My project is Maple. Reply OK.' 'What is my project called? Reply with the name only.' /bye | npu-gemma
npu-transcribe interview.wav
```

To confirm hardware activity, leave an interactive `npu-gemma` session open. Run `xrt-smi examine -r aie-partitions` in a second terminal before and after a prompt. Look for increasing submission and completion counts for the FastFlowLM process with zero errors.

Run `python3 tests/test_gemma_chat.py` from the repository with `pexpect` installed to check recall, clearing, cancellation and piped input. The tests use temporary chat data and your existing models.

Run the Copilot tests with `/usr/bin/python3 -m unittest discover -s tests -p 'test_copilot*.py'`. Install `xvfb` to exercise the keyboard and clipboard tests on an isolated display.

## Troubleshooting

- **Every gesture opens OCR.** Check `systemctl --user status npu-copilot.service`. Run `systemctl --user restart npu-copilot.service` to refresh Cinnamon's shortcut list, then double-tap within 280 ms. If the problem persists, check `journalctl --user -u npu-copilot.service -b`.
- **No accelerator device.** Check `lspci -nnk | grep -i -B2 -A1 amdxdna` and `sudo journalctl -k -b | grep -Ei 'amdxdna|amdnpu|iommu'`. Confirm that the updated kernel booted, the NPU is enabled and `/proc/cmdline` does not contain `amd_iommu=off`. On a kernel using the backport, check `dkms status` and matching kernel headers.
- **Firmware below 1.1.0.0.** Check `apt policy linux-firmware amdxdna-dkms` and `dpkg -L amdxdna-dkms | grep npu_7.sbin`. Run `sudo apt update` followed by `sudo apt install --only-upgrade linux-firmware amdxdna-dkms`. If the correct firmware is installed but the old version still loads, run `sudo update-initramfs -u`, reboot and recheck the live version. Avoid renaming firmware files or borrowing one from a different NPU.
- **Validation passes but inference reports no device.** `flm validate` checks the kernel device. Inference also needs XRT. Check `xrt-smi examine` and `apt policy libxrt2 libxrt-npu2 libxrt-utils`. Use matching versions from the Noble PPA and repeat the access check as your regular user.
- **Locked-memory allocation fails.** Check `ulimit -Sl` and `ulimit -Hl` in the terminal that runs the tools. If the limit is too low, use `sudoedit /etc/security/limits.d/90-ryzen-npu.conf` and add `your_login - memlock unlimited`, replacing `your_login` with the output of `id -un`. This allows that account to lock memory without a limit. Log out and back in, then check `ulimit -l` and `flm validate` again. See [AMD's memory allocation notes](https://github.com/amd/xdna-driver#q-how-to-allocate-huge-size-bo).
