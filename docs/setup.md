# Setup and verification

[Project overview](../README.md) · [Usage and configuration](usage.md)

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

The [installer](../copilot/manage.py) saves the original OCR shortcut, installs the app in `~/.local/opt/npu-copilot` and starts the user service now and at login. Double-tap Copilot to check the installation. The banner should read **Drag to translate**. Press **Esc** to dismiss it.

#### Enable spoken replies

Voice chat uses the same Gemma and Cohere models plus Qwen3-TTS CustomVoice (about 2.6 GiB). Use the full FastFlowLM 1.0.18 build with [Qwen3-TTS serving](https://github.com/ROCm/FastFlowLM/blob/v1.0.18/docs/docs/models/qwen3-tts.md). The earlier 1.0.16 instructions above cover the terminal tools. Install the speech model once as your regular user.

```sh
flm pull qwen3-tts:1.7b-customvoice
flm list --filter installed
```

For an existing Copilot installation, rerun `/usr/bin/python3 copilot/manage.py install` from the updated checkout. In Cinnamon Sound Settings, choose the microphone and speakers or headphones. [Hold Alt and then Copilot](usage.md#talk-to-gemma) to try a question. If the shortcut is unavailable, check `journalctl --user -u npu-copilot.service -b` for an Alt shortcut conflict. The other gestures still work when another app owns that binding.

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

Run `systemctl --user stop npu-copilot.service` to restore the original shortcut for this session. To re-enable the gestures, run `systemctl --user start npu-copilot.service`.

To remove the integration and its download timer, run `/usr/bin/python3 ~/.local/opt/npu-copilot/manage.py uninstall`. The OCR app and downloaded models stay installed.

</details>

## Check the installation

Run the checks for the models you installed. The first command tests a follow-up question and should end with `Maple`. For transcription, substitute a short recording and compare the output with the speech.

```sh
printf '%s\n' 'My project is Maple. Reply OK.' 'What is my project called? Reply with the name only.' /bye | npu-gemma
npu-transcribe interview.wav
```

To confirm hardware activity, leave an interactive `npu-gemma` session open. Run `xrt-smi examine -r aie-partitions` in a second terminal before and after a prompt. Look for increasing submission and completion counts for the FastFlowLM process with zero errors.

Run `python3 tests/test_gemma_chat.py` from the repository with `pexpect` installed to check recall, clearing, cancellation and piped input. The tests use the NPU, temporary chat data and your existing models.

The Copilot suite does not require an NPU. Install `cinnamon-desktop-data`, `gir1.2-gtk-3.0`, `python3-gi`, `python3-pil`, `python3-xlib`, `xauth`, `xfonts-base` and `xvfb` to exercise keyboard and clipboard behavior on an isolated display. The [CI workflow](../.github/workflows/checks.yml) runs the same suite and checks CLI syntax, the C helper and benchmark checksum.

```sh
/usr/bin/python3 -m unittest discover -v -s tests -p 'test_copilot*.py'
```

## Troubleshooting

- **Every gesture opens OCR.** Check `systemctl --user status npu-copilot.service`. Run `systemctl --user restart npu-copilot.service` to refresh Cinnamon's shortcut list, then double-tap within 280 ms. If the problem persists, check `journalctl --user -u npu-copilot.service -b`.
- **Copilot reports that the saved Cinnamon shortcut changed.** To re-enable the integration, open Cinnamon's **Keyboard → Shortcuts → Custom Shortcuts**, assign the `npu-ocr` shortcut to the Copilot key, and rerun `/usr/bin/python3 copilot/manage.py install` from the repository root.
- **No accelerator device.** Check `lspci -nnk | grep -i -B2 -A1 amdxdna` and `sudo journalctl -k -b | grep -Ei 'amdxdna|amdnpu|iommu'`. Confirm that the updated kernel booted, the NPU is enabled and `/proc/cmdline` does not contain `amd_iommu=off`. On a kernel using the backport, check `dkms status` and matching kernel headers.
- **Firmware below 1.1.0.0.** Check `apt policy linux-firmware amdxdna-dkms` and `dpkg -L amdxdna-dkms | grep npu_7.sbin`. Run `sudo apt update` followed by `sudo apt install --only-upgrade linux-firmware amdxdna-dkms`. If the correct firmware is installed but the old version still loads, run `sudo update-initramfs -u`, reboot and recheck the live version. Avoid renaming firmware files or borrowing one from a different NPU.
- **Validation passes but inference reports no device.** `flm validate` checks the kernel device. Inference also needs XRT. Check `xrt-smi examine` and `apt policy libxrt2 libxrt-npu2 libxrt-utils`. Use matching versions from the Noble PPA and repeat the access check as your regular user.
- **Locked-memory allocation fails.** Check `ulimit -Sl` and `ulimit -Hl` in the terminal that runs the tools. If the limit is too low, use `sudoedit /etc/security/limits.d/90-ryzen-npu.conf` and add `your_login - memlock unlimited`, replacing `your_login` with the output of `id -un`. This allows that account to lock memory without a limit. Log out and back in, then check `ulimit -l` and `flm validate` again. See [AMD's memory allocation notes](https://github.com/amd/xdna-driver#q-how-to-allocate-huge-size-bo).
