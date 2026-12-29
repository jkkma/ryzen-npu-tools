"""Local, session-scoped multi-turn chat for the npu-gemma launcher."""
import argparse
import base64
import contextlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import readline
import signal
import socket
import subprocess
import sys
import tempfile
import time

FLM = Path.home() / ".local/bin/flm"
MODEL = "gemma4-it:e4b"
HOST = "127.0.0.1"
HELP = """Enter a message or paste multiple lines. Follow-ups use this session's history.
  /input "path" question    Attach a local image, audio clip or UTF-8 text file
  /history                  Show the conversation
  /clear                    Start a new conversation
  /save                     Save a text transcript without media
  /think                    Toggle thinking
  /set                      List sampling and generation settings
  /verbose  /status         Toggle automatic metrics or show the last request
  /show     /list           Show this model or list installed models
  /?        /bye            Show help or exit"""
SETTINGS = {
    "temp": ("temperature", float), "topk": ("top_k", int),
    "topp": ("top_p", float), "minp": ("min_p", float),
    "rep-pen": ("repetition_penalty", float), "freq-pen": ("frequency_penalty", float),
    "pres-pen": ("presence_penalty", float), "gen-lim": ("max_tokens", int),
}


def options():
    parser = argparse.ArgumentParser(
        prog="npu-gemma", allow_abbrev=False,
        description="Chat with Gemma on the NPU. History lasts until /clear or exit.",
        epilog="Use /? in chat. For the original FastFlowLM runner and its flags, use npu-gemma --native --help.",
    )
    parser.add_argument("-c", "--ctx-len", type=int, default=os.getenv("FLM_GEMMA_CONTEXT") or "32768")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--pmode", choices=("powersaver", "balanced", "performance", "turbo"))
    parser.add_argument("-r", "--img-pre-resize", type=int)
    for name in ("prefill-chunk-len", "prefix-slots", "prefix-cache-mb", "prefix-min-gain", "preemption"):
        parser.add_argument("--" + name, type=int)
    args = parser.parse_args()
    if args.ctx_len <= 0:
        parser.error("context length must be positive")
    return args


def owns_listener(pid, port):
    """Verify the loopback listener belongs to our own child before sending data."""
    address = f"0100007F:{port:04X}"
    with open("/proc/net/tcp") as table:
        for row in table:
            fields = row.split()
            if fields[1] == address and fields[3] == "0A":
                inode = f"socket:[{fields[9]}]"
                for fd in Path(f"/proc/{pid}/fd").iterdir():
                    try:
                        if os.readlink(fd) == inode:
                            return True
                    except FileNotFoundError:
                        continue
    return False


@contextlib.contextmanager
def local_server(args):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    # Use one process for the lifetime of this chat, including abrupt terminal loss.
    cmd = ["/usr/bin/setpriv", "--pdeathsig", "KILL", str(FLM), "serve", MODEL,
           "--backend", "flm", "--host", HOST, "--port", str(port), "--cors", "0",
           "--socket", "2", "--q-len", "2"]
    for key, value in vars(args).items():
        if key != "quiet" and value is not None:
            cmd.extend(["--" + key.replace("_", "-"), str(value)])
    # Keep diagnostics out of both the conversation and persistent files.
    with os.fdopen(os.memfd_create("gemma-session"), "ab") as log:
        server = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True, env=dict(os.environ, FLM_LOG_CONTENT="0"))
        try:
            deadline = time.monotonic() + 90
            while server.poll() is None and time.monotonic() < deadline:
                if owns_listener(server.pid, port):
                    break
                time.sleep(0.05)
            else:
                tail = os.pread(log.fileno(), 2000, max(0, log.tell() - 2000))
                raise SystemExit("Gemma could not start.\n" + tail.decode(errors="replace"))
            # FLM opens the port before the model is ready. Complete a harmless
            # request before displaying the prompt or accepting user input.
            with contextlib.closing(http.client.HTTPConnection(HOST, port, timeout=90)) as conn:
                conn.request("GET", "/v1/models")
                with conn.getresponse() as response:
                    response.read()
                    if response.status != 200:
                        raise SystemExit(f"Gemma could not start (HTTP {response.status}).")
            yield server, port, log
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def read_reply(response):
    """Stream visible text, returning a turn only after a complete response."""
    if response.status != 200:
        raw = response.read().decode(errors="replace")
        try:
            message = json.loads(raw)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = raw[:500] or f"HTTP {response.status}"
        detail = message.lower()
        if "context" in detail or ("-token limit" in detail and "rendered prompt" in detail):
            message += " To free context space, use /save and /clear, or send a shorter message."
        raise ValueError(message)
    answer = []
    usage = {}
    finish = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError(str(event["error"]))
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            text = choice.get("delta", {}).get("content")
            if text:
                print(text, end="", flush=True)
                answer.append(text)
            finish = choice.get("finish_reason") or finish
    else:
        raise ValueError("Incomplete reply. This turn was not added to history.")
    if finish not in ("stop", "length") or not answer:
        raise ValueError("No completed text reply. This turn was not added to history.")
    print(flush=True)
    if finish == "length":
        print("Gemma reached the generation or context limit.", file=sys.stderr)
    return "".join(answer), usage


def ask(server, port, messages, settings):
    payload = {"model": MODEL, "messages": messages, "stream": True,
               "stream_options": {"include_usage": True}, **settings}
    with contextlib.closing(http.client.HTTPConnection(HOST, port, timeout=180)) as conn:
        conn.connect()
        if server.poll() is not None or not owns_listener(server.pid, port):
            raise SystemExit("Lost the local Gemma server. No message sent.")
        conn.request("POST", "/v1/chat/completions", json.dumps(payload).encode(),
                     {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            return read_reply(response)


def attachment(arg):
    # Only parse the path. Quotes and apostrophes in the question are literal.
    match = re.fullmatch(r"""(?:"([^"]+)"|'([^']+)'|([^\s'"]+))(?:\s+(.*))?""", arg, re.S)
    if not match:
        raise ValueError('Usage: /input "file name" question')
    path = Path(next(part for part in match.groups()[:3] if part)).expanduser()
    prompt = match[4] or ""
    if not path.is_file():
        raise ValueError(f"Not a regular file: {path}")
    ext = path.suffix.lower().lstrip(".")
    if ext in {"jpg", "jpeg", "png"}:
        mime = "png" if ext == "png" else "jpeg"
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        media = {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{data}"}}
    elif ext in {"wav", "mp3", "flac", "ogg", "opus", "webm"}:
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        media = {"type": "input_audio", "input_audio": {"format": ext, "data": data}}
    else:
        return path.read_text(encoding="utf-8") + "\n" + prompt
    return [media, {"type": "text", "text": prompt}]


def transcript(messages):
    lines = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            label = "image" if content[0]["type"] == "image_url" else "audio"
            content = f"[{label}] {content[1]['text']}"
        lines.append(f"{message['role'].capitalize()}: {content}")
    return "\n\n".join(lines)


def save(messages):
    base = os.getenv("FLM_MODEL_PATH") or Path.home() / ".local/share/fastflowlm"
    directory = Path(base) / "history"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    prefix = time.strftime("history_%Y%m%d_%H%M%S_")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                     prefix=prefix, suffix=".txt", delete=False) as out:
        print(transcript(messages), file=out)
    print("History saved to", out.name)


def status(usage):
    if not usage:
        print("No completed turns.")
        return
    print(f"  Total tokens:   {usage.get('total_tokens', '?')}")
    print(f"  TTFT:           {1000 * usage.get('prefill_duration_ttft', 0):.2f} ms")
    print(f"  Prefill speed:  {usage.get('prefill_speed_tps', 0):.2f} tokens/s")
    print(f"  Decoding speed: {usage.get('decoding_speed_tps', 0):.2f} tokens/s")


def configure(arg, settings):
    name, _, value = arg.partition(" ")
    if name not in SETTINGS or not value:
        print("Usage: /set <setting> <value>\nSettings:", ", ".join(SETTINGS), "or sys-msg")
        return
    key, convert = SETTINGS[name]
    number = convert(value)
    if name == "gen-lim" and number == -1:
        settings.pop(key, None)
        return
    if not math.isfinite(number) or (name == "gen-lim" and number < 1):
        raise ValueError(f"Invalid {name} value")
    settings[key] = number


def chat(server, port, log, args, prefetch_pid):
    interactive = sys.stdin.isatty()
    if interactive:
        readline.parse_and_bind("set enable-bracketed-paste on")
        if not args.quiet:
            print(f"Gemma on NPU · {args.ctx_len:,} tokens · /? for help · /clear to start over")
    history = []
    settings = {"think": False}
    system = []
    usage = {}
    verbose = False
    result = 0
    while True:
        if prefetch_pid:
            try:
                if os.waitpid(prefetch_pid, os.WNOHANG)[0]:
                    prefetch_pid = 0
            except ChildProcessError:
                prefetch_pid = 0
        if log.tell() > 256 * 1024:
            log.truncate(0)
        try:
            line = input(">>> " if interactive else "").strip()
            if not line:
                continue
            command, _, arg = line.partition(" ")
            arg = arg.lstrip()
            if command in ("/bye", "/exit", "/quit"):
                return result
            if command in ("/?", "/help"):
                print(HELP)
            elif command == "/clear":
                history.clear()
                system.clear()
                usage = {}
                readline.clear_history()
                print("Conversation cleared.")
            elif command == "/history":
                print(transcript(system + history) or "No conversation history.")
            elif command == "/save":
                save(system + history)
            elif command == "/verbose":
                verbose = not verbose
            elif command == "/status":
                status(usage)
            elif command == "/think":
                settings["think"] = not settings["think"]
                print("Thinking", "on" if settings["think"] else "off")
            elif command == "/set":
                if arg.startswith("sys-msg "):
                    system = [{"role": "system", "content": arg[8:].strip()}]
                else:
                    configure(arg, settings)
            elif command == "/show":
                print(f"Model: {MODEL}\nBackend: flm (NPU)\nMax context length: {args.ctx_len}")
            elif command == "/list":
                subprocess.run([FLM, "list", "--filter", "installed"], check=False)
            elif command.startswith("/") and command != "/input":
                raise ValueError("Use /? for chat commands or npu-gemma --native for the original runner.")
            else:
                user = {"role": "user", "content": attachment(arg) if command == "/input" else line}
                answer, usage = ask(server, port, system + history + [user], settings)
                history.extend([user, {"role": "assistant", "content": answer}])
                if verbose:
                    status(usage)
        except EOFError:
            return result
        except KeyboardInterrupt:
            if not interactive:
                raise
            print("\nCancelled.", file=sys.stderr)
        except (OSError, ValueError, OverflowError, http.client.HTTPException) as error:
            print(f"\nGemma: {error}", file=sys.stderr, flush=True)
            if server.poll() is not None:
                return 1
            if not interactive:
                result = 1


def exit_on_signal(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGHUP, exit_on_signal)
    signal.signal(signal.SIGTERM, exit_on_signal)
    try:
        args = options()
        prefetch_pid = int(os.environ.pop("NPU_GEMMA_PREFETCH_PID", "") or "0")
        if sys.stdin.isatty() and not args.quiet:
            print("Loading Gemma…", file=sys.stderr, flush=True)
        with local_server(args) as (server, port, log):
            sys.exit(chat(server, port, log, args, prefetch_pid))
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, http.client.HTTPException) as error:
        sys.exit(f"Gemma: {error}")
