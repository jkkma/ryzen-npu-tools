"""Regression tests for the installed npu-gemma, using the local NPU and python3-pexpect."""
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import unittest

import pexpect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from gemma_chat import read_reply

COMMAND = str(Path.home() / ".local/bin/npu-gemma")
MODELS = Path(os.getenv("FLM_MODEL_PATH") or (Path.home() / ".local/share/fastflowlm")) / "models"


class ReplyErrorTest(unittest.TestCase):
    def test_context_advice(self):
        for message, expected in [
            ("Context length exceeded", True),
            ("Request exceeds the 2048-token limit of backend 'flm': "
             "rendered prompt has 3043 tokens (available output capacity: 0 tokens)", True),
            ("Rate limit exceeded", False),
        ]:
            with self.subTest(message=message):
                response = BytesIO(json.dumps({"error": {"message": message}}).encode())
                response.status = 400
                with self.assertRaises(ValueError) as error:
                    read_reply(response)
                self.assertTrue(str(error.exception).startswith(message))
                self.assertEqual("/save and /clear" in str(error.exception), expected)


class ChatTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        (self.tmp / "models").symlink_to(MODELS.resolve(), target_is_directory=True)
        self.env = dict(os.environ, FLM_MODEL_PATH=directory.name, FLM_GEMMA_CONTEXT="2048")

    def start(self):
        self.cli = pexpect.spawn(COMMAND, env=self.env, encoding="utf-8", echo=False,
                                 timeout=60, dimensions=(36, 160))
        self.addCleanup(self.cli.close, force=True)
        self.cli.expect_exact(">>> ")
        self.assertIn("2,048 tokens", self.cli.before)
        self.turn("/set temp 0")

    def turn(self, line):
        self.cli.sendline(line)
        self.cli.expect_exact(">>> ")
        return re.sub(r"\x1b\[\?2004[lh]", "", self.cli.before).replace("\r", "").strip()

    def test_memory_and_clear(self):
        self.start()
        code = "Juniper-" + str(secrets.randbelow(9000) + 1000)
        self.turn(f"The lighthouse is named {code}. Reply only OK.")
        # The answer to this turn occurs only in the assistant's messages.
        word = self.turn("Pick one fruit and reply with its name only.")
        self.assertTrue(word)
        repeated = self.turn("Repeat your previous reply verbatim. No other text.")
        self.assertIn(word.strip(".").casefold(), repeated.casefold())
        self.assertIn(code, self.turn("What is my lighthouse called? Give just its name."))
        history = self.turn("/history")
        self.assertEqual(history.count("User: "), 4)
        self.assertEqual(history.count("Assistant: "), 4)
        self.assertFalse((self.tmp / "history").exists())
        self.turn("/save")
        saved, = (self.tmp / "history").glob("*.txt")
        self.assertEqual(saved.read_text().strip(), history)
        self.assertEqual(saved.stat().st_mode & 0o077, 0)
        self.turn("/clear")
        self.assertEqual(self.turn("/history"), "No conversation history.")
        self.assertNotIn(code, self.turn("What is my lighthouse called? If unknown say UNSET."))
        self.cli.sendline("/bye")
        self.cli.expect(pexpect.EOF)
        self.cli.close()
        self.assertEqual(self.cli.exitstatus, 0)
        self.start()
        self.assertEqual(self.turn("/history"), "No conversation history.")

    def test_failed_or_cancelled_turns(self):
        self.start()
        note = self.tmp / "my notes.txt"
        note.write_text("The name of this boat is Luna-987.")
        self.turn(f'/input "{note}" Reply only OK.')
        history = self.turn("/history")
        self.assertIn("Luna-987", history)
        note.write_text("oversized " * 3000)
        self.assertIn("context", self.turn(f'/input "{note}" Summarize.').lower())
        self.assertEqual(self.turn("/history"), history)
        self.cli.sendline("Write a long essay about oceans. Start with the exact word OCEAN.")
        self.cli.expect_exact("OCEAN")
        self.cli.sendcontrol("c")
        self.cli.expect_exact(">>> ")
        self.assertEqual(self.turn("/history"), history)
        self.assertIn("Luna-987", self.turn("Give only the name of my boat."))
        self.cli.sendeof()
        self.cli.expect(pexpect.EOF)

    def test_piped_prompts(self):
        p = subprocess.run([COMMAND], input="My project name is COBALT-42. Reply OK.\n"
                           "What is my project name? Give only its name.\n",
                           env=self.env, capture_output=True, text=True, timeout=60, check=True)
        self.assertIn("COBALT-42", p.stdout.splitlines()[-1])
        self.assertNotIn(">>>", p.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
