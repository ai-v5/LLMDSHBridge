"""Local-only tests. No SDK session or network call."""
import contextlib
import hashlib
import io
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from llm_dsh_bridge import advice, cli


class AdviceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.launch = self.root / "launcher.cmd"
        self.launch.touch()
        self.state = self.root / "lane" / "state"
        self.state.mkdir(parents=True)
        self.prompt = self.state.parent / "round_1.prompt.txt"
        self.prompt.write_text("base", encoding="utf-8")
        self.tag = hashlib.sha256(os.path.normcase(str(self.state)).encode()).hexdigest()
        self.old = self.root / "turn-guidance"
        self.box = advice._mailbox(str(self.launch), self.state)
        self.args = (str(self.launch), str(self.state))
        self.cmd = ["--launcher", self.args[0], "--state-dir", self.args[1]]

    def publish(self, text="note"):
        return advice.publish(*self.args, [self.prompt.name], text)

    def claim(self, key="turn1"):
        return advice.claim(*self.args, str(self.prompt), key)

    def policy(self, text):
        path = self.old / (self.tag + ".json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(state=self.tag, prompts=[self.prompt.name], policy=text,
                                       expires=time.time()+3600, once=[dict(ref="a"*64, note="first")])),
                       encoding="utf-8")
        tmp.replace(path)

    def turn(self, key="turn1", fail=False):
        def run(*_, **kw):
            if fail:
                raise RuntimeError("synthetic")
            return dict(run_key=kw["run_key"], finish_reason="completed")
        with mock.patch.object(cli, "load_config", return_value=SimpleNamespace(dsh_bin=self.args[0])), \
                mock.patch.object(cli, "run_turn", side_effect=run) as runner, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["turn", "--state-dir", self.args[1], "--prompt-file",
                                       str(self.prompt), "--run-key", key]), 0)
            return runner.call_args.kwargs["prompt"]

    def test_publish_cli_and_policy_refresh(self):
        stdout = io.StringIO()
        stdin = io.TextIOWrapper(io.BytesIO("建议".encode()))
        with mock.patch.object(cli.sys, "stdin", stdin), contextlib.redirect_stdout(stdout):
            self.assertEqual(cli.main(["advice", *self.cmd, "--prompt-name", self.prompt.name]), 0)
        msg = json.loads(stdout.getvalue())
        self.assertEqual(msg["status"], "pending")
        ref = msg["ref"]
        for i in range(10):
            self.policy("policy" + str(i))
        policy = self.old / (self.tag + ".json")
        original = policy.read_bytes()
        prompt = self.turn()
        self.assertIn("base\n\npolicy9\nfirst\n\n[Optional advice", prompt)
        self.assertIn("建议", prompt)
        self.assertEqual(policy.read_bytes(), original)
        self.assertEqual(self.turn("turn2"), "base\n\npolicy9")
        self.assertEqual(self.publish("建议"), ref)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["advice", *self.cmd, "--receipt", ref]), 0)
        receipt = json.loads(out.getvalue())
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(receipt["turn"], hashlib.sha256(b"turn1").hexdigest())
        self.assertNotIn("建议", out.getvalue())
        self.assertEqual(self.prompt.read_bytes(), b"base")

    def test_race_and_duplicate(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            refs = list(pool.map(self.publish, ["same"]*15))
            self.assertEqual(len(set(refs)), 1)
            claims = list(pool.map(self.claim, ["r"+str(i) for i in range(16)]))
        self.assertEqual(sum(bool(c) for c in claims), 1)
        self.assertEqual(len(list(self.box.glob("*.issued"))), 1)
        self.assertFalse(list(self.box.glob("*.part")))

    def test_fifo_one_per_turn(self):
        with mock.patch.object(advice.time, "time", return_value=time.time()-1):
            a = self.publish("earlier")
        b = self.publish("later")
        with ThreadPoolExecutor(max_workers=8) as pool:
            claims = list(pool.map(self.claim, ["r1"]*8))
        self.assertEqual(sum(bool(c) for c in claims), 1)
        first = next(c for c in claims if c)
        self.assertEqual(first.path.stem, a)
        self.assertEqual(self.claim("r2").path.stem, b)
        first.finish(dict(run_key="r2", finish_reason="completed"))
        self.assertEqual(advice.status(*self.args, a)["status"], "issued")
        first.finish(dict(run_key="r1", finish_reason="cancelled"))
        self.assertEqual(advice.status(*self.args, a)["status"], "incomplete")

    def test_stopped_foreign_or_invalid(self):
        ref = self.publish()
        other = self.root / "other"
        other.mkdir()
        for state, prompt in [(self.state, self.root / self.prompt.name), (other, self.prompt),
                              (self.state, self.state.parent / "other.txt")]:
            if not prompt.exists():
                prompt.touch()
            self.assertIsNone(advice.claim(self.args[0], str(state), str(prompt), "r1"))
        self.assertIsNone(self.claim("../bad"))
        for folder in (self.state.parent, self.state):
            (folder / "STOP").touch()
            self.assertIsNone(self.claim())
            with self.assertRaises(ValueError):
                self.publish()
            (folder / "STOP").unlink()
        self.assertEqual(advice.status(*self.args, ref)["status"], "pending")

    def test_failure_after_claim_has_no_completion_or_retry(self):
        ref = self.publish()
        with self.assertRaises(RuntimeError):
            self.turn(fail=True)
        self.assertEqual(advice.status(*self.args, ref)["status"], "issued")
        self.assertIsNone(self.claim("other"))

    def test_expiry_tamper_and_no_inbox(self):
        self.assertEqual(self.turn(), "base")
        self.assertFalse(self.box.exists())
        ref = self.publish()
        with mock.patch.object(advice.time, "time", return_value=time.time()+4000):
            self.assertIsNone(self.claim())
            self.assertEqual(advice.status(*self.args, ref)["status"], "expired")
        path = self.box / (ref + ".json")
        msg = json.loads(path.read_bytes())
        msg["note"] = "altered"
        path.write_text(json.dumps(msg), encoding="utf-8")
        self.assertIsNone(self.claim())
        (self.box / ("1"*64 + ".json")).write_bytes(b"{")
        (self.box / ("2"*64 + ".json")).write_bytes(b"x"*8193)
        self.publish("valid")
        self.assertIn("valid", self.turn())

    def test_unwritable_receipts_never_abort_turn(self):
        self.publish()
        with mock.patch.object(advice.os, "rename" if os.name == "nt" else "link", side_effect=PermissionError):
            self.assertEqual(self.turn(), "base")
        self.assertFalse(list(self.box.glob("*.part")))

    def test_deep_path_and_missing_run_key(self):
        nested = self.root / ("a"*84) / ("b"*16)
        nested.mkdir(parents=True)
        program = nested / "launcher.cmd"
        program.touch()
        self.args = (str(program), str(self.state))
        if os.name == "nt":
            import shutil
            self.addCleanup(shutil.rmtree, Path("\\\\?\\" + str(nested)))
        ref = self.publish()
        self.assertIsNone(self.claim(None))
        chosen = self.claim()
        self.assertEqual(chosen.path.stem, ref)
        chosen.finish(dict(run_key="turn1", finish_reason="completed"))
        self.assertEqual(advice.status(*self.args, ref)["status"], "completed")

    def test_resume_binding_and_malformed_completion(self):
        ref = advice.publish(*self.args, [self.prompt.name], "bound",
                             session_hash=hashlib.sha256(b"expected").hexdigest())
        self.assertIsNone(self.claim())
        self.assertIsNone(advice.claim(*self.args, str(self.prompt), "turn", "other"))
        ticket = advice.claim(*self.args, str(self.prompt), "turn", "expected")
        ticket.finish(dict(run_key="turn", session_id="other", finish_reason="completed"))
        self.assertEqual(advice.status(*self.args, ref)["status"], "incomplete")
        path = ticket.path.with_suffix(".finished")
        path.write_text(json.dumps(dict(turn=ticket.turn, at=time.time(), completed="false")))
        with self.assertRaises(ValueError):
            advice.status(*self.args, ref)
