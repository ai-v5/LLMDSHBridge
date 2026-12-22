import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from llm_dsh_bridge.cli import main
from llm_dsh_bridge.continuation import completion_hint


class Continuation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.app = root / "app"
        self.app.touch()
        self.state = root / "work" / "state"
        self.state.mkdir(parents=True)
        self.prompt = self.state.parent / "round_3.prompt.txt"
        self.prompt.write_text("new round")
        box = root / "continue-on-limit"
        box.mkdir()
        scope = hashlib.sha256(os.path.normcase(str(self.state)).encode()).hexdigest()
        self.flag = box / (scope + ".enabled")
        self.flag.touch()
        self.event(2)

    def event(self, n, **changes):
        key = f"job_r{n}"
        record = dict(kind="turn/summary", run_key=key, finish_reason="max-tokens", session_id="s")
        record.update(changes)
        (self.state / (key+".events.jsonl")).write_text(
            json.dumps(dict(kind="turn/end", reason="max-tokens"))+"\n"+json.dumps(record)+"\n")

    def hint(self, session="s"):
        return completion_hint(str(self.app), str(self.state), str(self.prompt), "job_r3", session)

    def test_requires_binding_terminal_and_opt_in(self):
        self.assertFalse(self.hint("other"))
        self.event(2, audit_mismatch=True)
        self.assertFalse(self.hint())
        self.event(2, finish_reason="completed")
        self.assertFalse(self.hint())
        self.event(2)
        self.flag.unlink()
        self.assertFalse(self.hint())
        self.flag.touch()
        (self.state/"STOP").touch()
        self.assertFalse(self.hint())

    def test_one_hint_per_turn(self):
        self.assertIn("继续", self.hint())
        self.assertFalse(self.hint())

    def test_repeated_limit(self):
        self.event(1)
        self.assertIn("简短收尾", self.hint())

    def test_incomplete_receipt_and_started_turn(self):
        (self.state/"job_r2.events.jsonl").write_text("{")
        self.assertFalse(self.hint())
        self.event(2)
        self.event(3)
        self.assertFalse(self.hint())

    def test_cli_makes_one_call(self):
        config = self.app.parent / "config.json"
        config.write_text(json.dumps(dict(dsh_bin=str(self.app))))
        with patch("llm_dsh_bridge.cli.run_turn", return_value={}) as turn:
            main(["turn", "--state-dir", str(self.state), "--prompt-file", str(self.prompt),
                  "--config", str(config), "--session-id", "s", "--run-key", "job_r3"])
        turn.assert_called_once()
        self.assertIn("不得重发", turn.call_args.kwargs["prompt"])
        self.assertEqual(turn.call_args.kwargs["session_id"], "s")
