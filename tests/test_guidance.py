import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from llm_dsh_bridge.cli import turn_guidance


class GuidanceTest(unittest.TestCase):
    def test_scoped_once_and_expiry(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            launcher = base / "launcher"
            launcher.touch()
            root = base / "turn-guidance"
            root.mkdir()
            state = base / "work" / "state"
            state.mkdir(parents=True)
            source = state.parent / "task.txt"
            source.touch()
            key = hashlib.sha256(os.path.normcase(str(state)).encode()).hexdigest()
            path = root / (key + ".json")
            data = dict(state=key, expires=time.time()+30, prompts=[source.name],
                        policy="policy", once=[dict(ref="a"*64, note="note")])

            def read():
                return turn_guidance(str(launcher), str(state), str(source), "turn")

            self.assertEqual(read(), "")
            path.write_text("{")
            self.assertEqual(read(), "")
            for change in (dict(state="other"),dict(expires=0),dict(prompts=["other"])):
                path.write_text(json.dumps({**data, **change}))
                self.assertEqual(read(), "")
            path.write_text(json.dumps(data))
            self.assertEqual(read(), "\n\npolicy\nnote")
            self.assertEqual(read(), "\n\npolicy")
            self.assertEqual(len(list(root.glob("*.issued"))), 1)
            self.assertEqual(turn_guidance("relative", str(state), str(source), "turn"), "")
