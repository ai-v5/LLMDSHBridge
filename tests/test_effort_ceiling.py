import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from llm_dsh_bridge.config import DshSkillConfig, load_config


class EffortTests(unittest.TestCase):
    def test_ceiling_after_overrides(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, DSH_EFFORT="max"):
            p = Path(tmp) / "config.json"
            p.write_text(json.dumps(dict(effort_ceiling="high", reasoning_effort="medium")))
            self.assertEqual(load_config(p).reasoning_effort, "high")
            for value in (" XHIGH ", "max", "high", "medium", "low", "minimal", "off"):
                cfg = load_config(p, dict(reasoning_effort=value))
                self.assertEqual(cfg.reasoning_effort, "high" if value in (" XHIGH ", "max") else value)
                self.assertEqual(cfg.max_tokens, 32768)

    def test_opt_in(self):
        self.assertEqual(DshSkillConfig(reasoning_effort="max").reasoning_effort, "max")
        self.assertEqual(DshSkillConfig(effort_ceiling="high").reasoning_effort, "high")
        with self.assertRaises(ValueError):
            DshSkillConfig(effort_ceiling="high", reasoning_effort="unknown")
