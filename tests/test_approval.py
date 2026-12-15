"""Tests for ApprovalPolicy fail-closed gating."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from llm_dsh_bridge.approval import ApprovalPolicy


class TestApprovalPolicy(unittest.TestCase):
    def test_allows_matching_command_and_rejects_others(self) -> None:
        policy = ApprovalPolicy(
            allowed_tools=("pwsh",),
            allowed_command_patterns=(r"python -B lab\.py (status|bench)",),
            denied_command_patterns=(r"rm -rf",),
        )
        ok = policy.evaluate(
            "pwsh",
            json.dumps({"command": "python -B lab.py status"}),
            session_id="s1",
            expected_session_id="s1",
        )
        self.assertTrue(ok.allowed)

        bad_cmd = policy.evaluate(
            "pwsh",
            {"command": "python -B lab.py submit"},
            session_id="s1",
            expected_session_id="s1",
        )
        self.assertFalse(bad_cmd.allowed)
        self.assertEqual(bad_cmd.reason, "not_in_allowlist")

        bad_tool = policy.evaluate(
            "bash",
            {"command": "python -B lab.py status"},
            session_id="s1",
            expected_session_id="s1",
        )
        self.assertFalse(bad_tool.allowed)
        self.assertEqual(bad_tool.reason, "tool_not_allowed")

        bad_sid = policy.evaluate(
            "pwsh",
            {"command": "python -B lab.py status"},
            session_id="s2",
            expected_session_id="s1",
        )
        self.assertFalse(bad_sid.allowed)
        self.assertEqual(bad_sid.reason, "session_id_mismatch")

    def test_denies_when_stop_file_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / "STOP"
            stop.write_text("halt\n", encoding="utf-8")
            policy = ApprovalPolicy(allowed_tools=("pwsh",), stop_file=stop)
            decision = policy.evaluate("pwsh", {"command": "echo hi"})
            self.assertFalse(decision.allowed)
            self.assertEqual(decision.reason, "stop_file_present")

    def test_denied_pattern_overrides_allowlist(self) -> None:
        policy = ApprovalPolicy(
            allowed_tools=("bash",),
            allowed_command_patterns=(r".*",),
            denied_command_patterns=(r"git push",),
        )
        decision = policy.evaluate("bash", {"command": "git push origin main"})
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "matched_denied_pattern")


if __name__ == "__main__":
    unittest.main()
