"""Fail-closed command and tool approval policy for DeepSeek Harness SDK sessions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ApprovalDecision:
    allowed: bool
    reason: str
    command_preview: str = ""


@dataclass(slots=True)
class ApprovalPolicy:
    """Evaluate `approval/request` payloads with optional regex allow/deny lists."""

    allowed_tools: tuple[str, ...] = ("pwsh", "bash", "sh")
    allowed_command_patterns: tuple[str, ...] = ()
    denied_command_patterns: tuple[str, ...] = ()
    stop_file: Path | None = None
    _allow_res: tuple[re.Pattern[str], ...] = field(init=False, repr=False)
    _deny_res: tuple[re.Pattern[str], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._allow_res = tuple(re.compile(p) for p in self.allowed_command_patterns)
        self._deny_res = tuple(re.compile(p) for p in self.denied_command_patterns)

    @staticmethod
    def extract_command(tool_name: str, arguments: Any) -> str:
        """Extract the shell command string from tool arguments safely."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return arguments.strip()
        if isinstance(arguments, dict):
            cmd = arguments.get("command") or arguments.get("cmd") or ""
            return str(cmd).strip()
        return ""

    def evaluate(
        self,
        tool_name: str,
        arguments: Any = None,
        *,
        session_id: str | None = None,
        expected_session_id: str | None = None,
    ) -> ApprovalDecision:
        """Return allow/reject decision. Never expands privileges past configured rules."""
        if self.stop_file is not None and self.stop_file.exists():
            return ApprovalDecision(allowed=False, reason="stop_file_present")

        if expected_session_id is not None and session_id != expected_session_id:
            return ApprovalDecision(allowed=False, reason="session_id_mismatch")

        if self.allowed_tools and tool_name not in self.allowed_tools:
            return ApprovalDecision(allowed=False, reason="tool_not_allowed")

        cmd = self.extract_command(tool_name, arguments)
        preview = cmd[:160]

        for deny_re in self._deny_res:
            if deny_re.search(cmd):
                return ApprovalDecision(
                    allowed=False,
                    reason="matched_denied_pattern",
                    command_preview=preview,
                )

        if self._allow_res:
            if not cmd:
                return ApprovalDecision(
                    allowed=False,
                    reason="empty_command_rejected",
                    command_preview=preview,
                )
            if any(allow_re.fullmatch(cmd) for allow_re in self._allow_res):
                return ApprovalDecision(
                    allowed=True,
                    reason="matched_allowed_pattern",
                    command_preview=preview,
                )
            return ApprovalDecision(
                allowed=False,
                reason="not_in_allowlist",
                command_preview=preview,
            )

        return ApprovalDecision(
            allowed=True,
            reason="tool_allowed_no_command_allowlist",
            command_preview=preview,
        )
