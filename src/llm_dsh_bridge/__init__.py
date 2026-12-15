"""Reusable CLI and Agent Skill wrapper for DeepSeek Harness SDK orchestration."""

from .approval import ApprovalPolicy
from .audit_proxy import AuditProxyServer
from .config import DshSkillConfig, load_config
from .runner import (
    enqueue_control,
    read_status_snapshot,
    run_goal_host,
    run_turn,
    write_stop,
)

__version__ = "0.1.0"

__all__ = [
    "ApprovalPolicy",
    "AuditProxyServer",
    "DshSkillConfig",
    "__version__",
    "enqueue_control",
    "load_config",
    "read_status_snapshot",
    "run_goal_host",
    "run_turn",
    "write_stop",
]
