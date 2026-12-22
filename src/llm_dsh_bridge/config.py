"""Configuration dataclass and layered loader (file + environment + CLI overrides)."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def detect_dsh_bin() -> str | None:
    """Locate the `dsh` binary on PATH without relying on machine-specific paths."""
    for candidate in ("dsh.cmd", "dsh.exe", "dsh"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


@dataclass(slots=True)
class DshSkillConfig:
    """Runtime configuration for DeepSeek Harness SDK invocations."""

    provider: str = "deepseek-official"
    model: str = "deepseek-v4-flash"
    reasoning_effort: str | None = "max"
    max_tokens: int | None = 32768
    profile: str = "sdk"
    dsh_bin: str | None = None
    dsh_home: str | None = None
    workdir: str | None = None
    runtime_cwd: str | None = None
    patches: list[str] = field(default_factory=list)
    time_zone: str = "UTC"
    initialize_timeout_seconds: float = 120.0
    request_timeout_seconds: float | None = 1800.0
    shutdown_timeout_seconds: float = 12.0
    approval_requests: bool = False
    allowed_tools: list[str] = field(default_factory=lambda: ["pwsh", "bash", "sh"])
    allowed_command_patterns: list[str] = field(default_factory=list)
    denied_command_patterns: list[str] = field(default_factory=list)
    upstream_url: str | None = None
    audit_proxy: bool = False
    audit_env_var: str = "DSH_AUDIT_BASE_URL"
    api_key_env_var: str = "DSH_API_KEY"
    extra_env: dict[str, str] = field(default_factory=dict)
    deadline: str | None = None
    effort_ceiling: str | None = None

    def __post_init__(self) -> None:
        if self.effort_ceiling is None:
            return
        if self.effort_ceiling != "high":
            raise ValueError("Unsupported effort ceiling")
        # Apply after file, environment and caller overrides have been combined.
        effort = (self.reasoning_effort or "high").strip().lower()
        if effort in {"max", "xhigh"}:
            effort = "high"
        if effort not in {"off", "none", "minimal", "low", "medium", "high"}:
            raise ValueError("Unknown reasoning effort")
        self.reasoning_effort = effort

    def resolved_dsh_bin(self) -> str | None:
        return self.dsh_bin or detect_dsh_bin()

    def resolved_dsh_home(self) -> str:
        return self.dsh_home or str(Path.home() / ".dsh")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> DshSkillConfig:
    """Load config from optional JSON file, apply `DSH_*` env vars, then explicit overrides."""
    data: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Config root must be a JSON object: {path}")
        data.update(loaded)

    env_map: dict[str, tuple[str, Any]] = {
        "DSH_PROVIDER": ("provider", str),
        "DSH_MODEL": ("model", str),
        "DSH_EFFORT": ("reasoning_effort", str),
        "DSH_MAX_TOKENS": ("max_tokens", int),
        "DSH_PROFILE": ("profile", str),
        "DSH_BIN": ("dsh_bin", str),
        "DSH_HOME": ("dsh_home", str),
        "DSH_WORKDIR": ("workdir", str),
        "DSH_TIME_ZONE": ("time_zone", str),
        "DSH_UPSTREAM_URL": ("upstream_url", str),
        "DSH_AUDIT_ENV_VAR": ("audit_env_var", str),
        "DSH_API_KEY_ENV": ("api_key_env_var", str),
    }
    for env_key, (field_name, caster) in env_map.items():
        val = os.environ.get(env_key)
        if val is not None and val.strip() != "":
            data[field_name] = caster(val.strip())

    if os.environ.get("DSH_AUDIT_PROXY", "").strip().lower() in ("1", "true", "yes"):
        data["audit_proxy"] = True

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                data[key] = value

    # Resolve relative patch paths against config_path parent if applicable.
    if config_path is not None and isinstance(data.get("patches"), list):
        base_dir = Path(config_path).resolve().parent
        resolved_patches: list[str] = []
        for item in data["patches"]:
            p = Path(str(item))
            resolved_patches.append(str(p if p.is_absolute() else (base_dir / p).resolve()))
        data["patches"] = resolved_patches

    return DshSkillConfig(**data)
