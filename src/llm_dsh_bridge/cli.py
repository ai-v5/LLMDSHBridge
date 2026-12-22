"""Command-line interface (`dsh-bridge`) for orchestrating DeepSeek Harness sessions."""

from __future__ import annotations

import argparse
import http.client
import json
import platform
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import advice
from .config import DshSkillConfig, detect_dsh_bin, load_config
from .runner import (
    enqueue_control,
    read_status_snapshot,
    run_goal_host,
    run_turn,
    write_stop,
)

STARTER_PATCH_YML = """# Example DeepSeek Harness SDK patch configuration (customize for your provider/model).
- id: agent-default-model
  name: '@deepseek-ai/dsh-agent-default-model'
  config:
    provider: deepseek-official
    model: deepseek-v4-flash
    reasoningEffort: max
- id: goal
  name: '@deepseek-ai/dsh-goal'
  config:
    defaultMaxGoalRounds: 65536
"""


def _cmd_init(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir).resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = DshSkillConfig(
        provider=args.provider or "deepseek-official",
        model=args.model or "deepseek-v4-flash",
        workdir=str(Path(args.workdir).resolve()) if args.workdir else str(state_dir),
        patches=["sdk.patch.yml"],
    )
    cfg_path = state_dir / "dsh-config.json"
    patch_path = state_dir / "sdk.patch.yml"

    if cfg_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite existing {cfg_path} (use --force)")
    if patch_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite existing {patch_path} (use --force)")

    cfg_path.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    patch_path.write_text(STARTER_PATCH_YML, encoding="utf-8")
    print(json.dumps({"initialized": str(state_dir), "config": str(cfg_path), "patch": str(patch_path)}, ensure_ascii=False))
    return 0


def _probe_models(upstream_url: str) -> dict[str, Any]:
    parsed = urlparse(upstream_url.rstrip("/"))
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    base_path = parsed.path.rstrip("/")
    target = f"{base_path}/models" if base_path.endswith("/v1") else f"{base_path}/v1/models"
    conn = conn_cls(parsed.netloc, timeout=5.0)
    try:
        conn.request("GET", target, headers={"Connection": "close"})
        resp = conn.getresponse()
        raw = resp.read(65536).decode("utf-8", errors="replace")
        models: list[str] = []
        if resp.status == 200:
            data = json.loads(raw).get("data", [])
            models = [str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id")]
        return {"reachable": resp.status == 200, "status": resp.status, "models": models[:20]}
    except Exception as exc:
        return {"reachable": False, "error": type(exc).__name__}
    finally:
        conn.close()


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config(args.config) if args.config else load_config()
    try:
        import deepseek_harness  # noqa: F401

        sdk_installed = True
    except ImportError:
        sdk_installed = False

    dsh_bin = cfg.resolved_dsh_bin() or detect_dsh_bin()
    report: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "deepseek_harness_installed": sdk_installed,
        "dsh_bin_found": bool(dsh_bin),
        "dsh_bin": dsh_bin,
        "provider": cfg.provider,
        "model": cfg.model,
    }
    if args.probe and cfg.upstream_url:
        report["upstream_probe"] = _probe_models(cfg.upstream_url)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def turn_guidance(launcher: str | None, state_dir: str, prompt_file: str | None, run_key: str | None) -> str:
    """Read optional operator guidance adjacent to a trusted, explicitly selected launcher.

    The operator owns the directory, not the task. A claim records selection
    for this turn, not successful model delivery or execution.
    """
    import hashlib
    import os
    import re
    import time

    if not launcher or not prompt_file or not run_key or not Path(launcher).is_absolute():
        return ""
    try:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", run_key):
            return ""
        root = Path(launcher).resolve(strict=True).parent / "turn-guidance"
        if not root.is_dir() or root.resolve() != root:
            return ""
        state = Path(state_dir).resolve(strict=True)
        source = Path(prompt_file).resolve(strict=True)
        if state.parent != source.parent:
            return ""
        digest = lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
        identifier = digest(os.path.normcase(str(state)))
        path = root / (identifier + ".json")
        if not path.is_file() or path.resolve() != path or path.stat().st_size > 16384:
            return ""
        item = json.loads(path.read_bytes())
        if (item["state"] != identifier or not time.time() < item["expires"] <= time.time()+86400
                or source.name not in item["prompts"] or not isinstance(item["prompts"],list)
                or not isinstance(item["policy"], str)):
            return ""
        notes = [item["policy"]]
        tasks = item.get("once", [])
        if not isinstance(tasks, list) or not all(
            isinstance(t, dict) and isinstance(t.get("ref"), str) and isinstance(t.get("note"), str)
            for t in tasks
        ):
            return ""
        for task in tasks:
            ref = task["ref"]
            if not re.fullmatch("[a-f0-9]{64}", ref) or not isinstance(task["note"],str):
                continue
            try:
                with (root / (identifier + "." + ref + ".issued")).open("x", encoding="ascii") as f:
                    json.dump({"turn": digest(run_key), "at": time.time()}, f)
            except FileExistsError:
                continue
            notes.append(task["note"])
        return "\n\n" + "\n".join(notes)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, UnicodeError):
        return ""


def _cmd_turn(args: argparse.Namespace) -> int:
    overrides: dict[str, Any] = {
        "provider": args.provider,
        "model": args.model,
        "reasoning_effort": args.effort,
        "workdir": args.workdir,
        "upstream_url": args.upstream_url,
    }
    if args.audit_proxy:
        overrides["audit_proxy"] = True
    cfg = load_config(args.config, overrides=overrides)
    if args.prompt_file:
        prompt_text = Path(args.prompt_file).read_text(encoding="utf-8-sig").strip()
    elif args.prompt:
        prompt_text = args.prompt.strip()
    else:
        raise ValueError("Either --prompt or --prompt-file is required for 'turn'")

    prompt_text += turn_guidance(cfg.dsh_bin, args.state_dir, args.prompt_file, args.run_key)
    selected = advice.claim(cfg.dsh_bin, args.state_dir, args.prompt_file, args.run_key, args.session_id)
    if selected:
        prompt_text += selected.text
    from .continuation import completion_hint
    hint = completion_hint(cfg.dsh_bin, args.state_dir, args.prompt_file, args.run_key, args.session_id)
    prompt_text += hint
    summary = run_turn(
        cfg,
        prompt=prompt_text,
        state_dir=args.state_dir,
        run_key=args.run_key,
        session_id=args.session_id,
        permission_mode=args.permission_mode,
    )
    if hint:
        summary["completion_hint"] = True
    if selected:
        selected.finish(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_advice(args: argparse.Namespace) -> int:
    try:
        if args.receipt is not None:
            ref = args.receipt
        else:
            data = sys.stdin.buffer.read(4097)
            if len(data) > 4096:
                raise ValueError("Oversize advice")
            ref = advice.publish(args.launcher, args.state_dir, args.prompt_name,
                                 data.decode("utf-8"), args.ttl, session_hash=args.session_hash)
        record = advice.status(args.launcher, args.state_dir, ref)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError):
        print("Advice unavailable. Check the inbox before any further action.", file=sys.stderr)
        return 1
    print(json.dumps(record))
    return 0


def _cmd_host(args: argparse.Namespace) -> int:
    overrides: dict[str, Any] = {
        "provider": args.provider,
        "model": args.model,
        "reasoning_effort": args.effort,
        "workdir": args.workdir,
        "upstream_url": args.upstream_url,
        "deadline": args.deadline,
    }
    if args.audit_proxy:
        overrides["audit_proxy"] = True
    if args.approval_requests:
        overrides["approval_requests"] = True
    cfg = load_config(args.config, overrides=overrides)
    summary = run_goal_host(
        cfg,
        state_dir=args.state_dir,
        session_id=args.session_id,
        goal_file=args.goal_file,
        poll_interval_seconds=args.poll_interval,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_control(args: argparse.Namespace) -> int:
    op = args.action
    if op in ("bind", "steer"):
        if not args.text:
            raise ValueError(f"Action '{op}' requires --text")
        cmd = f"{op} {args.text.strip()}"
    else:
        cmd = op
    queued = enqueue_control(args.state_dir, cmd, label=op)
    print(json.dumps({"queued": str(queued), "command": cmd}, ensure_ascii=False))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    snap = read_status_snapshot(args.state_dir)
    print(json.dumps(snap, indent=2, ensure_ascii=False))
    return 0


def _cmd_stop(args: argparse.Namespace) -> int:
    stop_path = write_stop(args.state_dir, reason=args.reason or "manual stop")
    print(json.dumps({"stop_file": str(stop_path)}, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsh-bridge",
        description="Orchestrate DeepSeek Harness SDK sessions as a single-turn executor or supervised /goal daemon.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_init = sub.add_parser("init", help="Scaffold starter dsh-config.json and sdk.patch.yml")
    p_init.add_argument("--state-dir", required=True)
    p_init.add_argument("--workdir")
    p_init.add_argument("--provider")
    p_init.add_argument("--model")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=_cmd_init)

    p_doc = sub.add_parser("doctor", help="Check Python, deepseek_harness SDK, and dsh binary readiness")
    p_doc.add_argument("--config")
    p_doc.add_argument("--probe", action="store_true", help="Probe configured upstream_url /v1/models")
    p_doc.set_defaults(func=_cmd_doctor)

    p_turn = sub.add_parser("turn", help="Mode A: Run one synchronous prompt turn on DSH SDK")
    p_turn.add_argument("--state-dir", required=True)
    p_turn.add_argument("--config")
    p_turn.add_argument("--session-id")
    p_turn.add_argument("--run-key")
    p_turn.add_argument("--prompt")
    p_turn.add_argument("--prompt-file")
    p_turn.add_argument("--permission-mode")
    p_turn.add_argument("--provider")
    p_turn.add_argument("--model")
    p_turn.add_argument("--effort")
    p_turn.add_argument("--workdir")
    p_turn.add_argument("--upstream-url")
    p_turn.add_argument("--audit-proxy", action="store_true")
    p_turn.set_defaults(func=_cmd_turn)

    p_advice = sub.add_parser("advice", help="Queue UTF-8 advice from stdin or read its receipt, without starting DSH")
    p_advice.add_argument("--launcher", required=True, help="Absolute path of the configured DSH launcher")
    p_advice.add_argument("--state-dir", required=True)
    p_advice.add_argument("--ttl", type=int, default=3600, help="Lifetime in seconds (1 to 86400)")
    p_advice.add_argument("--session-hash", help="Optional SHA-256 of the expected resumed session ID")
    action = p_advice.add_mutually_exclusive_group(required=True)
    action.add_argument("--prompt-name", action="append", help="Allowed prompt basename, repeatable")
    action.add_argument("--receipt", help="Read the status of an existing advice reference")
    p_advice.set_defaults(func=_cmd_advice)

    p_host = sub.add_parser("host", help="Mode B: Run supervised /goal host daemon")
    p_host.add_argument("--state-dir", required=True)
    p_host.add_argument("--config")
    p_host.add_argument("--session-id")
    p_host.add_argument("--goal-file")
    p_host.add_argument("--poll-interval", type=float, default=2.0)
    p_host.add_argument("--provider")
    p_host.add_argument("--model")
    p_host.add_argument("--effort")
    p_host.add_argument("--workdir")
    p_host.add_argument("--upstream-url")
    p_host.add_argument("--deadline")
    p_host.add_argument("--audit-proxy", action="store_true")
    p_host.add_argument("--approval-requests", action="store_true")
    p_host.set_defaults(func=_cmd_host)

    p_ctl = sub.add_parser("control", help="Queue a control operation for a running host daemon")
    p_ctl.add_argument("--state-dir", required=True)
    p_ctl.add_argument("action", choices=["status", "bind", "pause", "resume", "compact", "steer"])
    p_ctl.add_argument("--text", help="Goal text for bind or instruction text for steer")
    p_ctl.set_defaults(func=_cmd_control)

    p_st = sub.add_parser("status", help="Read-only snapshot of a DSH state directory")
    p_st.add_argument("--state-dir", required=True)
    p_st.set_defaults(func=_cmd_status)

    p_stop = sub.add_parser("stop", help="Write STOP sentinel to cleanly halt a running host")
    p_stop.add_argument("--state-dir", required=True)
    p_stop.add_argument("--reason")
    p_stop.set_defaults(func=_cmd_stop)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
