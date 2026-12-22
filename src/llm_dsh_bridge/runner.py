"""Core DeepSeek Harness SDK runner supporting Mode A (single-turn) and Mode B (supervised /goal daemon)."""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel

from .approval import ApprovalPolicy
from .read_budget import ReadBudget, enabled as read_budget_enabled
from .audit_proxy import AuditProxyServer
from .config import DshSkillConfig
from .sanitize import extract_error_hints, safe_label, sanitize_text


def _utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def exclusive_file_lock(lock_path: Path) -> Iterator[None]:
    """Acquire a non-blocking exclusive OS file lock across Windows and POSIX."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as fh:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"State directory is already locked: {lock_path}") from exc
            try:
                yield
            finally:
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(f"State directory is already locked: {lock_path}") from exc
            try:
                yield
            finally:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def _append_jsonl(path: Path, lock: threading.Lock, **fields: Any) -> None:
    entry = {"utc": _utc_iso(), **fields}
    line = json.dumps(entry, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock, path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")


def _import_dsh_harness() -> Any:
    logging.disable(logging.CRITICAL)
    try:
        from deepseek_harness import DeepSeekHarness
    except ImportError as exc:
        raise RuntimeError(
            "The 'deepseek_harness' package is not installed in the current Python environment."
        ) from exc
    return DeepSeekHarness


def _build_harness_kwargs(
    config: DshSkillConfig,
    workdir: Path,
    runtime_cwd: Path,
    *,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    env = dict(os.environ)
    env.update(config.extra_env)
    if extra_env:
        env.update(extra_env)

    dsh_bin = config.resolved_dsh_bin()
    if not dsh_bin:
        raise RuntimeError(
            "Could not find 'dsh' binary on PATH; set dsh_bin in config or DSH_BIN env var."
        )

    kwargs: dict[str, Any] = {
        "provider": config.provider,
        "model": config.model,
        "profile": config.profile,
        "cwd": str(workdir),
        "runtime_cwd": str(runtime_cwd),
        "dsh_bin": dsh_bin,
        "dsh_home": config.resolved_dsh_home(),
        "patches": tuple(config.patches),
        "env": env,
        "initialize_timeout_seconds": config.initialize_timeout_seconds,
        "shutdown_timeout_seconds": config.shutdown_timeout_seconds,
        "approval_requests": config.approval_requests,
    }
    if config.reasoning_effort is not None:
        kwargs["reasoning_effort"] = config.reasoning_effort
    if config.max_tokens is not None:
        kwargs["max_tokens"] = config.max_tokens
    if config.request_timeout_seconds is not None:
        kwargs["request_timeout_seconds"] = config.request_timeout_seconds
    return kwargs


class _NativeCmdReply(BaseModel):
    kind: str
    execution: dict[str, Any] | None = None
    messageId: str | None = None


def _build_audit_proxy(
    config: DshSkillConfig,
    state_dir: Path,
    session_id: str,
) -> tuple[AuditProxyServer | None, dict[str, str]]:
    if not config.audit_proxy:
        return None, {}
    if not config.upstream_url:
        raise ValueError("audit_proxy=True requires upstream_url in config or DSH_UPSTREAM_URL")
    proxy = AuditProxyServer(
        config.upstream_url,
        state_dir / "requests.jsonl",
        session_id=session_id,
        expected_model=config.model,
        expected_effort=config.reasoning_effort,
    )
    proxy.start()
    env = {
        config.audit_env_var: proxy.base_url,
        config.api_key_env_var: os.environ.get(config.api_key_env_var, "local-audit-placeholder"),
    }
    return proxy, env


def _start_approval_thread(
    client: Any,
    policy: ApprovalPolicy,
    *,
    session_id: str,
    events_path: Path,
    log_lock: threading.Lock,
    approvals_map: dict[str, Any],
    guard: threading.Condition,
) -> threading.Thread:
    def _worker() -> None:
        try:
            while True:
                req = client.next_request()
                if req.method != "approval/request":
                    client.respond_error(req.id, code=-32601, message="No handler")
                    continue
                payload = req.payload if isinstance(req.payload, dict) else {}
                call_id = payload.get("callId")
                tool_name = str(payload.get("toolName") or "")
                req_sid = payload.get("sessionId")
                args: Any = None
                if call_id:
                    with guard:
                        guard.wait_for(lambda: call_id in approvals_map, timeout=5.0)
                        args = approvals_map.pop(call_id, None)
                decision = policy.evaluate(
                    tool_name,
                    args,
                    session_id=str(req_sid) if req_sid is not None else None,
                    expected_session_id=session_id,
                )
                _append_jsonl(
                    events_path,
                    log_lock,
                    kind="approval",
                    tool=safe_label(tool_name),
                    allowed=decision.allowed,
                    reason=decision.reason,
                    command=sanitize_text(decision.command_preview, max_len=200),
                )
                outcome = "allowed-once" if decision.allowed else "rejected"
                client.respond(req.id, {"outcome": outcome})
        except Exception as exc:
            _append_jsonl(
                events_path,
                log_lock,
                kind="approval-end",
                exception=type(exc).__name__,
            )

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return thread


def run_turn(
    config: DshSkillConfig,
    *,
    prompt: str,
    state_dir: str | Path,
    run_key: str | None = None,
    session_id: str | None = None,
    permission_mode: str | None = None,
    harness_cls: Any | None = None,
) -> dict[str, Any]:
    """Mode A: Execute a single synchronous prompt turn on a new or resumed DSH session."""
    key = run_key or f"turn-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", key):
        raise ValueError(f"Invalid run_key: {key!r}")

    state_path = Path(state_dir).resolve()
    state_path.mkdir(parents=True, exist_ok=True)
    workdir = Path(config.workdir or state_path).resolve()
    runtime_cwd = Path(config.runtime_cwd or workdir).resolve()

    events_path = state_path / f"{key}.events.jsonl"
    result_path = state_path / f"{key}.result.txt"
    log_lock = threading.Lock()
    counts: Counter[str] = Counter()
    approvals_map: dict[str, Any] = {}
    guard = threading.Condition()

    cls = harness_cls or _import_dsh_harness()
    proxy, proxy_env = _build_audit_proxy(config, state_path, session_id or key)
    started = time.monotonic()

    def _on_notification(notification: Any) -> None:
        if notification.method != "session.event":
            return
        payload = notification.payload if isinstance(notification.payload, dict) else {}
        event = payload.get("event") if isinstance(payload.get("event"), dict) else {}
        etype = str(event.get("type") or "other")
        counts[etype] += 1
        data = event.get("data") if isinstance(event.get("data"), dict) else {}

        if budget is not None and payload.get("sessionId") == session.id:
            def remind(text):
                if ((state_path / "STOP").exists() or (state_path.parent / "STOP").exists()
                        or not read_budget_enabled(config.dsh_bin, state_path)):
                    raise RuntimeError("Reminder disabled")
                harness.client.session_prompt(
                    session.id, [{"type": "text", "text": text}], time_zone=config.time_zone)

            status = budget.observe(etype, data, remind)
            if status:
                _append_jsonl(events_path, log_lock, kind="read-budget", status=status)

        if etype == "tool/call":
            call_id = data.get("callId")
            if call_id:
                with guard:
                    approvals_map[str(call_id)] = data.get("arguments")
                    guard.notify_all()
            _append_jsonl(
                events_path,
                log_lock,
                kind="tool/call",
                count=counts[etype],
                tool=safe_label(data.get("name")),
            )
        elif etype in ("turn/start", "turn/end", "tool/result", "goal/change", "command/run", "command/done") or counts[etype] == 1:
            meta: dict[str, Any] = {"kind": safe_label(etype), "count": counts[etype]}
            if etype == "turn/end":
                reason = data.get("reason")
                if isinstance(reason, dict):
                    meta["reason"] = safe_label(reason.get("kind"))
            if etype == "tool/result":
                msg = data.get("message") if isinstance(data.get("message"), dict) else {}
                meta["error"] = bool(data.get("error") or msg.get("isError", False))
            _append_jsonl(events_path, log_lock, **meta)

    try:
        kwargs = _build_harness_kwargs(config, workdir, runtime_cwd, extra_env=proxy_env)
        with cls(**kwargs) as harness:
            if session_id:
                opts = {"permission_mode": permission_mode} if permission_mode else None
                session = harness.resume_session(session_id, opts)
            else:
                session = harness.start_session()

            if config.approval_requests:
                policy = ApprovalPolicy(
                    allowed_tools=tuple(config.allowed_tools),
                    allowed_command_patterns=tuple(config.allowed_command_patterns),
                    denied_command_patterns=tuple(config.denied_command_patterns),
                    stop_file=state_path / "STOP",
                )
                _start_approval_thread(
                    harness.client,
                    policy,
                    session_id=session.id,
                    events_path=events_path,
                    log_lock=log_lock,
                    approvals_map=approvals_map,
                    guard=guard,
                )

            cur_dir = Path(session.get_working_directory()).resolve()
            if cur_dir != workdir:
                session.set_working_directory(str(workdir))

            budget = ReadBudget() if read_budget_enabled(config.dsh_bin, state_path) else None
            res = session.run(prompt, on_notification=_on_notification, time_zone=config.time_zone)
            safe_response = sanitize_text(res.final_response, max_len=16000)
            result_path.write_text(safe_response, encoding="utf-8")

            summary = {
                "run_key": key,
                "session_id": res.session_id,
                "finish_reason": res.finish_reason,
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "event_counts": dict(counts),
                "result_file": str(result_path),
                "events_file": str(events_path),
                "audit_confirmed": proxy.confirmed.is_set() if proxy else None,
                "audit_mismatch": proxy.mismatch.is_set() if proxy else None,
            }
            _append_jsonl(events_path, log_lock, kind="turn/summary", **summary)
            return summary
    finally:
        if proxy is not None:
            proxy.shutdown()


def _run_native_command(
    session: Any,
    command: str,
    op_name: str,
    activity_path: Path,
    log_lock: threading.Lock,
) -> dict[str, Any]:
    timeout_s = 1800 if command.strip().startswith("/compact") else 95
    reply = session.harness.client.request(
        "session/query",
        {"sessionId": session.id, "contentBlocks": [{"type": "text", "text": command}]},
        response_model=_NativeCmdReply,
        timeout_seconds=timeout_s,
    )
    if reply.kind != "command":
        raise RuntimeError(f"Expected native command response for {command!r}, got {reply.kind!r}")
    exec_obj = reply.execution or {}
    item = exec_obj.get("result") or {}
    text = str(item.get("text") or "")
    parsed: dict[str, Any] = {"outcome": item.get("kind")}
    for field_name in ("Status", "Rounds", "Activation", "Round", "Remaining"):
        match = re.search(rf"^{field_name}: ([-a-zA-Z0-9./_ ]{{1,64}})$", text, re.M)
        if match:
            parsed[field_name] = match.group(1).strip()
    if item.get("kind") == "error":
        parsed["error_text"] = sanitize_text(text, max_len=300)
    _append_jsonl(activity_path, log_lock, kind="control", op=op_name, **parsed)
    return parsed


def run_goal_host(
    config: DshSkillConfig,
    *,
    state_dir: str | Path,
    session_id: str | None = None,
    goal_file: str | Path | None = None,
    poll_interval_seconds: float = 2.0,
    max_idle_iterations: int | None = None,
    harness_cls: Any | None = None,
) -> dict[str, Any]:
    """Mode B: Run a supervised /goal host daemon with file-queue controls and STOP guardrails."""
    state_path = Path(state_dir).resolve()
    state_path.mkdir(parents=True, exist_ok=True)
    control_dir = state_path / "control"
    control_dir.mkdir(exist_ok=True)
    stop_file = state_path / "STOP"
    lock_file = state_path / "host.lock"
    activity_path = state_path / "activity.jsonl"
    events_path = state_path / "events.jsonl"
    binding_path = state_path / "binding.json"
    log_lock = threading.Lock()

    workdir = Path(config.workdir or state_path).resolve()
    runtime_cwd = Path(config.runtime_cwd or workdir).resolve()
    deadline_dt = (
        dt.datetime.fromisoformat(config.deadline) if config.deadline else None
    )

    def _stopping() -> bool:
        if stop_file.exists():
            return True
        if deadline_dt is not None:
            now_dt = dt.datetime.now(deadline_dt.tzinfo or dt.timezone.utc)
            return now_dt >= deadline_dt
        return False

    with exclusive_file_lock(lock_file):
        if _stopping():
            _append_jsonl(activity_path, log_lock, kind="aborted", reason="stop_or_deadline_before_start")
            return {"status": "stopped_before_start", "state_dir": str(state_path)}

        cls = harness_cls or _import_dsh_harness()
        proxy, proxy_env = _build_audit_proxy(config, state_path, session_id or "pending")
        approvals_map: dict[str, Any] = {}
        guard = threading.Condition()
        compacting = threading.Event()

        def _notice(notification: Any) -> None:
            if notification.method != "session.event":
                return
            payload = notification.payload if isinstance(notification.payload, dict) else {}
            event = payload.get("event") if isinstance(payload.get("event"), dict) else {}
            typ = str(event.get("type") or "")
            if typ == "compaction/start":
                compacting.set()
            elif typ == "compaction/end":
                compacting.clear()
            data = event.get("data") if isinstance(event.get("data"), dict) else {}
            if typ == "tool/call":
                call_id = data.get("callId")
                if call_id:
                    with guard:
                        approvals_map[str(call_id)] = data.get("arguments")
                        guard.notify_all()
                _append_jsonl(
                    events_path,
                    log_lock,
                    kind="tool/call",
                    tool=safe_label(data.get("name")),
                )
            elif typ in ("tool/result", "turn/end", "turn/start", "llm/retry", "step/end") or typ.startswith("goal/") or "compact" in typ:
                meta: dict[str, Any] = {"kind": safe_label(typ)}
                for k in ("status", "outcome", "phase", "roundsStarted", "round", "finishReason", "exitCode", "toolName"):
                    if k in data:
                        meta[k] = safe_label(data[k])
                if typ == "tool/result":
                    msg = data.get("message") if isinstance(data.get("message"), dict) else {}
                    meta["error"] = bool(data.get("error") or msg.get("isError", False))
                if typ == "turn/end":
                    why = data.get("reason")
                    if isinstance(why, dict):
                        meta["reason"] = safe_label(why.get("kind"))
                _append_jsonl(events_path, log_lock, **meta)

        def _drain(client: Any) -> None:
            try:
                while True:
                    n = client.next_notification()
                    if n.method == "session.event":
                        _notice(n)
            except Exception as exc:
                _append_jsonl(events_path, log_lock, kind="observer-end", exception=type(exc).__name__)

        _append_jsonl(
            activity_path,
            log_lock,
            kind="opening",
            pid=os.getpid(),
            provider=config.provider,
            model=config.model,
            effort=config.reasoning_effort,
        )

        try:
            kwargs = _build_harness_kwargs(config, workdir, runtime_cwd, extra_env=proxy_env)
            with cls(**kwargs) as harness:
                session = harness.resume_session(session_id) if session_id else harness.start_session()
                if proxy is not None:
                    proxy.session_id = session.id

                if config.approval_requests:
                    policy = ApprovalPolicy(
                        allowed_tools=tuple(config.allowed_tools),
                        allowed_command_patterns=tuple(config.allowed_command_patterns),
                        denied_command_patterns=tuple(config.denied_command_patterns),
                        stop_file=stop_file,
                    )
                    _start_approval_thread(
                        harness.client,
                        policy,
                        session_id=session.id,
                        events_path=events_path,
                        log_lock=log_lock,
                        approvals_map=approvals_map,
                        guard=guard,
                    )

                cur_dir = Path(session.get_working_directory()).resolve()
                if cur_dir != workdir:
                    session.set_working_directory(str(workdir))

                binding_data = {
                    "session_id": session.id,
                    "workdir": str(workdir),
                    "provider": config.provider,
                    "model": config.model,
                    "reasoning_effort": config.reasoning_effort,
                    "updated_utc": _utc_iso(),
                }
                binding_path.write_text(json.dumps(binding_data, indent=2), encoding="utf-8")

                goal_state = _run_native_command(session, "/goal", "discover", activity_path, log_lock)
                if goal_file is not None and not goal_state.get("Status"):
                    goal_text = Path(goal_file).read_text(encoding="utf-8").strip()
                    if goal_text:
                        goal_state = _run_native_command(
                            session, f"/goal {goal_text}", "bind", activity_path, log_lock
                        )

                threading.Thread(target=_drain, args=(harness.client,), daemon=True).start()
                _append_jsonl(
                    activity_path,
                    log_lock,
                    kind="running",
                    session_id=session.id,
                    goal_status=goal_state.get("Status", "unbound"),
                )

                iterations = 0
                exit_status = "closed"
                while True:
                    if _stopping():
                        cur = _run_native_command(session, "/goal", "before-pause", activity_path, log_lock)
                        if cur.get("Status") == "active":
                            cur = _run_native_command(session, "/goal pause", "pause", activity_path, log_lock)
                        _append_jsonl(
                            activity_path,
                            log_lock,
                            kind="closed",
                            goal_status=cur.get("Status", "unbound"),
                        )
                        exit_status = "stopped"
                        break

                    proc = getattr(harness.client, "_proc", None)
                    if proc is not None and proc.poll() is not None:
                        raise RuntimeError("DeepSeekHarness runtime subprocess exited unexpectedly")

                    for item in sorted(control_dir.glob("*.txt")):
                        receipt = item.with_suffix(".accepted")
                        if receipt.exists():
                            continue
                        op = item.read_text(encoding="utf-8-sig").strip()
                        with receipt.open("x", encoding="ascii") as rf:
                            rf.write(_utc_iso())

                        if op == "status":
                            _run_native_command(session, "/goal", "status", activity_path, log_lock)
                        elif op == "pause":
                            _run_native_command(session, "/goal pause", "pause", activity_path, log_lock)
                        elif op == "resume":
                            cur = _run_native_command(session, "/goal", "pre-resume", activity_path, log_lock)
                            if cur.get("Status") in ("paused", "blocked"):
                                _run_native_command(session, "/goal resume", "resume", activity_path, log_lock)
                        elif op == "compact":
                            cur = _run_native_command(session, "/goal", "pre-compact", activity_path, log_lock)
                            if cur.get("Status") == "paused":
                                _run_native_command(session, "/compact", "compact", activity_path, log_lock)
                        elif op.startswith("bind "):
                            goal_text = op[5:].strip()
                            if goal_text:
                                _run_native_command(session, f"/goal {goal_text}", "bind", activity_path, log_lock)
                        elif op.startswith("steer "):
                            steer_text = op[6:].strip()
                            if steer_text:
                                harness.client.session_prompt(
                                    session.id,
                                    [{"type": "text", "text": steer_text}],
                                    time_zone=config.time_zone,
                                )
                                _append_jsonl(activity_path, log_lock, kind="steered", label=safe_label(item.stem))
                        else:
                            _append_jsonl(activity_path, log_lock, kind="control-ignored", label=safe_label(item.stem))

                    iterations += 1
                    if max_idle_iterations is not None and iterations >= max_idle_iterations:
                        exit_status = "max_iterations_reached"
                        break
                    time.sleep(poll_interval_seconds)

                return {
                    "status": exit_status,
                    "session_id": session.id,
                    "state_dir": str(state_path),
                    "binding_file": str(binding_path),
                }
        except Exception as exc:
            _append_jsonl(
                activity_path,
                log_lock,
                kind="failure",
                error=type(exc).__name__,
                hints=extract_error_hints(exc),
            )
            raise
        finally:
            if proxy is not None:
                proxy.shutdown()


def enqueue_control(state_dir: str | Path, command: str, *, label: str = "cmd") -> Path:
    """Atomically drop a control instruction into `<state_dir>/control/`."""
    cleaned_label = re.sub(r"[^A-Za-z0-9_-]", "-", label)[:32] or "cmd"
    control_dir = Path(state_dir).resolve() / "control"
    control_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = control_dir / f"{stamp}-{cleaned_label}.txt"
    tmp = control_dir / f".tmp-{stamp}-{cleaned_label}"
    tmp.write_text(command.strip() + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def write_stop(state_dir: str | Path, reason: str = "manual stop") -> Path:
    """Create the STOP sentinel file to halt a supervised host cleanly."""
    stop_path = Path(state_dir).resolve() / "STOP"
    stop_path.parent.mkdir(parents=True, exist_ok=True)
    stop_path.write_text(f"{_utc_iso()} {sanitize_text(reason, max_len=200)}\n", encoding="utf-8")
    return stop_path


def _read_jsonl_tail(path: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[dict[str, Any]] = []
    for raw in lines[-limit:]:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def read_status_snapshot(state_dir: str | Path) -> dict[str, Any]:
    """Read-only summary of binding, activity, events, audit proxy logs, and control queue."""
    state_path = Path(state_dir).resolve()
    binding_path = state_path / "binding.json"
    binding = (
        json.loads(binding_path.read_text(encoding="utf-8"))
        if binding_path.is_file()
        else None
    )
    activities = _read_jsonl_tail(state_path / "activity.jsonl", limit=50)
    events = _read_jsonl_tail(state_path / "events.jsonl", limit=200)
    audits = _read_jsonl_tail(state_path / "requests.jsonl", limit=200)

    event_counts = Counter(str(e.get("kind", "unknown")) for e in events)
    audit_statuses = Counter(
        str(a.get("status")) for a in audits if a.get("stage") == "provider"
    )
    audit_mismatches = sum(1 for a in audits if a.get("mismatch"))

    control_dir = state_path / "control"
    pending_controls: list[str] = []
    if control_dir.is_dir():
        for item in sorted(control_dir.glob("*.txt")):
            if not item.with_suffix(".accepted").exists():
                pending_controls.append(item.name)

    return {
        "state_dir": str(state_path),
        "stop_present": (state_path / "STOP").exists(),
        "binding": binding,
        "latest_activity": activities[-1] if activities else None,
        "recent_events": events[-5:],
        "event_counts": dict(event_counts),
        "audit": {
            "total_records": len(audits),
            "provider_statuses": dict(audit_statuses),
            "mismatches": audit_mismatches,
        },
        "pending_controls": pending_controls,
    }
