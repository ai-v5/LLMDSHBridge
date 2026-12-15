# Architecture & Integration Guide

## 1. Why Wrap `DeepSeekHarness` Instead of Raw OpenAI Endpoints?

Connecting a supervisor agent directly to a raw `/v1/chat/completions` endpoint treats the local model as stateless inference and loses:
- Native `/goal` autonomous multi-round loops and checkpointing
- DeepSeek Harness compaction (`@deepseek-ai/dsh-compaction-basic`) and reasoning effort patches
- Per-tool `approval/request` gating (`approval_requests=True`)
- Session resumption (`resume_session`) with working directory verification

`llm-dsh-bridge` (`LLMDSHBridge`) preserves the full `DeepSeekHarness` runtime while giving Antigravity or Codex a deterministic CLI and file-based control plane.

## 2. Two Execution Patterns

### Pattern A: Turn-Based Executor (`turn`)
```text
Frontier Planner (Antigravity / Codex)
   │  writes scoped prompt + acceptance criteria
   ▼
dsh_ctl.py turn --prompt-file task.prompt
   │  runs one synchronous DeepSeekHarness session.run(...)
   ▼
<run_key>.result.txt + <run_key>.events.jsonl
   │  Planner inspects diff, metrics, and logs
   ▼
Accept, adjust, or dispatch next turn
```

### Pattern B: Supervised `/goal` Host (`host` + `control` + `status` + `stop`)
```text
Frontier Supervisor (/schedule every 30-60m)
   │  reads status snapshot + repo STATUS.md
   │  queues steer / pause / resume / compact when needed
   ▼
control/*.txt  ──▶  host.py loop (exclusive host.lock)
                       ├── DeepSeekHarness /goal daemon
                       ├── ApprovalPolicy thread (allow/deny tool calls)
                       └── AuditProxyServer (logs metadata only to requests.jsonl)
```

## 3. Combining with Antigravity `/schedule`

When supervising a Mode B `/goal` daemon from Antigravity:
1. Start `dsh_ctl.py host` as a background daemon (`IsDaemon=true`).
2. Schedule a recurring check (for example every 30 or 60 minutes) that runs:
   `python skills/dsh-sdk/scripts/dsh_ctl.py status --state-dir <state_dir>`
   and reads the worker's `STATUS.md` or latest benchmark results.
3. Keep normal inspection turns read-only; only enqueue `steer` or `pause` when the worker drifts, stalls, or hits a methodology error.

## 4. Installing into Antigravity or Codex

- **Antigravity (project-scoped)**: copy `skills/dsh-sdk` into `<repo>/.agents/skills/dsh-sdk`.
- **Antigravity (global)**: copy `skills/dsh-sdk` into `~/.gemini/config/skills/dsh-sdk`.
- **Codex**: copy `skills/dsh-sdk` into `~/.codex/skills/dsh-sdk` (or sync via your skill manager).
- Alternatively, install the Python package (`pip install -e .`) so `dsh-bridge` is available globally in `PATH`.
