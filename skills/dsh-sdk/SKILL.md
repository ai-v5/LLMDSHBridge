---
name: dsh-sdk
description: >-
  Orchestrate private or local DeepSeek Harness (dsh) SDK sessions from
  Antigravity or Codex as a custom Planner+Executor workflow: either Mode A
  (synchronous single-turn task delegation) or Mode B (long-running supervised
  /goal daemon with file-queue steering, audit proxy, approval allowlisting,
  and /schedule periodic checks). Use when offloading high-token execution,
  parameter sweeps, or autonomous optimization loops to a free/private DSH
  endpoint while keeping high-level planning and review on the main model.
---

# DSH SDK Orchestration Skill

Delegate token-heavy implementation, test loops, or long-horizon optimization to a private/local DeepSeek Harness (`deepseek_harness`) instance while keeping planning, code review, and final decisions on your primary frontier model.

## Script Entry Point

Run all commands through [dsh_ctl.py](./scripts/dsh_ctl.py) (requires Python 3.10+, `pydantic>=2.0`, `deepseek-harness`, and `dsh` in `PATH` or `DSH_BIN`):

```bash
python skills/dsh-sdk/scripts/dsh_ctl.py doctor
```

For full architecture, `/schedule` setup, and security details, read [architecture.md](./references/architecture.md).

## Mode A: Single-Turn Executor (Custom Orchestrator)

Use Mode A for scoped tasks (writing tests, running sweeps, implementing an agreed patch) and reviewing the result before deciding the next step:

1. Initialize a state directory if needed:
   ```bash
   python skills/dsh-sdk/scripts/dsh_ctl.py init --state-dir <state_dir> --workdir <repo_workdir>
   ```
2. Dispatch one turn (new or existing `--session-id`):
   ```bash
   python skills/dsh-sdk/scripts/dsh_ctl.py turn \
     --state-dir <state_dir> \
     --config <state_dir>/dsh-config.json \
     --run-key step-01 \
     --prompt-file <prompt_file>
   ```
3. Inspect `<state_dir>/step-01.result.txt` and `<state_dir>/step-01.events.jsonl`, then verify workspace diffs yourself.

## Mode B: Supervised `/goal` Daemon (Autonomous Long Run)

Use Mode B when DSH should autonomously iterate on an isolated worktree/device over hours while you supervise periodically:

1. Configure `dsh-config.json` (enable `approval_requests`, `allowed_command_patterns`, and `audit_proxy` as needed).
2. Start the host daemon in the background (or with `IsDaemon=true`):
   ```bash
   python skills/dsh-sdk/scripts/dsh_ctl.py host \
     --state-dir <state_dir> \
     --config <state_dir>/dsh-config.json \
     --goal-file <state_dir>/goal.txt
   ```
3. Monitor read-only status anytime (or attach a `/schedule` cron job to check every 30–60 minutes):
   ```bash
   python skills/dsh-sdk/scripts/dsh_ctl.py status --state-dir <state_dir>
   ```
4. Intervene only when needed via the file queue (`control/*.txt`):
   ```bash
   python skills/dsh-sdk/scripts/dsh_ctl.py control --state-dir <state_dir> steer --text "Fix alignment check before running next sweep."
   python skills/dsh-sdk/scripts/dsh_ctl.py control --state-dir <state_dir> pause
   python skills/dsh-sdk/scripts/dsh_ctl.py control --state-dir <state_dir> resume
   python skills/dsh-sdk/scripts/dsh_ctl.py control --state-dir <state_dir> compact
   ```
5. Halt cleanly (`host` pauses `/goal` and exits):
   ```bash
   python skills/dsh-sdk/scripts/dsh_ctl.py stop --state-dir <state_dir> --reason "session complete"
   ```

## Safety Guardrails

- **Never** hardcode API keys, private IPs, or personal paths into shared configs or skills; pass via `DSH_*` env vars or gitignored local configs.
- Enable `approval_requests: true` with strict `allowed_command_patterns` and `denied_command_patterns` when running unattended `/goal` loops on shared hardware or contest repos.
- Always isolate long-running workers in dedicated worktrees/directories so concurrent sessions never collide.
