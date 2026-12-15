"""Tests for runner (Mode A & Mode B) and CLI using a mock DeepSeekHarness."""

from __future__ import annotations

import json
import queue
import tempfile
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_dsh_bridge.cli import main as cli_main
from llm_dsh_bridge.config import DshSkillConfig
from llm_dsh_bridge.runner import (
    enqueue_control,
    read_status_snapshot,
    run_goal_host,
    run_turn,
    write_stop,
)


@dataclass
class _FakeNote:
    method: str
    payload: dict[str, Any]


@dataclass
class _FakeRunResult:
    session_id: str
    final_response: str
    finish_reason: str | None
    events: list[dict[str, Any]]
    notifications: list[Any]


class _FakeProc:
    def poll(self) -> int | None:
        return None


class _FakeClient:
    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state
        self._proc = _FakeProc()
        self._notif_q: queue.Queue[_FakeNote] = queue.Queue()
        self._req_q: queue.Queue[Any] = queue.Queue()
        self.queries: list[str] = []
        self.steers: list[str] = []

    def next_notification(self) -> _FakeNote:
        item = self._notif_q.get(timeout=5.0)
        if item is None:
            raise EOFError("closed")
        return item

    def next_request(self) -> Any:
        raise EOFError("no requests")

    def request(self, method: str, params: dict[str, Any], *, response_model: Any, timeout_seconds: float | None = None) -> Any:
        text = str(params["contentBlocks"][0]["text"])
        self.queries.append(text)
        if text == "/goal":
            status = self._state["goal_status"]
            reply_text = f"Status: {status}\nRounds: 1\n" if status else "No goal is currently set.\n"
        elif text.startswith("/goal pause"):
            self._state["goal_status"] = "paused"
            reply_text = "Status: paused\n"
        elif text.startswith("/goal resume"):
            self._state["goal_status"] = "active"
            reply_text = "Status: active\n"
        elif text.startswith("/goal "):
            self._state["goal_status"] = "active"
            reply_text = "Status: active\n"
        elif text == "/compact":
            reply_text = "Compacted.\n"
        else:
            reply_text = "OK\n"
        return response_model(kind="command", execution={"result": {"kind": "success", "text": reply_text}})

    def session_prompt(self, session_id: str, content_blocks: list[dict[str, Any]], *, time_zone: str | None = None) -> str:
        self.steers.append(str(content_blocks[0]["text"]))
        return "msg-1"

    def close(self) -> None:
        self._notif_q.put(None)  # type: ignore[arg-type]


class _FakeSession:
    def __init__(self, harness: "_FakeHarness", session_id: str, workdir: str) -> None:
        self.harness = harness
        self.id = session_id
        self._workdir = workdir

    def get_working_directory(self) -> str:
        return self._workdir

    def set_working_directory(self, path: str) -> str:
        self._workdir = path
        return path

    def run(self, prompt: str, *, on_notification: Any = None, time_zone: str | None = None) -> _FakeRunResult:
        self.harness._state["prompts"].append(prompt)
        note = _FakeNote(
            method="session.event",
            payload={
                "sessionId": self.id,
                "event": {"type": "turn/end", "data": {"reason": {"kind": "completed"}}},
            },
        )
        if on_notification:
            on_notification(note)
        return _FakeRunResult(
            session_id=self.id,
            final_response="OK\nAuthorization: Bearer secret_to_strip",
            finish_reason="completed",
            events=[],
            notifications=[note],
        )


class _FakeHarness:
    last_state: dict[str, Any] = {}

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self._state = {"goal_status": None, "prompts": []}
        _FakeHarness.last_state = self._state
        self.client = _FakeClient(self._state)

    def __enter__(self) -> "_FakeHarness":
        return self

    def __exit__(self, *_args: object) -> None:
        self.client.close()

    def start_session(self, session_id: str | None = None) -> _FakeSession:
        return _FakeSession(self, session_id or "session-fake-1", self.kwargs["cwd"])

    def resume_session(self, session_id: str, options: dict[str, Any] | None = None) -> _FakeSession:
        return _FakeSession(self, session_id, self.kwargs["cwd"])


class TestRunnerAndCli(unittest.TestCase):
    def test_mode_a_run_turn_sanitizes_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            cfg = DshSkillConfig(
                dsh_bin="dsh",
                workdir=tmp,
                runtime_cwd=tmp,
                provider="local-test",
                model="test-model",
            )
            summary = run_turn(
                cfg,
                prompt="check tests",
                state_dir=state_dir,
                run_key="step-1",
                harness_cls=_FakeHarness,
            )
            self.assertEqual(summary["session_id"], "session-fake-1")
            self.assertEqual(summary["finish_reason"], "completed")
            result_txt = Path(summary["result_file"]).read_text(encoding="utf-8")
            self.assertIn("OK", result_txt)
            self.assertNotIn("secret_to_strip", result_txt)
            self.assertIn("[redacted-sensitive-line]", result_txt)

    def test_mode_b_host_control_queue_and_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "host-state"
            goal_file = Path(tmp) / "goal.txt"
            goal_file.write_text("Optimize benchmark cleanly", encoding="utf-8")
            cfg = DshSkillConfig(
                dsh_bin="dsh",
                workdir=tmp,
                runtime_cwd=tmp,
                provider="local-test",
                model="test-model",
            )

            enqueue_control(state_dir, "steer focus on alignment", label="align")
            enqueue_control(state_dir, "pause", label="pause")
            enqueue_control(state_dir, "compact", label="compact")
            enqueue_control(state_dir, "resume", label="resume")

            def _stop_later() -> None:
                import time

                for _ in range(40):
                    accepted = list((state_dir / "control").glob("*.accepted"))
                    if len(accepted) >= 4:
                        write_stop(state_dir, reason="test done")
                        return
                    time.sleep(0.05)
                write_stop(state_dir, reason="timeout stop")

            stopper = threading.Thread(target=_stop_later, daemon=True)
            stopper.start()

            result = run_goal_host(
                cfg,
                state_dir=state_dir,
                goal_file=goal_file,
                poll_interval_seconds=0.05,
                harness_cls=_FakeHarness,
            )
            stopper.join(timeout=3.0)

            self.assertEqual(result["status"], "stopped")
            snap = read_status_snapshot(state_dir)
            self.assertTrue(snap["stop_present"])
            self.assertEqual(snap["pending_controls"], [])
            self.assertEqual(snap["binding"]["session_id"], "session-fake-1")

    def test_cli_init_status_stop_and_help(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "cli-state"
            self.assertEqual(cli_main(["init", "--state-dir", str(state_dir)]), 0)
            self.assertTrue((state_dir / "dsh-config.json").is_file())
            self.assertTrue((state_dir / "sdk.patch.yml").is_file())

            self.assertEqual(cli_main(["control", "--state-dir", str(state_dir), "steer", "--text", "hello"]), 0)
            snap = read_status_snapshot(state_dir)
            self.assertEqual(len(snap["pending_controls"]), 1)

            self.assertEqual(cli_main(["status", "--state-dir", str(state_dir)]), 0)
            self.assertEqual(cli_main(["stop", "--state-dir", str(state_dir), "--reason", "cli test"]), 0)
            self.assertTrue((state_dir / "STOP").is_file())

            with self.assertRaises(SystemExit) as cm:
                cli_main(["--help"])
            self.assertEqual(cm.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
