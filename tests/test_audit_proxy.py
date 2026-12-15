"""Tests for the loopback AuditProxyServer."""

from __future__ import annotations

import http.server
import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from llm_dsh_bridge.audit_proxy import AuditProxyServer


class _UpstreamStub(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:
        payload = json.dumps({"data": [{"id": "demo-model"}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(length)
        payload = json.dumps({"id": "resp-1", "choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class TestAuditProxyServer(unittest.TestCase):
    def setUp(self) -> None:
        self.upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamStub)
        self.upstream_thread = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        self.upstream_thread.start()
        self.upstream_url = f"http://127.0.0.1:{self.upstream.server_address[1]}"

    def tearDown(self) -> None:
        self.upstream.shutdown()
        self.upstream.server_close()
        self.upstream_thread.join(timeout=2.0)

    def test_forwards_and_logs_metadata_without_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "requests.jsonl"
            with AuditProxyServer(
                self.upstream_url,
                log_path,
                session_id="sess-1",
                expected_model="demo-model",
                expected_effort="max",
            ) as proxy:
                body = json.dumps(
                    {
                        "model": "demo-model",
                        "reasoning_effort": "max",
                        "messages": [{"role": "user", "content": "SECRET_PROMPT_BODY"}],
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{proxy.base_url}/chat/completions",
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": "Bearer TOP_SECRET_KEY",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    parsed = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(parsed["id"], "resp-1")

                self.assertTrue(proxy.confirmed.is_set())
                self.assertFalse(proxy.mismatch.is_set())

            raw_log = log_path.read_text(encoding="utf-8")
            self.assertNotIn("SECRET_PROMPT_BODY", raw_log)
            self.assertNotIn("TOP_SECRET_KEY", raw_log)
            records = [json.loads(line) for line in raw_log.splitlines()]
            self.assertEqual(records[0]["stage"], "outgoing")
            self.assertEqual(records[0]["model"], "demo-model")
            self.assertEqual(records[1]["stage"], "provider")
            self.assertEqual(records[1]["status"], 200)

    def test_flags_model_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "requests.jsonl"
            with AuditProxyServer(
                self.upstream_url,
                log_path,
                session_id="sess-2",
                expected_model="demo-model",
                expected_effort="max",
            ) as proxy:
                body = json.dumps({"model": "wrong-model", "reasoning_effort": "low"}).encode("utf-8")
                req = urllib.request.Request(
                    f"{proxy.base_url}/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)

                self.assertTrue(proxy.mismatch.is_set())


if __name__ == "__main__":
    unittest.main()
