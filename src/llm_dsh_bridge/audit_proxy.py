"""Loopback OpenAI-compatible metadata audit proxy without prompt/credential retention."""

from __future__ import annotations

import datetime as dt
import http.client
import http.server
import json
import threading
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


class AuditProxyServer:
    """Local HTTP proxy that forwards requests to an upstream OpenAI-compatible endpoint
    while logging only sanitized metadata (model, reasoning_effort, status, byte counts).
    """

    def __init__(
        self,
        upstream_url: str,
        log_path: str | Path,
        *,
        session_id: str = "",
        expected_model: str | None = None,
        expected_effort: str | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        timeout_seconds: float = 600.0,
    ) -> None:
        parsed = urlparse(upstream_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid upstream_url: {upstream_url!r}")
        self.upstream_scheme = parsed.scheme
        self.upstream_netloc = parsed.netloc
        self.upstream_base_path = parsed.path.rstrip("/")
        self.log_path = Path(log_path)
        self.session_id = session_id
        self.expected_model = expected_model
        self.expected_effort = expected_effort
        self.timeout_seconds = timeout_seconds

        self.confirmed = threading.Event()
        self.mismatch = threading.Event()
        self._lock = threading.Lock()
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.host = host
        self.port = port

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("AuditProxyServer is not started")
        return f"http://{self.host}:{self.server_port}/v1"

    @property
    def server_port(self) -> int:
        if self._server is None:
            raise RuntimeError("AuditProxyServer is not started")
        return int(self._server.server_address[1])

    def record(self, **fields: Any) -> None:
        entry = {
            "utc": _utc_iso(),
            "session_id": self.session_id,
            **fields,
        }
        line = json.dumps(entry, ensure_ascii=False)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.log_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")

    def start(self) -> "AuditProxyServer":
        if self._server is not None:
            return self
        proxy = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: object) -> None:
                return

            def _forward(self, method: str) -> None:
                rid = uuid.uuid4().hex[:12]
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length > 0 else b""

                meta: dict[str, Any] = {"request_bytes": len(body)}
                if body and method == "POST":
                    try:
                        parsed_body = json.loads(body.decode("utf-8"))
                        if isinstance(parsed_body, dict):
                            req_model = parsed_body.get("model")
                            req_effort = parsed_body.get("reasoning_effort") or (
                                (parsed_body.get("reasoning") or {}).get("effort")
                                if isinstance(parsed_body.get("reasoning"), dict)
                                else None
                            )
                            meta["model"] = req_model
                            meta["reasoning_effort"] = req_effort
                            mismatch_reasons: list[str] = []
                            if proxy.expected_model and req_model != proxy.expected_model:
                                mismatch_reasons.append("model")
                            if proxy.expected_effort and req_effort != proxy.expected_effort:
                                mismatch_reasons.append("reasoning_effort")
                            if mismatch_reasons:
                                meta["mismatch"] = mismatch_reasons
                                proxy.mismatch.set()
                            else:
                                proxy.confirmed.set()
                    except Exception:
                        meta["json_parse_error"] = True

                target_path = self.path
                if proxy.upstream_base_path and target_path.startswith("/v1"):
                    if proxy.upstream_base_path.endswith("/v1"):
                        target_path = proxy.upstream_base_path + target_path[3:]
                    else:
                        target_path = proxy.upstream_base_path + target_path
                elif proxy.upstream_base_path:
                    target_path = proxy.upstream_base_path + target_path

                proxy.record(stage="outgoing", local_id=rid, method=method, path=self.path, **meta)

                fwd_headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in ("host", "content-length", "connection", "accept-encoding")
                }
                fwd_headers["Content-Length"] = str(len(body))
                fwd_headers["Connection"] = "close"

                conn_cls = (
                    http.client.HTTPSConnection
                    if proxy.upstream_scheme == "https"
                    else http.client.HTTPConnection
                )
                conn = conn_cls(proxy.upstream_netloc, timeout=proxy.timeout_seconds)
                try:
                    conn.request(method, target_path, body=body if body else None, headers=fwd_headers)
                    resp = conn.getresponse()
                    resp_bytes = resp.read()
                    proxy.record(
                        stage="provider",
                        local_id=rid,
                        status=resp.status,
                        response_bytes=len(resp_bytes),
                    )
                    self.send_response(resp.status, resp.reason)
                    for hk, hv in resp.getheaders():
                        if hk.lower() in ("transfer-encoding", "connection", "content-length"):
                            continue
                        self.send_header(hk, hv)
                    self.send_header("Content-Length", str(len(resp_bytes)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if resp_bytes:
                        self.wfile.write(resp_bytes)
                except Exception as exc:
                    err_payload = json.dumps({"error": {"message": f"AuditProxy upstream error: {type(exc).__name__}"}}).encode("utf-8")
                    proxy.record(stage="provider_error", local_id=rid, error=type(exc).__name__)
                    self.send_response(502, "Bad Gateway")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_payload)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err_payload)
                finally:
                    conn.close()

            def do_GET(self) -> None:
                self._forward("GET")

            def do_POST(self) -> None:
                self._forward("POST")

        self._server = http.server.ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def shutdown(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "AuditProxyServer":
        return self.start()

    def __exit__(self, *_args: object) -> None:
        self.shutdown()
