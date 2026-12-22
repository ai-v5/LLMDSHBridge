"""Opt-in reminder for repeated single-file reads during an audit."""
import hashlib
import json
from pathlib import Path


def enabled(binary, state):
    if not binary or not Path(binary).is_absolute():
        return False
    try:
        folder = Path(binary).resolve(strict=True).parent / "read-limits"
        key = hashlib.sha256(str(state).encode()).hexdigest()
        marker = folder / (key + ".enabled")
        return (not folder.is_symlink() and not marker.is_symlink()
                and marker.is_file() and marker.stat().st_size == 0)
    except (OSError, RuntimeError, ValueError):
        return False


class ReadBudget:
    """Observe completed root steps. Never interrupt, restart or replay a run."""

    def __init__(self):
        self.done = False
        self.active = None
        self.files = {}

    def observe(self, kind, data, send):
        if self.done:
            return
        if kind == "turn/end":
            self.done = True
            return
        step = (data.get("turn"), data.get("step"))
        if kind == "step/start":
            self.active = step if all(type(x) is int for x in step) else None
            self.path = None
            self.calls = {}
            self.results = set()
            return
        if kind not in ("tool/call", "tool/result", "step/end"):
            return
        if self.active != step:
            self.active = None
            return
        if kind == "tool/call":
            args = data.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (ValueError, RecursionError):
                    args = None
            path = args.get("file_path") if isinstance(args, dict) else None
            call = data.get("callId")
            if not isinstance(call, str) or not call or call in self.calls:
                self.active = None
            elif (data.get("name") != "read" or not isinstance(path, str)
                    or not path or (self.path and self.path != path)):
                self.active = None
            else:
                self.path = path
                self.calls[call] = json.dumps(args, sort_keys=True)
        elif kind == "tool/result":
            msg = data.get("message")
            call = msg.get("toolCallId") if isinstance(msg, dict) else None
            if (not isinstance(call, str) or call not in self.calls or call in self.results
                    or msg.get("isError") or data.get("error")):
                self.active = None
            else:
                self.results.add(call)
        else:
            self.active = None
            if not self.calls or self.calls.keys() != self.results:
                return
            seen = self.files.setdefault((step[0], self.path), {})
            duplicates = 0
            for signature in self.calls.values():
                seen[signature] = seen.get(signature, 0) + 1
                duplicates += int(seen[signature] > 1)
            total = sum(seen.values())
            if duplicates and total >= 8 and total - len(seen) >= 4:
                self.done = True
                try:
                    send("Repeated read limit reached. Finish this audit now using existing evidence. "
                         "Report unresolved items explicitly. Only write required personal reports and self_score. No more reads, submissions or retries.")
                except Exception:
                    return "unconfirmed"
                return "queued"
