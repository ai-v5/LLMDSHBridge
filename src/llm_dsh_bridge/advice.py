"""Operator-owned, write-once advice for ordinary foreground turns.

Only the directory beside the selected launcher is trusted. Each state has
its own mailbox under turn-guidance/advice-inbox. No polling or extra turns.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

_KEY = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_REF = re.compile(r"[0-9a-f]{64}")
_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, OverflowError)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _mailbox(launcher: str, state: Path) -> Path:
    if not Path(launcher).is_absolute() or not state.is_dir():
        raise ValueError("An absolute launcher and existing state directory are required")
    program = Path(launcher).resolve(strict=True)
    if not program.is_file():
        raise ValueError("Invalid launcher")
    path = program.parent
    if os.name == "nt" and path.drive.endswith(":"):
        # State and message digests add 130 characters to the path.
        path = Path("\\\\?\\" + str(path))
    for part in ("turn-guidance", "advice-inbox", _hash(os.path.normcase(str(state)))):
        path = path / part
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("Redirected inbox")
    return path


def _stopped(state: Path) -> bool:
    return (state / "STOP").exists() or (state.parent / "STOP").exists()


def _create(path: Path, record: dict) -> bool:
    """Publish complete bytes without replacing a concurrent writer's file."""
    data = json.dumps(record, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(data) > 8192:
        raise ValueError("Advice record too large")
    temp = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    try:
        with temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        try:
            if os.name == "nt":
                os.rename(temp.name, path)  # Windows refuses an existing destination.
            else:
                os.link(temp.name, path)
        except FileExistsError:
            return False
        return True
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _read(path: Path) -> dict:
    if not path.is_file() or path.resolve() != path:
        raise ValueError("Invalid record path")
    with path.open("rb") as stream:
        data = stream.read(8193)
    if len(data) > 8192:
        raise ValueError("Oversize record")
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise ValueError("Invalid record")
    return obj


def _message(box: Path, note: str, prompts: list[str], created: float, expires: float,
             session: str | None) -> dict:
    if (not isinstance(note, str) or not note.strip() or len(note.encode("utf-8")) > 4096
            or not isinstance(prompts, list) or not 1 <= len(prompts) <= 16
            or not all(isinstance(p, str) and _KEY.fullmatch(p) and p not in (".", "..") for p in prompts)
            or (session is not None and not _REF.fullmatch(session))
            or not math.isfinite(created) or not created < expires <= created + 86400):
        raise ValueError("Invalid advice, prompt names or expiry")
    return dict(state=box.name, ref=_hash(box.name + "\n" + note), note=note,
                prompts=prompts, created=created, expires=expires, session=session)


def publish(launcher: str, state_dir: str, prompts: list[str], note: str, ttl: int = 3600,
            *, session_hash: str | None = None) -> str:
    """Queue once. Identical text for a state is idempotent, even after expiry."""
    state = Path(state_dir).resolve(strict=True)
    box = _mailbox(launcher, state)
    if _stopped(state):
        raise ValueError("Stopped state")
    now = time.time()
    msg = _message(box, note.strip(), prompts, now, now + ttl, session_hash)
    box.mkdir(parents=True, exist_ok=True)
    path = box / (msg["ref"] + ".json")
    if not _create(path, msg):
        prior = _read(path)
        if prior.get("note") != msg["note"] or prior.get("state") != box.name:
            raise ValueError("Existing advice record conflicts")
    return msg["ref"]


@dataclass(frozen=True)
class Claim:
    path: Path
    turn: str
    text: str
    session: str | None

    def finish(self, summary: dict) -> None:
        """A returned turn is not an endorsement of the advice."""
        try:
            if _hash(summary["run_key"]) == self.turn:
                _create(self.path.with_suffix(".finished"), dict(
                    turn=self.turn, at=time.time(), completed=(
                        summary.get("finish_reason") == "completed" and
                        (not self.session or self.session == _hash(summary.get("session_id") or "")))))
        except _ERRORS:
            pass  # A missing completion receipt stays unconfirmed. Never retry a turn.


def claim(launcher: str | None, state_dir: str, prompt_file: str | None, run_key: str | None,
          session_id: str | None = None) -> Claim | None:
    """Select at most one note per state/run. Never modify the policy file."""
    if not launcher or not prompt_file or not run_key or not _KEY.fullmatch(run_key):
        return None
    try:
        state = Path(state_dir).resolve(strict=True)
        source = Path(prompt_file).resolve(strict=True)
        if state.parent != source.parent or _stopped(state):
            return None
        box = _mailbox(launcher, state)
        turn = _hash(run_key)
        guard = box / (turn + ".turn")
        if not box.is_dir() or guard.exists():
            return None
        choices = []
        for path in box.glob("*.json"):
            if not _REF.fullmatch(path.stem) or path.with_suffix(".issued").exists():
                continue
            try:
                obj = _read(path)
                msg = _message(box, obj["note"], obj["prompts"], obj["created"], obj["expires"], obj["session"])
                if (msg == obj and msg["ref"] == path.stem and source.name in msg["prompts"]
                        and (not msg["session"] or msg["session"] == _hash(session_id or ""))
                        and msg["created"] <= time.time() < msg["expires"]):
                    choices.append((msg["created"], path, msg["note"], msg["expires"], msg["session"]))
            except _ERRORS:
                continue
        if choices:
            _, path, note, expires, session = min(choices)
            record = dict(turn=turn, ref=path.stem, at=time.time())
            if (_stopped(state) or record["at"] >= expires or not _create(guard, record)
                    or not _create(path.with_suffix(".issued"), record)):
                return None
            return Claim(path, turn, f"\n\n[Optional advice {path.stem[:12]}] "
                         "Follow existing instructions first. No new authority or extra runs.\n" + note, session)
    except _ERRORS:
        pass
    return None


def status(launcher: str, state_dir: str, ref: str) -> dict:
    if not _REF.fullmatch(ref):
        raise ValueError("Invalid advice reference")
    path = _mailbox(launcher, Path(state_dir).resolve(strict=True)) / (ref + ".json")
    item = _read(path)
    if item != _message(path.parent, item["note"], item["prompts"], item["created"], item["expires"], item["session"]) or item["ref"] != ref:
        raise ValueError("Inconsistent advice")
    result = dict(ref=ref, status="pending" if time.time() < item["expires"] else "expired")
    if path.with_suffix(".issued").exists():
        issued = _read(path.with_suffix(".issued"))
        if (issued["ref"] != ref or not _REF.fullmatch(issued["turn"])
                or not item["created"] <= issued["at"] < item["expires"]
                or _read(path.parent / (issued["turn"] + ".turn")) != issued):
            raise ValueError("Inconsistent issue receipt")
        result.update(status="issued", turn=issued["turn"], issued_at=issued["at"])
        if path.with_suffix(".finished").exists():
            end = _read(path.with_suffix(".finished"))
            if (end["turn"] != issued["turn"] or type(end["completed"]) is not bool
                    or not math.isfinite(end["at"]) or end["at"] < issued["at"]):
                raise ValueError("Inconsistent completion receipt")
            result.update(status="completed" if end["completed"] else "incomplete", finished_at=end["at"])
    return result
