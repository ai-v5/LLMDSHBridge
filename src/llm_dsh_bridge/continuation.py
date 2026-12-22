"""Optional completion hint on an already scheduled, adjacent turn.

No extra request, tool replay, prompt recovery or session creation.
"""
import hashlib
import json
import os
from pathlib import Path
import re


def _limited(state, key, session):
    path = state / (key + ".events.jsonl")
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 16384))
        tail = stream.read().splitlines()
    if len(tail) < 2:
        return False
    end, record = map(json.loads, tail[-2:])
    return (end.get("kind") == "turn/end" and end.get("reason") == "max-tokens"
            and record.get("kind") == "turn/summary" and record.get("run_key") == key
            and record.get("session_id") == session and record.get("finish_reason") == "max-tokens"
            and record.get("audit_mismatch") in (None, False)
            and record.get("audit_confirmed") is not False)


def completion_hint(launcher, state_dir, prompt_file, key, session):
    """Enable per state using a marker beside the explicitly selected launcher."""
    if not all(isinstance(x, str) and x for x in (launcher, state_dir, prompt_file, key, session)):
        return ""
    try:
        match = re.fullmatch(r"([A-Za-z0-9_.-]{1,54}_r)([1-9][0-9]{0,8})", key)
        if not match or not Path(launcher).is_absolute():
            return ""
        prefix, digits = match.groups()
        number = int(digits)
        if number < 2:
            return ""
        state = Path(state_dir).resolve(strict=True)
        prompt = Path(prompt_file)
        if (prompt.is_symlink() or prompt.resolve(strict=True).parent != state.parent
                or prompt.name != f"round_{number}.prompt.txt"
                or any((folder / "STOP").exists() for folder in (state, state.parent))
                or (state / (key + ".events.jsonl")).exists()):
            return ""
        root = Path(launcher).resolve(strict=True).parent / "continue-on-limit"
        if root.resolve(strict=True) != root:
            return ""
        scope = hashlib.sha256(os.path.normcase(str(state)).encode()).hexdigest()
        flag = root / (scope + ".enabled")
        if not flag.is_file() or flag.is_symlink() or flag.stat().st_size:
            return ""
        if not _limited(state, prefix + str(number - 1), session):
            return ""
        repeated = number > 2 and _limited(state, prefix + str(number - 2), session)
        marker = hashlib.sha256((scope + ":" + key).encode()).hexdigest()
        with (root / (marker + ".issued")).open("x", encoding="ascii") as out:
            out.write("brief" if repeated else "continue")
        mode = ("连续超限。只用现有证据简短收尾，先写规定的结果，列明未决项。"
                if repeated else "继续上回合因输出上限中断的答复。只补未完成的结论，先写规定的结果。")
        return ("\n\n" + mode + "本轮沿用当前任务约束和本轮编号。仅整理已有信息，"
                "不重新发起提交、测评、资源申请或其他外部操作。结果不明的操作仅核对已有回执，"
                "不得重发。没有证据时标为未确认。")
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError, RecursionError):
        return ""
