"""Redaction, label validation, and safe error summarization helpers."""

from __future__ import annotations

import re

_SECRET_LINE_RE = re.compile(
    r"(?i)(?:authorization\s*:|bearer\s+|api[_-]?key\s*[:=]|password\s*[:=]|"
    r"cookie\s*[:=]|(?:^|[^a-z])token\s*[:=]|private[_ -]?key|-----BEGIN\b|"
    r"\bsk-[a-z0-9_-]{8,})"
)
_SIGNED_URL_RE = re.compile(r"https?://\S+\?\S+")
_LONG_OPAQUE_RE = re.compile(r"[A-Za-z0-9_+/=.-]{48,}")
_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9_.:/@ -]{1,96}$")

_ERROR_HINT_RE = re.compile(
    r"\b(?:[45]\d\d|error|model|unavailable|timeout|network|rate|connection|"
    r"limit|auth|provider|permission|quota|aborted|empty|econnrefused|denied|"
    r"exhausted|model_not_found|unsupported|invalid|config|unauthorized|"
    r"exceeded|econnreset|missing|failed|fetch|not|found|cancelled|budget|"
    r"internal|occupied|closed|stopped|mismatch|goal|patch|cwd|workspace)\b",
    re.IGNORECASE,
)


def sanitize_text(text: object, max_len: int = 4000) -> str:
    """Remove lines containing credentials and mask signed URLs or long opaque tokens."""
    if text is None:
        return ""
    safe_lines: list[str] = []
    for line in str(text).splitlines():
        if _SECRET_LINE_RE.search(line):
            safe_lines.append("[redacted-sensitive-line]")
        else:
            cleaned = _SIGNED_URL_RE.sub("[redacted-url]", line)
            cleaned = _LONG_OPAQUE_RE.sub("[redacted-token]", cleaned)
            safe_lines.append(cleaned)
    joined = "\n".join(safe_lines)
    if max_len > 0 and len(joined) > max_len:
        return joined[:max_len] + "...[truncated]"
    return joined


def safe_label(value: object, fallback: str = "other") -> str:
    """Validate metadata labels against a strict printable ASCII allowlist."""
    text = str(value).strip() if value is not None else ""
    if _SAFE_LABEL_RE.fullmatch(text):
        return text
    return fallback


def extract_error_hints(exc_or_text: object, max_hints: int = 16) -> list[str]:
    """Extract safe diagnostic keywords from an exception or message without leaking secrets."""
    raw = str(exc_or_text)
    if _SECRET_LINE_RE.search(raw):
        return ["sensitive_error_omitted"]
    found = sorted({match.lower() for match in _ERROR_HINT_RE.findall(raw)})
    return found[:max_hints]
