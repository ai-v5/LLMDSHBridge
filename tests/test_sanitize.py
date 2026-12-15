"""Tests for sanitization and metadata helpers."""

from __future__ import annotations

import unittest

from llm_dsh_bridge.sanitize import extract_error_hints, safe_label, sanitize_text


class TestSanitize(unittest.TestCase):
    def test_redacts_secret_lines_and_signed_urls(self) -> None:
        raw = (
            "normal line\n"
            "Authorization: Bearer supersecretvalue123\n"
            "api_key=sk-1234567890abcdef\n"
            "download https://example.com/file?sig=abc123&expires=999\n"
            f"blob={'A' * 64}\n"
        )
        cleaned = sanitize_text(raw)
        self.assertIn("normal line", cleaned)
        self.assertNotIn("supersecretvalue123", cleaned)
        self.assertNotIn("sk-1234567890abcdef", cleaned)
        self.assertNotIn("sig=abc123", cleaned)
        self.assertNotIn("A" * 64, cleaned)
        self.assertIn("[redacted-sensitive-line]", cleaned)
        self.assertIn("[redacted-url]", cleaned)
        self.assertIn("[redacted-token]", cleaned)

    def test_truncates_long_output(self) -> None:
        text = "x " * 200
        cleaned = sanitize_text(text, max_len=25)
        self.assertTrue(cleaned.endswith("...[truncated]"))
        self.assertEqual(len(cleaned), 25 + len("...[truncated]"))

    def test_safe_label_rejects_unsafe_characters(self) -> None:
        self.assertEqual(safe_label("turn/end"), "turn/end")
        self.assertEqual(safe_label("bad\nnewline"), "other")
        self.assertEqual(safe_label("x" * 120, fallback="long"), "long")

    def test_extract_error_hints_avoids_secret_leakage(self) -> None:
        self.assertEqual(
            extract_error_hints("Authorization: Bearer topsecret timeout 503"),
            ["sensitive_error_omitted"],
        )
        hints = extract_error_hints("HTTP 503 model unavailable timeout")
        self.assertEqual(hints, ["503", "model", "timeout", "unavailable"])


if __name__ == "__main__":
    unittest.main()
