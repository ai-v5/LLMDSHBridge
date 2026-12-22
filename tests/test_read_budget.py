import hashlib
import tempfile
import unittest
from pathlib import Path

from llm_dsh_bridge.read_budget import ReadBudget, enabled


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.b = ReadBudget()
        self.sent = []

    def batch(self, i, n, *, mixed=False, missing=False, send=None, page=False):
        def event(kind, **kw):
            return self.b.observe(kind, dict(turn=1, step=i, **kw), send or self.sent.append)

        event("step/start")
        for j in range(n):
            event("tool/call", name="other" if mixed and j == 0 else "read",
                  callId=str(j), arguments={"file_path": "example", "offset": j if page else 0})
        for j in reversed(range(n - int(missing))):
            event("tool/result", message={"toolCallId": str(j)})
        return event("step/end")

    def test_single_reminder_across_batches(self):
        self.batch(1, 5)
        self.assertFalse(self.sent)
        self.assertEqual(self.batch(2, 3), "queued")
        self.batch(3, 10)
        self.assertEqual(len(self.sent), 1)

    def test_invalid_and_incomplete(self):
        self.batch(1, 8, missing=True)
        self.batch(2, 8, mixed=True)
        self.batch(3, 3)
        self.batch(5, 4, page=True)
        self.b.observe("turn/end", {}, self.sent.append)
        self.batch(6, 8)
        self.assertFalse(self.sent)

    def test_distinct_pages(self):
        self.batch(1, 20, page=True)
        self.assertFalse(self.sent)

    def test_no_retry(self):
        def fail(text):
            raise TimeoutError()

        self.assertEqual(self.batch(1, 9, send=fail), "unconfirmed")
        self.batch(2, 10)
        self.assertFalse(self.sent)

    def test_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp).resolve() / "launcher"
            binary.touch()
            self.assertFalse(enabled(binary, "a"))
            folder = binary.parent / "read-limits"
            folder.mkdir()
            (folder / (hashlib.sha256(b"a").hexdigest() + ".enabled")).touch()
            self.assertTrue(enabled(binary, "a"))
            self.assertFalse(enabled(binary, "b"))
