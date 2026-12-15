#!/usr/bin/env python3
"""Zero-install wrapper entrypoint for the dsh-sdk skill."""

from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_src() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = repo_root / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


if __name__ == "__main__":
    _bootstrap_src()
    from llm_dsh_bridge.cli import main

    raise SystemExit(main())
