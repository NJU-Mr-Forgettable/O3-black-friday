#!/usr/bin/env python3
"""Run the official checker from the selected immutable data package."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    args = parser.parse_args()

    checker = args.data_dir.resolve() / "check_submission.py"
    if not checker.is_file():
        raise FileNotFoundError(f"找不到官方检查器：{checker}")
    command = [sys.executable, str(checker), str(args.submission.resolve()), "--dir", str(args.data_dir.resolve())]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

