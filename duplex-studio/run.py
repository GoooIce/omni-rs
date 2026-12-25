#!/usr/bin/env python3
"""Convenience launcher: `python3 duplex-studio/run.py serve`."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from duplex_studio.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
