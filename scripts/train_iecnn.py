#!/usr/bin/env python3
"""Wrapper so train.py can be run directly from a checkout.

    PYTHONPATH=src python3 scripts/train_iecnn.py --config configs/v0_tiny.json ...
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.train import main  # noqa: E402

if __name__ == "__main__":
    main()
