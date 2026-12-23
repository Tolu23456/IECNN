#!/usr/bin/env python3
"""Generate tiny synthetic byte corpora for the G3 synthetic gate.

Tasks:
  pattern  - periodic abc... stream (next-block continuation)
  copy     - repeated random 12-symbol motif from a small alphabet (copy from prefix window)
  repair   - runs of one symbol with periodic block boundaries (block-level repair)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.synthetic import TASKS, make_stream  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--train-bytes", type=int, default=16384)
    p.add_argument("--val-bytes", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-seed", type=int, default=None,
                   help="defaults to --seed so copy motifs are shared")
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = make_stream(args.task, args.train_bytes, args.seed)
    val_seed = args.seed if args.val_seed is None else args.val_seed
    val = make_stream(args.task, args.val_bytes, val_seed)
    (out / "train.bin").write_bytes(train)
    (out / "val.bin").write_bytes(val)
    print(f"{args.task}: wrote {len(train)} train bytes and {len(val)} val bytes to {out}")


if __name__ == "__main__":
    main()
