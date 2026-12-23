"""Small synthetic byte streams for the G3 synthetic gate."""
from __future__ import annotations

import random

TASKS = ("pattern", "copy", "repair")


def make_stream(task: str, n: int, seed: int = 0) -> bytes:
    """Return ``n`` deterministic bytes for a synthetic gate task.

    pattern - periodic ``abc`` continuation.
    copy    - a random 12-symbol motif repeated (fit within a 12-token prefix
              so the next block is identifiable from the prefix alone).
    repair  - block-constant runs of length 4 from an 8-symbol cycle; adjacent
              spots in a block share a symbol while block boundaries change it.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    rng = random.Random(seed)
    if task == "pattern":
        motif = b"abc"
        return (motif * (n // len(motif) + 1))[:n]
    if task == "copy":
        alphabet = b"abcdefgh"
        motif = bytes(rng.choice(alphabet) for _ in range(12))
        return (motif * (n // len(motif) + 1))[:n]
    if task == "repair":
        out = bytearray()
        symbol = 0
        while len(out) < n:
            out.extend(bytes([ord("a") + (symbol % 8)]) * 4)
            symbol += 1
        return bytes(out[:n])
    raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
