"""Compositional base embeddings: a merged UBM base costs no vocabulary row.

A UBM base is a composition tree over the 256 byte bases (`parts`).  The
hybrid's input is base ids, but the model must not pay one embedding row per
base: at V=8192 and d=128 that is 1.05M parameters, ~2.4x the whole 835k
byte-level anchor.  Since composition is linear, a merged base's embedding is
exactly the sum of its two parts' embeddings.  The table is rebuilt level by
level from the SAME 256-row byte embedding the output head uses, so the
vocabulary adds zero parameters.

This module is deliberately small and torch-only (the runner and tests import
it).  The composition itself is one gather+add per merge depth.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def compose_from_parts(byte_rows: torch.Tensor, parts: list[tuple[int, int] | None],
                       n_bytes: int = 256) -> torch.Tensor:
    """Reference recursion: rows[i] = rows[left] + rows[right].

    `byte_rows` is [>=n_bytes, d]; `parts[i]` is (left, right) or None for a
    leaf/special.  Pure index arithmetic, no torch ops beyond indexing, so a
    pure-Python test can compare it with `UBM.expand`.
    """
    rows = [None] * len(parts)
    for i in range(n_bytes):
        rows[i] = byte_rows[i]
    for i in range(n_bytes, len(parts)):
        p = parts[i]
        if p is None:
            # a special/leaf above the byte range has no row of its own; the
            # module leaves it at zero, so the reference must too
            rows[i] = (byte_rows[i] if i < byte_rows.shape[0]
                       else torch.zeros_like(byte_rows[0]))
        else:
            rows[i] = rows[p[0]] + rows[p[1]]
    return torch.stack(rows, 0)


class CompositionalBaseEmbedding(nn.Module):
    """Map base ids -> d-vectors by summing byte rows along the parts tree.

    No parameters of its own: the ONLY embedding table is the caller's
    [256, d] byte table (shared with the tied output head).  `levels` groups
    merged ids by composition depth so the table is built with <= max_depth
    vectorised gather/adds per forward instead of a Python loop over V.
    """

    def __init__(self, ubm, d: int):
        super().__init__()
        parts = [b.parts for b in ubm.bases]
        n = len(parts)
        depth = [-1] * n              # bytes/specials = -1 (already built)
        for i in range(n):
            p = parts[i]
            if p is None:
                depth[i] = -1
            else:
                depth[i] = 1 + max(depth[p[0]], depth[p[1]])
        self.register_buffer("parts_left", torch.tensor(
            [p[0] if p else -1 for p in parts], dtype=torch.long),
            persistent=False)
        self.register_buffer("parts_right", torch.tensor(
            [p[1] if p else -1 for p in parts], dtype=torch.long),
            persistent=False)
        self.register_buffer("vocab_size", torch.tensor(n), persistent=False)
        self.d = d
        self.max_depth = max(depth) if depth else 0
        self.level_ids = [
            torch.tensor([i for i in range(n) if depth[i] == lvl],
                         dtype=torch.long)
            for lvl in range(1, self.max_depth + 1)
        ]

    def table(self, byte_rows: torch.Tensor) -> torch.Tensor:
        """[256, d] byte rows -> [V, d] composed table (level by level)."""
        n = int(self.vocab_size)
        out = byte_rows.new_zeros((n, self.d))
        nb = min(byte_rows.shape[0], 256)
        out[:nb] = byte_rows[:nb]
        for ids in self.level_ids:
            ids = ids.to(byte_rows.device)
            left = self.parts_left[ids]
            right = self.parts_right[ids]
            out[ids] = out[left] + out[right]
        return out

    def forward(self, base_ids: torch.Tensor, byte_rows: torch.Tensor) -> torch.Tensor:
        """[B, T] base ids -> [B, T, d] embeddings (byte_rows = shared table)."""
        table = self.table(byte_rows)
        return table[base_ids.long()]
