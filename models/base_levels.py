"""Composition-depth levels for a UBM vocabulary (torch-free).

`CompositionalBaseEmbedding` builds base rows level by level: a merge's row is
the sum of its two parts' rows, so every part must already be built when the
merge is written.

The byte bases are depth -1 ("already built": they are the shared table) and a
merge of two leaves is depth 0, NOT depth 1.  An earlier version started the
level loop at 1, which silently skipped **every merge of two raw bytes** -- 522
of the 8,192 v4 ids, including the most frequent English bases (" t", "he",
" a", "in", " s", " w", "re", "nd").  Those rows stayed zero for the whole
training run.  The rule lives here, without torch, so a plain test can assert
that every merged id is in exactly one level.
"""
from __future__ import annotations


def depth_levels(parts, n_bytes: int = 256):
    """(levels, max_depth) where levels[d] lists ids whose composition depth is d.

    `parts[i]` is (left, right) or None.  Ids with `parts is None` are leaves
    (byte rows or specials) and are not in any level: bytes are the shared
    table and specials stay zero.
    """
    n = len(parts)
    depth = [-1] * n
    for i in range(n):
        p = parts[i]
        if p is not None:
            depth[i] = 1 + max(depth[p[0]], depth[p[1]])
    max_depth = max(depth) if depth else -1
    levels = [[i for i in range(n) if depth[i] == d]
              for d in range(0, max_depth + 1)]
    return levels, max_depth
