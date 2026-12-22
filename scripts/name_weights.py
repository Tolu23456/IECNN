"""Per-byte loss weights for the copy-name fine-tune.

The free-running probe says the missing skill is INITIATION: with 0 bytes of the
name in the prompt the model answers 0/20, with 1 byte 3/20, with 2 bytes 17/20.
From 2 prompt bytes on the model starts continuing the name.  The first two
bytes therefore need a direct training signal, and the labels are free: each generated name repeats 3-6 times
inside its own story.

`mark_name_weights` returns one byte per corpus byte (1 = normal, W = a
name-start offset) so the trainer can upweight exactly those positions without
a second copy of the corpus.  Kept torch-free so the marker is unit-tested on a
box without torch.
"""
from __future__ import annotations

import re


def mark_name_weights(text: str, names, weight: int = 10,
                      offsets=(0, 1), skip_first: bool = True) -> bytes:
    """One weight byte per UTF-8 byte of `text`.

    A position is marked when it is byte `off` of a WHOLE-WORD occurrence of a
    name.  `\\b` matters: without it `Ann` would also mark the start of `Anna`,
    which is a different entity.
    """
    raw = text.encode("utf-8")
    w = bytearray(b"\x01" * len(raw))
    lim = int(weight)
    for name in names:
        pat = re.compile(r"\b" + re.escape(name) + r"\b")
        nbytes = len(name.encode("utf-8"))
        matches = list(pat.finditer(text))
        for m in (matches[1:] if skip_first else matches):
            base = len(text[:m.start()].encode("utf-8"))
            for off in offsets:
                if 0 <= int(off) < nbytes:
                    w[base + int(off)] = lim
    return bytes(w)


def weight_index(starts, t: int) -> list[list[int]]:
    """Corpus indices of the weight for each loss position.

    The model sees `x = train[i:i+t]` and is scored on `y = train[i+1:i+1+t]`,
    so loss position j is credited against corpus byte `i+1+j`.  Getting this
    one wrong silently upweights the byte before every name start, which is
    exactly the wrong byte, so the offset is a tested helper rather than an
    inline expression.
    """
    return [[int(s) + 1 + j for j in range(int(t))] for s in starts]
