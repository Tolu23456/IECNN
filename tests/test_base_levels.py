"""Pure-Python tests for composition-depth levels.

Regression: a merge of two raw bytes has depth 0, and the level loop used to
start at 1, which zeroed 522 of the 8,192 v4 rows -- including " t", "he",
" a", "in".  These tests run without torch.
"""
import pytest

from models.base_levels import depth_levels
from UBM.tokenizer import UBM

VOCAB = "UBM/vocab_v4.json"


def _parts():
    ubm = UBM.load(VOCAB)
    return ubm, [b.parts for b in ubm.bases]


def test_every_merged_id_is_in_exactly_one_level():
    ubm, parts = _parts()
    levels, max_depth = depth_levels(parts)
    seen = {}
    for d, ids in enumerate(levels):
        for i in ids:
            assert i not in seen, (i, seen[i], d)
            seen[i] = d
    merged = {i for i, p in enumerate(parts) if p is not None}
    assert set(seen) == merged
    assert all(0 <= seen[i] <= max_depth for i in merged)


def test_depth_zero_merges_of_two_bytes_are_present():
    ubm, parts = _parts()
    levels, _ = depth_levels(parts)
    zero = levels[0]
    assert len(zero) > 400
    for i in zero:
        left, right = parts[i]
        assert left < 256 and right < 256
    bytes_zero = {ubm.bases[i].bytes for i in zero}
    assert b" t" in bytes_zero and b"he" in bytes_zero


def test_composition_value_matches_byte_expansion():
    """Integer-vector fingerprint: sum of the leaf rows == the expansion bits."""
    ubm, parts = _parts()
    levels, _ = depth_levels(parts)
    rows = [1 << i for i in range(256)]
    rows += [0] * (len(parts) - 256)
    for ids in levels:
        for i in ids:
            left, right = parts[i]
            rows[i] = rows[left] + rows[right]
    for i, p in enumerate(parts):
        if p is None:
            continue
        want = sum(1 << b for b in ubm.expand(i))
        assert rows[i] == want, i
