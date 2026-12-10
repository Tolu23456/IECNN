"""Pure-math tests for scripts/probe_key_geometry.py (no torch, no checkpoint).

The checkpoint reader itself is exercised on real artifacts by running the
script; these tests pin the numerics that decide the verdict: the participation
ratio must return ~d for isotropic rows, ~1 for rank-1 rows, and exactly 0 when
the rows are identical (a shared-key checkpoint has no between-dot variance).
"""
import math

import pytest

kg = pytest.importorskip("scripts.probe_key_geometry")


def test_contiguous_strides():
    assert kg._contig([3, 4]) == [4, 1]
    assert kg._contig([2, 3, 4]) == [12, 4, 1]
    assert kg._contig(()) == []


def test_tensor_flat_contiguous_and_strided():
    st = kg.Storage("FloatStorage", "0", 8)
    st.data = list(range(8))
    assert kg.Tensor(st, 0, (2, 3), (3, 1)).flat() == [0, 1, 2, 3, 4, 5]
    # transpose view of the same storage: [[0,3],[1,4],[2,5]]
    assert kg.Tensor(st, 0, (3, 2), (1, 3)).flat() == [0, 3, 1, 4, 2, 5]


def test_jacobi_recovers_known_eigenvalues():
    ev = kg.jacobi_eig([[2.0, 1.0], [1.0, 2.0]])
    assert ev[0] == pytest.approx(3.0, abs=1e-9)
    assert ev[1] == pytest.approx(1.0, abs=1e-9)
    ev = kg.jacobi_eig([[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    assert ev == pytest.approx([3.0, 2.0, 1.0], abs=1e-12)


def test_participation_ratio_of_isotropic_rows_is_the_dimension():
    rows = kg._gauss(600, 6, seed=7)
    pr, top1 = kg.participation_ratio(rows)
    assert 5.4 < pr <= 6.0, pr
    assert top1 < 0.35, top1


def test_participation_ratio_of_rank_one_rows_is_one():
    base = [1.0, 2.0, -0.5, 3.0]
    rows = [[c * v for v in base] for c in (0.1, 0.3, -1.0, 2.0, 5.0)]
    pr, _ = kg.participation_ratio(rows)
    assert pr == pytest.approx(1.0, abs=1e-6)


def test_identical_rows_have_no_variance():
    # a shared-key checkpoint's dots are identical: the between-dot PR must be
    # exactly 0, not a floating-point-noise ratio.
    rows = [[0.3, -1.2, 4.0] for _ in range(9)]
    assert kg.participation_ratio(rows) == (0.0, 0.0)


def test_gauss_is_deterministic_and_seeded():
    a = kg._gauss(4, 3, seed=11)
    assert a == kg._gauss(4, 3, seed=11)
    assert a != kg._gauss(4, 3, seed=12)
    assert len(a) == 4 and all(len(r) == 3 for r in a)
