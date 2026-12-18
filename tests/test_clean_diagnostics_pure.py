"""Torch-free tests for clean-lane diagnostics math and planning helpers."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from diagnostics.clean_metrics import (
    cosine_similarity,
    counted_token_prefix,
    covariance_eigenvalues,
    eigenvalue_summary,
    entropy,
    equal_length_batches,
    jacobi_eigenvalues,
    js_divergence,
    normalized_entropy,
    pairwise_cosine,
    routing_summary,
    routing_summary_from_moments,
    sample_indices,
    spectrum_summary,
)
from diagnostics.clean_lane import (
    _build_batches,
    _read_geometry_issues,
    _round_nested,
    _round_number,
)


def test_entropy_and_normalized_entropy():
    assert entropy([]) == 0.0
    assert entropy([1.0]) == 0.0
    assert entropy([0.0, 1.0]) == 0.0
    assert entropy([0.5, 0.5]) == pytest.approx(math.log(2))
    assert normalized_entropy([1.0]) == 0.0
    assert normalized_entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert normalized_entropy([0.25] * 4) == pytest.approx(1.0)


def test_js_divergence_bounds_and_symmetry():
    p = [1.0, 0.0]
    q = [0.0, 1.0]
    assert js_divergence(p, p) == pytest.approx(0.0)
    assert js_divergence(p, q) == pytest.approx(math.log(2))
    assert js_divergence(p, q) == pytest.approx(js_divergence(q, p))
    assert js_divergence([0.9, 0.1], [0.1, 0.9]) > 0.0
    with pytest.raises(ValueError):
        js_divergence([1.0], [0.5, 0.5])


def test_cosine_and_pairwise_cosine():
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    mat = pairwise_cosine([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    assert mat[0][0] == pytest.approx(1.0)
    assert mat[0][1] == pytest.approx(0.0)
    assert mat[0][2] == pytest.approx(-1.0)
    assert mat[0][2] == pytest.approx(mat[2][0])
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])


def test_jacobi_eigenvalues_small_symmetric_matrices():
    assert jacobi_eigenvalues([[2.0, 1.0], [1.0, 2.0]]) == pytest.approx(
        [3.0, 1.0], abs=1e-6)
    assert jacobi_eigenvalues([[0.0, 0.0], [0.0, 5.0]]) == pytest.approx(
        [5.0, 0.0], abs=1e-6)
    assert jacobi_eigenvalues([]) == []
    with pytest.raises(ValueError):
        jacobi_eigenvalues([[1.0, 2.0]])


def test_eigenvalue_summary_and_spectrum_summary():
    ev = eigenvalue_summary([4.0, 4.0], rank_tol=1e-6)
    assert ev["participation_ratio"] == pytest.approx(2.0)
    assert ev["rank"] == 2
    assert ev["top1_fraction"] == pytest.approx(0.5)
    assert ev["top_eigenvalue"] == pytest.approx(4.0)

    zero = eigenvalue_summary([0.0, 0.0])
    assert zero["rank"] == 0 and zero["participation_ratio"] == 0.0

    rows = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
    spec = spectrum_summary(rows)
    assert spec["participation_ratio"] == pytest.approx(2.0)
    assert spec["rank"] == 2
    assert spec["top1_fraction"] == pytest.approx(0.5)
    assert spec["dim"] == 2 and spec["n_rows"] == 4

    # m < d takes the Gram-matrix branch (m eigenvalues, zero padding ommitted).
    tall = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    evs = covariance_eigenvalues(tall)
    assert len(evs) == 3
    assert evs == pytest.approx([0.5, 0.5, 0.0], abs=1e-6)
    spec2 = spectrum_summary(tall)
    assert spec2["dim"] == 4 and spec2["n_rows"] == 3
    assert spec2["participation_ratio"] == pytest.approx(2.0)
    assert spec2["rank"] == 2

    rank1 = [[1.0, 2.0], [2.0, 4.0], [-1.0, -2.0], [-2.0, -4.0]]
    spec3 = spectrum_summary(rank1, rank_tol=1e-4)
    assert spec3["participation_ratio"] == pytest.approx(1.0, abs=1e-4)
    assert spec3["rank"] == 1
    assert spec3["top1_fraction"] == pytest.approx(1.0, abs=1e-4)


def test_equal_length_batches_groups_tail_and_respects_batch():
    ids = list(range(10))
    starts = list(range(0, 9, 4))               # [0, 4, 8]
    groups = list(equal_length_batches(starts, ids, context=4, batch=2))
    assert groups == [[0, 4], [8]]
    # batch limit splits equal-length windows
    groups2 = list(equal_length_batches(starts[:2], ids, context=4, batch=1))
    assert groups2 == [[0], [4]]
    assert list(equal_length_batches([], ids, context=4, batch=2)) == []


def test_counted_token_prefix_matches_eval_cut():
    lens = [2, 3, 1, 4]
    assert counted_token_prefix(lens, None) == 4
    assert counted_token_prefix(lens, 100) == 4
    assert counted_token_prefix(lens, 1) == 1
    assert counted_token_prefix(lens, 2) == 1
    assert counted_token_prefix(lens, 3) == 2       # crossing token included
    assert counted_token_prefix(lens, 5) == 2
    assert counted_token_prefix(lens, 6) == 3
    assert counted_token_prefix(lens, 0) == 1


def test_build_batches_full_and_truncated_plan():
    ids = list(range(10))
    expand_len = [1] * 10
    batches, n_counted, n_chars = _build_batches(
        ids, expand_len, context=4, batch_size=2, max_chars=None)
    assert n_counted == 9 and n_chars == 9
    assert len(batches) == 2
    xs0, ys0, L0, take0, n_rows0, ntok0 = batches[0]
    assert xs0 == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert ys0 == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert (L0, take0, n_rows0, ntok0) == (4, 8, 2, 8)
    xs1, ys1, L1, take1, n_rows1, ntok1 = batches[1]
    assert xs1 == [[8]] and ys1 == [[9]]
    assert (L1, take1, n_rows1, ntok1) == (1, 1, 1, 1)

    cut, n_counted_cut, n_chars_cut = _build_batches(
        ids, expand_len, context=4, batch_size=2, max_chars=3)
    assert n_counted_cut == 3 and n_chars_cut == 3
    assert len(cut) == 1
    assert cut[0][3] == 3                       # take trims mid-batch
    with pytest.raises(ValueError):
        _build_batches(ids[:1], [1], context=4, batch_size=2, max_chars=None)


def test_round_number_preserves_types_and_drops_nonfinite():
    assert _round_number(True) is True
    assert _round_number(7) == 7 and isinstance(_round_number(7), int)
    assert _round_number(1.23456789, 4) == 1.2346
    assert _round_number(float("inf")) is None
    assert _round_number(float("nan")) is None
    assert _round_number(None) is None
    assert _round_nested({"a": float("nan"), "b": [1.23456, True, 3]}, 2) == {
        "a": None, "b": [1.23, True, 3]}


def test_read_geometry_issues_are_attribute_based():
    dots = SimpleNamespace(read_heads=1, read_mode="soft")
    clean = SimpleNamespace(interleave=False, dots=dots)
    assert _read_geometry_issues(clean) == []
    assert any("interleave" in s for s in _read_geometry_issues(
        SimpleNamespace(interleave=True, dots=dots)))
    assert any("no dot population" in s for s in _read_geometry_issues(
        SimpleNamespace(interleave=False, dots=None)))
    assert any("read_heads" in s for s in _read_geometry_issues(
        SimpleNamespace(interleave=False,
                        dots=SimpleNamespace(read_heads=2, read_mode="soft"))))
    assert any("read_mode" in s for s in _read_geometry_issues(
        SimpleNamespace(interleave=False,
                        dots=SimpleNamespace(read_heads=1,
                                             read_mode="secluded"))))


def test_sample_indices_evenly_spaced_and_bounded():
    assert sample_indices(0, 10) == []
    assert sample_indices(10, 0) == []
    assert sample_indices(5, 10) == [0, 1, 2, 3, 4]
    assert sample_indices(10, 1) == [0]
    idx = sample_indices(10, 3)
    assert idx == [0, 4, 9]
    assert all(0 <= i < 10 for i in idx)
    assert idx == sorted(set(idx))


def test_routing_summary_from_moments_and_rows():
    uniform = routing_summary([[0.5, 0.5], [0.5, 0.5]])
    assert uniform["mean_weight"] == pytest.approx([0.5, 0.5])
    assert uniform["variance_mean"] == pytest.approx(0.0)
    assert uniform["normalized_variance"] == pytest.approx(0.0)
    assert uniform["entropy"] == pytest.approx(math.log(2))
    assert uniform["normalized_entropy"] == pytest.approx(1.0)
    assert uniform["effective_dots"] == pytest.approx(2.0)
    assert uniform["mean_effective_dots_position"] == pytest.approx(2.0)

    routed = routing_summary([[1.0, 0.0], [0.0, 1.0]])
    assert routed["mean_weight"] == pytest.approx([0.5, 0.5])
    assert routed["variance_mean"] == pytest.approx(0.25)
    # Default categorical max variance normalization (1/N): 0.25 / 0.5.
    assert routed["normalized_variance"] == pytest.approx(0.5)
    assert routed["effective_dots"] == pytest.approx(2.0)
    assert routed["mean_effective_dots_position"] == pytest.approx(1.0)
    assert routed["normalized_entropy"] == pytest.approx(0.0)

    manual = routing_summary_from_moments(
        2, [1.0, 1.0], [1.0, 1.0], 0.0, 2.0)
    assert manual == routed
    with pytest.raises(ValueError):
        routing_summary_from_moments(0, [1.0], [1.0], 0.0)
    with pytest.raises(ValueError):
        routing_summary([])
    with pytest.raises(ValueError):
        routing_summary([[1.0, 0.0], [1.0]])
