"""Tests for `query_per_dot`: a content query owned by EACH dot.

Motivation (2026-12-09): the read audit says a dot's window read is one
effective slot (key participation ratio 1.55 of 16, ~1 nat over 8 slots)
because its query is a learned CONSTANT -- it can only ask "which fixed
offset is mine" and therefore converges to a lag. `query_from_input` made
that query content-dependent but SHARED it across the committee, which
dilutes the per-dot static query that created the horizons. `query_per_dot`
owns a separate d x d_q projection per dot, zero-initialised so the flags-off
model (and step 0) are value-identical to the static-query model.
"""
import pytest

torch = pytest.importorskip("torch")


def _cfg(**kw):
    from scripts.arm_specs import iecnn
    base = dict(seq_len=48, n_passes=1, n_dots=3, d_s=32, d=64, d_q=8,
                d_v=8, spans=(8,), global_read=True, read_ln=True,
                head_ln=True, global_decay=True, suffix_copy=0,
                per_dot_logits=False)
    base.update(kw)
    return iecnn(**base)


def _build(cfg):
    from models.iecnn import build_iecnn
    torch.manual_seed(0)
    return build_iecnn(cfg, 256)


def _x():
    return torch.randint(0, 256, (2, 48),
                         generator=torch.Generator().manual_seed(1))


def test_zero_init_makes_query_per_dot_value_identical_to_static():
    """With W=0 the per-dot content term is numerically the static model.

    Not `torch.equal`: the per-dot arm routes through a different einsum than
    the static arm, and two GEMM shapes may differ in the last float32 bit.
    The exact statement that matters is that the CONTENT TERM is exactly
    zero, which is asserted separately below.
    """
    a = _build(_cfg(query_from_input=True, query_per_dot=True))
    b = _build(_cfg(query_from_input=False))
    loaded = b.load_state_dict(a.state_dict(), strict=False)
    assert "regions.0.w_qi" in loaded.unexpected_keys
    assert not loaded.missing_keys
    x = _x()
    with torch.no_grad():
        ya = a(x)["final_log_probs"]
        yb = b(x)["final_log_probs"]
    assert torch.allclose(ya, yb, atol=1e-6, rtol=0.0)


def test_zero_init_content_term_is_exactly_zero():
    m = _build(_cfg(query_from_input=True, query_per_dot=True))
    reg = m.regions[0]
    rows = torch.randn(2, 12, 64, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        qa = reg._query_add(rows)
    assert qa.shape == (2, 12, 3, 8)
    assert torch.count_nonzero(qa) == 0


def test_shared_query_fast_path_runs_with_multiple_dots():
    """Regression for the [B,T,1,d_q] -> [B*T,N,d_q] reshape bug.

    The shared content query used to be reshaped before broadcasting, which
    changes the element count for N>1 and raises on the default fast path.
    """
    m = _build(_cfg(query_from_input=True, query_per_dot=False))
    reg = m.regions[0]
    with torch.no_grad():
        reg.w_qi.copy_(torch.randn_like(reg.w_qi))
    y = m(_x())["final_log_probs"]
    assert y.shape == (2, 48, 256)
    assert torch.isfinite(y).all()


def test_fast_and_reference_agree_with_shared_and_per_dot_q_add():
    """The 4-D reshape fix must be the same function on both code paths."""
    for per_dot in (False, True):
        m = _build(_cfg(query_from_input=True, query_per_dot=per_dot))
        reg = m.regions[0]
        with torch.no_grad():
            reg.w_qi.copy_(torch.randn_like(reg.w_qi))
        x = _x()
        with torch.no_grad():
            reg.dots.fast_math = True
            fast = m(x)["final_log_probs"]
            reg.dots.fast_math = False
            ref = m(x)["final_log_probs"]
        assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-4), per_dot


def test_query_add_has_one_query_per_dot_and_they_differ():
    """The content term is [B,T,N,d_q]; after W is learned, dots disagree."""
    m = _build(_cfg(query_from_input=True, query_per_dot=True))
    reg = m.regions[0]
    assert reg.query_per_dot and reg.w_qi.shape == (64, 3 * 8)
    rows = torch.randn(2, 12, 64, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reg.w_qi.copy_(torch.randn_like(reg.w_qi))
        qa = reg._query_add(rows)
    assert qa.shape == (2, 12, 3, 8)
    for i in range(3):
        for j in range(i + 1, 3):
            assert (qa[:, :, i] - qa[:, :, j]).abs().max() > 0, (i, j)


def test_q_add_bcast_accepts_shared_and_per_dot_shapes():
    """The rank check is what keeps every pre-existing path bit-identical."""
    from models.dot import _q_add_bcast
    shared = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(3))
    per_dot = torch.randn(2, 5, 3, 8, generator=torch.Generator().manual_seed(4))
    s = _q_add_bcast(shared, 2, 5, 3, 8)
    d = _q_add_bcast(per_dot, 2, 5, 3, 8)
    assert s.shape == (2, 5, 1, 8) and torch.equal(s[:, :, 0], shared)
    assert d.shape == (2, 5, 3, 8) and torch.equal(d, per_dot)


def test_query_per_dot_adds_exactly_d_times_n_times_dq_params():
    a = _build(_cfg(query_from_input=False))
    b = _build(_cfg(query_from_input=True, query_per_dot=True))
    pa = sum(p.numel() for p in a.parameters())
    pb = sum(p.numel() for p in b.parameters())
    assert pb - pa == 64 * 3 * 8


def test_every_dot_owns_a_live_query_slice_after_a_step():
    """Gradients reach all N slices, so the committee can split the question."""
    m = _build(_cfg(query_from_input=True, query_per_dot=True))
    x = torch.randint(0, 256, (2, 48), generator=torch.Generator().manual_seed(5))
    y = torch.randint(0, 256, (2, 48), generator=torch.Generator().manual_seed(6))
    logp = m(x)["final_log_probs"]
    torch.nn.functional.nll_loss(logp.reshape(-1, 256), y.reshape(-1)).backward()
    g = m.regions[0].w_qi.grad
    assert g is not None
    for k in range(3):
        assert g[:, k * 8:(k + 1) * 8].abs().sum() > 0, f"dot {k} query got no grad"


def test_incompatible_read_flags_raise_instead_of_silently_dropping_qadd():
    with pytest.raises(ValueError, match="read_heads>1"):
        _build(_cfg(query_from_input=True, read_heads=2))
    with pytest.raises(ValueError, match="dynamic_query"):
        _build(_cfg(query_from_input=True, dynamic_query=True))
