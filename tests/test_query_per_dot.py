"""Tests for `query_per_dot`: a content query owned by EACH dot.

Motivation (2026-12-09): the read audit says a dot's window read is one
effective slot (key participation ratio 1.55 of 16, ~1 nat over 8 slots)
because its query is a learned CONSTANT -- it can only ask "which fixed
offset is mine" and therefore converges to a lag. `query_from_input` made
that query content-dependent but SHARED it across the committee, which
dilutes the per-dot static query that created the horizons. `query_per_dot`
owns a separate d x d_q projection per dot, zero-initialised so the flags-off
model (and step 0) are bit-identical to the static-query model.
"""
import pytest


def _cfg(**kw):
    torch = pytest.importorskip("torch")  # noqa: F841
    from scripts.arm_specs import iecnn
    base = dict(seq_len=48, n_passes=1, n_dots=3, d_s=32, d=64, d_q=8,
                d_v=8, spans=(8,), global_read=True, read_ln=True,
                head_ln=True, global_decay=True, suffix_copy=0,
                per_dot_logits=False)
    base.update(kw)
    return iecnn(**base)


def _build(cfg):
    from models.iecnn import build_iecnn
    import torch
    torch.manual_seed(0)
    return build_iecnn(cfg, 256)


def test_zero_init_makes_query_per_dot_bit_identical_to_static():
    """With W=0 the per-dot content term is exactly the static model."""
    import torch
    a = _build(_cfg(query_from_input=True, query_per_dot=True))
    b = _build(_cfg(query_from_input=False))
    missing = b.load_state_dict(a.state_dict(), strict=False)
    assert "regions.0.w_qi" in missing.unexpected_keys
    assert not missing.missing_keys
    x = torch.randint(0, 256, (2, 48), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ya = a(x)["final_log_probs"]
        yb = b(x)["final_log_probs"]
    assert torch.equal(ya, yb), (ya - yb).abs().max().item()


def test_query_add_has_one_query_per_dot_and_they_differ():
    """The content term is [B,T,N,d_q]; after W is learned, dots disagree."""
    import torch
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
    import torch
    from models.dot import _q_add_bcast
    shared = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(3))
    per_dot = torch.randn(2, 5, 3, 8, generator=torch.Generator().manual_seed(4))
    s = _q_add_bcast(shared, 2, 5, 3, 8)
    d = _q_add_bcast(per_dot, 2, 5, 3, 8)
    assert s.shape == (2, 5, 1, 8) and torch.equal(s[:, :, 0], shared)
    assert d.shape == (2, 5, 3, 8) and torch.equal(d, per_dot)


def test_query_per_dot_adds_exactly_d_times_n_times_dq_params():
    import torch
    a = _build(_cfg(query_from_input=False))
    b = _build(_cfg(query_from_input=True, query_per_dot=True))
    pa = sum(p.numel() for p in a.parameters())
    pb = sum(p.numel() for p in b.parameters())
    assert pb - pa == 64 * 3 * 8


def test_every_dot_owns_a_live_query_slice_after_a_step():
    """Gradients reach all N slices, so the committee can split the question."""
    import torch
    m = _build(_cfg(query_from_input=True, query_per_dot=True))
    x = torch.randint(0, 256, (2, 48), generator=torch.Generator().manual_seed(5))
    y = torch.randint(0, 256, (2, 48), generator=torch.Generator().manual_seed(6))
    logp = m(x)["final_log_probs"]
    torch.nn.functional.nll_loss(logp.reshape(-1, 256), y.reshape(-1)).backward()
    g = m.regions[0].w_qi.grad
    assert g is not None
    for k in range(3):
        assert g[:, k * 8:(k + 1) * 8].abs().sum() > 0, f"dot {k} query got no grad"
