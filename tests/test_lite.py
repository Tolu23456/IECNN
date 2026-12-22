"""IECNN-Lite invariants: the speed prunes must be numerically EXACT.

Two kinds of test:
  * equivalence  — switching a prune on cannot change the model's output
                   (the skipped work is provably unconsumed);
  * mechanism    — the new cell and the multi-scale window compute what they
                   claim (shape, validity, distances, gradient reach).
"""
from __future__ import annotations

import math

import torch

from models.iecnn import build_iecnn


def _cfg(**over):
    m = {
        "kind": "iecnn", "d": 24, "d_q": 12, "d_v": 20, "d_s": 18,
        "n_dots": 4, "n_regions": 1, "n_passes": 3, "spans": [8],
        "use_weights": True, "pooling": "log_linear",
        "head_mode": "hidden", "read_mode": "soft",
        "share_pass_params": True,
        "use_cross_region": False, "fast_dot_math": True,
        "cache_attention": True,
    }
    m.update(over)
    return {"model": m,
            "consensus": {"rho": 0.0, "kappa": 0.7},
            "training": {"compile_consensus": False, "dot_dropout": 0.0},
            "data": {"seq_len": 12}}


def _pair(**over):
    """Same weights, one config with the prune and one without."""
    base = build_iecnn(_cfg(**over), 64)
    pruned = build_iecnn(_cfg(**over), 64)
    pruned.load_state_dict(base.state_dict())
    base.eval(); pruned.eval()
    return base, pruned


def _fwd(model, x):
    with torch.no_grad():
        return model(x)["final_log_probs"]


def test_head_last_only_is_exact():
    """The head/e_state on passes 1..P-1 are never consumed (the next pass
    uses gamma/state/err, not the distribution), so skipping them must not
    move the final log-probs by even a float epsilon."""
    base, pruned = _pair(head_last_only=True)
    x = torch.randint(0, 64, (2, 12))
    a, b = _fwd(base, x), _fwd(pruned, x)
    assert torch.equal(a, b), (a - b).abs().max().item()


def test_per_dot_logits_off_is_exact():
    base, pruned = _pair(per_dot_logits=False)
    x = torch.randint(0, 64, (2, 12))
    a, b = _fwd(base, x), _fwd(pruned, x)
    assert torch.equal(a, b)
    assert "log_pi" not in pruned.regions[0].forward(
        pruned.embed(x), pruned.embed.weight)["per_pass"][-1]


def test_lug_cell_matches_reference_path():
    """The batched-GEMM LUG step must equal the einsum reference step."""
    from models.dot import DotPopulation
    common = dict(n_dots=3, d=20, d_q=10, d_v=12, d_s=14, vocab_size=48,
                  n_passes=2, share_pass_params=True, cell="lug")
    fast = DotPopulation(seed=7, fast_math=True, **common)
    ref = DotPopulation(seed=7, fast_math=False, **common)
    ref.load_state_dict(fast.state_dict())
    fast.eval(); ref.eval()
    b, t, w = 2, 5, 4
    wind_k = torch.randn(b, t, w, 10)
    wind_v = torch.randn(b, t, w, 12)
    valid = torch.ones(t, w, dtype=torch.bool)
    valid[0] = False
    h_pool = torch.randn(b, t, 3, 14)
    err = torch.randn(b, t, 3, 3)
    state = torch.randn(b, t, 3, 14)
    emb = torch.randn(48, 20)
    with torch.no_grad():
        a = fast(wind_k, wind_v, valid, h_pool, err, 0, state, emb)
        c = ref(wind_k, wind_v, valid, h_pool, err, 0, state, emb)
    for u, v in ((a.log_pi, c.log_pi), (a.state, c.state),
                 (a.gamma, c.gamma), (a.trust_term, c.trust_term)):
        assert torch.allclose(u, v, atol=1e-5, rtol=1e-5), \
            (u - v).abs().max().item()


def test_lug_has_no_hidden_gemm_and_is_cheaper():
    """LUG must have no recurrent matrix and 2*d_s input gates (the whole
    point: the recurrent term is diagonal)."""
    m = build_iecnn(_cfg(cell="lug"), 64).regions[0].dots
    assert m.w_hh is None and m.w_ih is None
    assert m.w_ih_lug.shape[-1] == 2 * m.d_s
    assert m.u_lug.shape[-1] == m.d_s
    g = build_iecnn(_cfg(cell="gru"), 64).regions[0].dots
    cell_lug = m.w_ih_lug.numel()
    cell_gru = g.w_ih.numel() + g.w_hh.numel()
    # exact ratio 3*(in+d_s)/(2*in): ~2x at this tiny shape, ~2.4x at the
    # production shape (the recurrent matrix disappears entirely)
    assert cell_lug < 0.55 * cell_gru, (cell_lug, cell_gru)


def test_seclusion_topk_keeps_hard_forward():
    """Top-k straight-through must leave the FORWARD read identical to the
    full-window hard pick (only the gradient path changes)."""
    from models.dot import DotPopulation
    common = dict(n_dots=2, d=16, d_q=8, d_v=10, d_s=12, vocab_size=32,
                  n_passes=1, share_pass_params=True)
    full = DotPopulation(seed=2, fast_math=True, **common)
    topk = DotPopulation(seed=2, fast_math=True, **common)
    full.read_mode = topk.read_mode = "secluded"
    topk.load_state_dict(full.state_dict())
    topk.ste_topk = 3
    full.eval(); topk.eval()
    b, t, w = 2, 4, 8
    wind_k = torch.randn(b, t, w, 8)
    wind_v = torch.randn(b, t, w, 10)
    valid = torch.ones(t, w, dtype=torch.bool)
    h_pool = torch.zeros(b, t, 2, 12)
    err = torch.zeros(b, t, 2, 3)
    state = torch.randn(b, t, 2, 12)
    emb = torch.randn(32, 16)
    with torch.no_grad():
        a = full(wind_k, wind_v, valid, h_pool, err, 0, state, emb)
        c = topk(wind_k, wind_v, valid, h_pool, err, 0, state, emb)
    assert torch.equal(a.state, c.state)


def test_head_rank_matches_its_factors_and_is_cheaper():
    """head_rank must compute (h A) B — no hidden extra term — and must beat
    the tied head on MACs (r*(d+V) < d*V)."""
    kw = dict(head_last_only=True, per_dot_logits=False,
              n_passes=2, cell="lug", d=32)
    model = build_iecnn(_cfg(head_rank=12, **kw), 64).eval()
    r = model.regions[0]
    h = torch.randn(7, r.d)
    got = r._head_logits(h, model.embed.weight)
    want = h.matmul(r.w_head_a).matmul(r.w_head_b)
    assert torch.allclose(got, want, atol=1e-6), (got - want).abs().max()
    assert r.head_rank * (r.d + 64) < r.d * 64, "rank head must be cheaper"
    x = torch.randint(0, 64, (2, 12))
    lp = _fwd(model, x)
    assert lp.shape == (2, 12, 64)
    assert torch.allclose(lp.exp().sum(-1), torch.ones(2, 12), atol=1e-5)


def test_carry_scan_matches_sequential_loop():
    """_carry_scan must implement s_t = a_t*s_{t-1} + b_t EXACTLY, for any T
    (including T not divisible by the chunk size), for any chunk size, and
    with the initial state reaching position 0."""
    dots = build_iecnn(_cfg(cell="lug", state_carry=True), 64).regions[0].dots
    torch.manual_seed(0)
    for t in (1, 7, 8, 12, 16, 64):
        for c in (1, 3, 8, 16):
            dots.carry_chunk = c
            a = torch.sigmoid(torch.randn(2, t, 3, 5))
            bb = torch.randn(2, t, 3, 5) * 0.1
            s0 = torch.randn(2, 3, 5)
            got = dots._carry_scan(a, bb, s0)
            s = s0
            want = []
            for i in range(t):
                s = a[:, i] * s + bb[:, i]
                want.append(s)
            want = torch.stack(want, 1)
            assert got.shape == want.shape, (t, c, got.shape, want.shape)
            err = (got - want).abs().max().item()
            assert err < 1e-6, (t, c, err)


def test_multiscale_state_banks_validate_and_match_reference():
    """The multi-timescale prototype partitions LUG state channels into
    fast->slow banks with learned decay-logit priors; state_banks=1 must leave
    the baseline without the extra parameter, and the fast/reference paths
    must agree for state_banks>1."""
    import pytest
    from models.dot import DotPopulation

    common = dict(n_dots=3, d=20, d_q=10, d_v=12, d_s=16, vocab_size=48,
                  n_passes=2, share_pass_params=True, cell="lug",
                  carry_state=True)
    base = DotPopulation(seed=7, fast_math=True, **common)
    assert base.state_banks == 1
    assert base.state_decay_logit is None
    assert "state_decay_logit" not in base.state_dict()

    with pytest.raises(ValueError, match="state_banks must be >= 1"):
        DotPopulation(seed=7, state_banks=0, **common)
    with pytest.raises(ValueError, match="state_banks > 1 requires"):
        bad = dict(common)
        bad["carry_state"] = False
        DotPopulation(seed=7, state_banks=2, **bad)
    with pytest.raises(ValueError, match="divisible by state_banks"):
        DotPopulation(seed=7, state_banks=3, **common)

    fast = DotPopulation(seed=7, fast_math=True, state_banks=4, **common)
    ref = DotPopulation(seed=7, fast_math=False, state_banks=4, **common)
    ref.load_state_dict(fast.state_dict())
    fast.eval(); ref.eval()
    assert fast.state_decay_logit.shape == (1, 3, 4)
    assert (fast.state_decay_logit.diff(dim=-1) > 0).all()
    b, t, w = 2, 7, 5
    torch.manual_seed(13)
    wind_k = torch.randn(b, t, w, 10)
    wind_v = torch.randn(b, t, w, 12)
    valid = torch.ones(t, w, dtype=torch.bool)
    valid[:2] = False
    h_pool = torch.randn(b, t, 3, 16)
    err = torch.randn(b, t, 3, 3)
    state = torch.randn(b, t, 3, 16)
    emb = torch.randn(48, 20)
    with torch.no_grad():
        a = fast(wind_k, wind_v, valid, h_pool, err, 0, state, emb)
        c = ref(wind_k, wind_v, valid, h_pool, err, 0, state, emb)
    for u, v in ((a.log_pi, c.log_pi), (a.state, c.state),
                 (a.gamma, c.gamma), (a.trust_term, c.trust_term)):
        assert torch.allclose(u, v, atol=1e-5, rtol=1e-5), \
            (u - v).abs().max().item()

    # Recompute with grad enabled: the equivalence check above ran under
    # torch.no_grad(), so those outputs cannot be backpropagated through.
    a = fast(wind_k, wind_v, valid, h_pool, err, 0, state, emb)
    loss = a.log_pi.square().mean() + a.state.square().mean()
    loss.backward()
    assert fast.state_decay_logit.grad is not None
    assert torch.isfinite(fast.state_decay_logit.grad).all()
    assert fast.state_decay_logit.grad.abs().sum() > 0


def test_carry_scan_is_differentiable_everywhere():
    """The scan is trained through: every position contributes gradient to
    a, b and to the sequence-start state."""
    dots = build_iecnn(_cfg(cell="lug", state_carry=True), 64).regions[0].dots
    a = torch.sigmoid(torch.randn(2, 12, 3, 5)).requires_grad_(True)
    bb = torch.randn(2, 12, 3, 5, requires_grad=True)
    s0 = torch.randn(2, 3, 5, requires_grad=True)
    out = dots._carry_scan(a, bb, s0)
    out.pow(2).sum().backward()
    for name, g in (("a", a.grad), ("b", bb.grad), ("s0", s0.grad)):
        assert g is not None and torch.isfinite(g).all(), name
    assert a.grad.abs().sum() > 0 and bb.grad.abs().sum() > 0 and s0.grad.abs().sum() > 0


def test_state_carry_reaches_past_the_window_and_stays_causal():
    """Without a global read, the only way information can travel further
    back than the read window is the carried state. Perturbing position 2
    (outside position 11's 8-token window) must change position 11 and must
    NOT change positions before 2."""
    kw = dict(head_last_only=True, per_dot_logits=False,
              n_passes=2, cell="lug", state_carry=True, spans=[8])
    m = build_iecnn(_cfg(**kw), 64).eval()
    x = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        a = _fwd(m, x)
        x2 = x.clone()
        x2[0, 2] = (int(x2[0, 2]) + 9) % 64
        b = _fwd(m, x2)
    assert (a[:, :2] - b[:, :2]).abs().max().item() < 1e-6, "carry leaked the future"
    assert (a[:, 11] - b[:, 11]).abs().max().item() > 1e-6, \
        "carried state did not reach past the window"


def test_state_carry_trains_and_differs_from_reset():
    """state_carry is a real change of computation (not a no-op), it runs a
    full backward, and it keeps every parameter finite."""
    kw = dict(head_last_only=True, per_dot_logits=False,
              n_passes=2, cell="lug")
    base = build_iecnn(_cfg(**kw), 64)
    car = build_iecnn(_cfg(state_carry=True, **kw), 64)
    car.load_state_dict(base.state_dict())
    base.eval(); car.eval()
    x = torch.randint(0, 64, (2, 12))
    assert (_fwd(base, x) - _fwd(car, x)).abs().max().item() > 1e-5

    car.train()
    opt = torch.optim.AdamW(car.parameters(), lr=1e-3)
    y = torch.randint(0, 64, (2, 12))
    for _ in range(2):
        lp = car(x)["final_log_probs"]
        loss = -lp.reshape(-1, 64).gather(1, y.reshape(-1, 1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    assert math.isfinite(loss.item())
    assert all(torch.isfinite(p).all() for p in car.parameters())


def test_head_post_adds_one_per_position_block_and_trains():
    """`head_post` must be a residual block: identity when off, a real
    per-position nonlinearity when on, same leading shape, normalised
    log-probs, and still differentiable."""
    off = build_iecnn(_cfg(per_dot_logits=False,
                           head_last_only=True, n_passes=2), 64)
    on = build_iecnn(_cfg(per_dot_logits=False,
                          head_last_only=True, n_passes=2, head_post=32), 64)
    on.load_state_dict(off.state_dict(), strict=False)
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        a = off(x)["final_log_probs"]
        b = on(x)["final_log_probs"]
    assert a.shape == b.shape
    assert (a - b).abs().max().item() > 1e-4
    assert torch.allclose(b.exp().sum(-1), torch.ones(2, 12), atol=1e-4)
    on.train()
    y = torch.randint(0, 64, (2, 12))
    loss = -on(x)["final_log_probs"].reshape(-1, 64).gather(1, y.reshape(-1, 1)).mean()
    loss.backward()
    g = on.regions[0].post_blocks[0]["w1"].weight.grad
    assert g is not None and torch.isfinite(g).all()


def test_post_glu_swiglu_matches_iso_cost_and_trains():
    """`post_glu` swaps gelu(W1 u) for silu(W1 u) * W3 u at 2/3 width:
    the block keeps the same GEMM budget, adds the gate projection, is a real
    change to the function, and gradients reach both projections."""
    d = _cfg()["model"]["d"]
    base_w, glu_w = 33, 22                     # 2*33 == 3*22 for the gate budget
    kw = dict(per_dot_logits=False, head_last_only=True,
              n_passes=2, head_post_layers=2)
    base = build_iecnn(_cfg(**kw, head_post=base_w), 64)
    glu = build_iecnn(_cfg(**kw, head_post=glu_w, post_glu=True), 64)
    r_base, r_glu = base.regions[0], glu.regions[0]
    p_base = sum(p.numel() for p in r_base.post_blocks.parameters())
    p_glu = sum(p.numel() for p in r_glu.post_blocks.parameters())
    assert all("w3" not in blk for blk in r_base.post_blocks)
    # 2d*W == 3d*G is iso-MAC; the only parameter gap comes from the extra
    # gate bias (the exact block formula is 2dW+W+3d vs 3dG+2G+3d).
    assert 2 * base_w == 3 * glu_w
    per_block_delta = (3 * d + 2) * glu_w - (2 * d + 1) * base_w
    assert p_glu - p_base == 2 * per_block_delta, (p_base, p_glu)
    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        logp = glu(x)["final_log_probs"]
    assert logp.shape == (2, 12, 64)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2, 12), atol=1e-4)
    glu.train()
    loss = -glu(x)["final_log_probs"].reshape(-1, 64).gather(
        1, y.reshape(-1, 1)).mean()
    loss.backward()
    blk = r_glu.post_blocks[0]
    for name in ("w1", "w3", "w2"):
        g = blk[name].weight.grad
        assert g is not None and torch.isfinite(g).all(), name


def test_post_glu_respects_post_share_modes():
    """`post_share` must stay coherent with the second gate projection:
    "all" shares w1/w3/w2 in its single block; "up" shares both w1 and w3."""
    kw = dict(per_dot_logits=False, head_last_only=True,
              n_passes=2, head_post=22, head_post_layers=4, post_glu=True)
    base = build_iecnn(_cfg(**kw), 64)
    allsh = build_iecnn(_cfg(**kw, post_share="all"), 64)
    upsh = build_iecnn(_cfg(**kw, post_share="up"), 64)
    rb, ra, ru = (m.regions[0] for m in (base, allsh, upsh))
    assert len(ra.post_blocks) == 1 and ra.post_repeat == 4
    assert "w3" in ra.post_blocks[0] and ra.post_w3 is None
    assert all("w3" not in blk for blk in ru.post_blocks)
    assert ru.post_w3 is not None
    # One shared block "all" has exactly 1/4 the block params; "up" keeps
    # per-block LN/w2 and shares both projections.
    n = lambda mod: sum(p.numel() for p in mod.parameters())
    n_blk = n(rb.post_blocks[0])
    assert n(rb.post_blocks) - n(ra.post_blocks) == 3 * n_blk
    n_shared = n(rb.post_blocks[0]["w1"]) + n(rb.post_blocks[0]["w3"])
    assert n(rb) - n(ru) == 3 * n_shared
    # "all" computes the same function as explicitly stacking one block.
    h = torch.randn(3, 5, rb.d)
    with torch.no_grad():
        blk = ra.post_blocks[0]
        want = h
        for _ in range(4):
            u = blk["ln"](want)
            want = want + blk["w2"](
                torch.nn.functional.silu(blk["w1"](u)) * blk["w3"](u))
        got = ra._post(h)
    assert (got - want).abs().max().item() < 1e-6
    # Both shared projections receive gradients in the "all" stack.
    allsh.train()
    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))
    loss = -allsh(x)["final_log_probs"].reshape(-1, 64).gather(
        1, y.reshape(-1, 1)).mean()
    loss.backward()
    for name in ("w1", "w3"):
        g = ra.post_blocks[0][name].weight.grad
        assert g is not None and torch.isfinite(g).all(), name


def test_interleave_rereads_between_passes_and_is_causal():
    """`interleave` must change the function (the second pass reads the rows
    as refined by the first pass's block, not a cached identical ctx), must
    stay causal, must be identity-equivalent when off, and must train."""
    base = build_iecnn(_cfg(per_dot_logits=False,
                            head_last_only=True, n_passes=2), 64)
    il = build_iecnn(_cfg(per_dot_logits=False,
                          head_last_only=True, n_passes=2, head_post=16,
                          head_post_layers=1, interleave=True), 64)
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        a = base(x)["final_log_probs"]
        b = il(x)["final_log_probs"]
        # causal: perturbing the last position cannot move earlier log-probs
        x2 = x.clone()
        x2[:, -1] = (x2[:, -1] + 7) % 64
        b2 = il(x2)["final_log_probs"]
        assert (b[:, :-1] - b2[:, :-1]).abs().max().item() < 1e-6
        assert (b[:, -1] - b2[:, -1]).abs().max().item() > 1e-6
        assert torch.allclose(b.exp().sum(-1), torch.ones(2, 12), atol=1e-4)
    # the mechanism must actually change the computation
    il.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        c = il(x)["final_log_probs"]
    assert (a - c).abs().max().item() > 1e-4
    il.train()
    y = torch.randint(0, 64, (2, 12))
    loss = -il(x)["final_log_probs"].reshape(-1, 64).gather(1, y.reshape(-1, 1)).mean()
    loss.backward()
    g = il.regions[0].w_k.weight.grad
    assert g is not None and torch.isfinite(g).all()


def test_read_ln_and_head_ln_are_real_and_cheap():
    """Both flags must change the function, add only LayerNorm parameters
    (2*d each), keep log-probs normalised, and train."""
    kw = dict(per_dot_logits=False, head_last_only=True,
              n_passes=2, head_post=16, head_post_layers=1)
    base = build_iecnn(_cfg(**kw), 64)
    ln = build_iecnn(_cfg(**kw, read_ln=True, head_ln=True), 64)
    nb = sum(p.numel() for p in base.parameters())
    nl = sum(p.numel() for p in ln.parameters())
    assert nl - nb == 4 * _cfg(**kw)["model"]["d"], nl - nb
    ln.load_state_dict(base.state_dict(), strict=False)
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        a = base(x)["final_log_probs"]
        b = ln(x)["final_log_probs"]
    assert (a - b).abs().max().item() > 1e-4
    assert torch.allclose(b.exp().sum(-1), torch.ones(2, 12), atol=1e-4)
    ln.train()
    y = torch.randint(0, 64, (2, 12))
    loss = -ln(x)["final_log_probs"].reshape(-1, 64).gather(1, y.reshape(-1, 1)).mean()
    loss.backward()
    assert torch.isfinite(ln.regions[0].head_ln.weight.grad).all()


def test_read_heads_adds_patterns_for_free_and_h1_is_identical():
    """`read_heads=1` must be bit-identical to the single-query read (head 0
    REUSES self.q), and H>1 must only add (H-1)*d_q queries per dot while
    keeping the context width, causality and differentiability intact."""
    kw = dict(per_dot_logits=False, head_last_only=True,
              n_passes=2)
    base = build_iecnn(_cfg(**kw), 64)
    h2 = build_iecnn(_cfg(**kw, read_heads=2), 64)
    dots = base.regions[0].dots
    n_extra = (dots.N * dots.d_q * (2 - 1)
               * (1 if dots.shared else _cfg(**kw)["model"]["n_passes"]))
    assert sum(p.numel() for p in h2.parameters()) - \
        sum(p.numel() for p in base.parameters()) == n_extra
    # H=1 path must be untouched: build the same model twice, compare
    same = build_iecnn(_cfg(**kw, read_heads=1), 64)
    same.load_state_dict(base.state_dict())
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        a = base(x)["final_log_probs"]
        assert torch.equal(a, same(x)["final_log_probs"])
        b = h2(x)["final_log_probs"]
    assert (a - b).abs().max().item() > 1e-4          # H>1 really changes it
    # causality at H=2
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 5) % 64
    with torch.no_grad():
        b2 = h2(x2)["final_log_probs"]
    assert (b[:, :-1] - b2[:, :-1]).abs().max().item() < 1e-6
    assert (b[:, -1] - b2[:, -1]).abs().max().item() > 1e-6
    h2.train()
    y = torch.randint(0, 64, (2, 12))
    loss = -h2(x)["final_log_probs"].reshape(-1, 64).gather(1, y.reshape(-1, 1)).mean()
    loss.backward()
    assert h2.regions[0].dots.q_extra.grad is not None
    assert torch.isfinite(h2.regions[0].dots.q_extra.grad).all()


def test_post_share_trades_parameters_for_depth():
    """The block stack is 74% of the model and it is n copies of the same
    shape, so "all" must apply ONE block n times (one block of parameters,
    n blocks of compute) and "up" must share only the up-projection. The
    shared stack must compute exactly what the explicit stack computes."""
    kw = dict(per_dot_logits=False, head_last_only=True,
              n_passes=2, head_post=32, head_post_layers=4)
    base = build_iecnn(_cfg(**kw), 64)
    allsh = build_iecnn(_cfg(**kw, post_share="all"), 64)
    upsh = build_iecnn(_cfg(**kw, post_share="up"), 64)
    n = lambda m: sum(p.numel() for p in m.parameters())
    r = base.regions[0]
    n_blk = sum(p.numel() for p in r.post_blocks[0].parameters())
    assert len(allsh.regions[0].post_blocks) == 1
    assert allsh.regions[0].post_repeat == 4
    assert n(base) - n(allsh) == 3 * n_blk
    # "up" keeps every per-block ln and w2, and only the [d, w] w1 is shared
    n_w1 = sum(p.numel() for p in r.post_blocks[0]["w1"].parameters())
    assert n(base) - n(upsh) == 3 * n_w1
    # and the shared stack is the same function as the explicit one
    h = torch.randn(3, 5, r.post_blocks[0]["ln"].normalized_shape[0])
    with torch.no_grad():
        blk = allsh.regions[0].post_blocks[0]
        want = h
        for _ in range(4):
            want = want + blk["w2"](torch.nn.functional.gelu(
                blk["w1"](blk["ln"](want))))
        got = allsh.regions[0]._post(h)
    assert (got - want).abs().max().item() < 1e-6
    # gradients must reach the single shared block from every application
    allsh.train()
    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))
    loss = -allsh(x)["final_log_probs"].reshape(-1, 64).gather(
        1, y.reshape(-1, 1)).mean()
    loss.backward()
    assert allsh.regions[0].post_blocks[0]["w1"].weight.grad is not None
    assert torch.isfinite(
        allsh.regions[0].post_blocks[0]["w1"].weight.grad).all()


def test_ablate_dot_is_a_diagnostic_only_path():
    """`ablate_dot` exists so the audit can ask what one dot adds by dropping
    it from the pool. It must not touch the default path AT ALL (bit-identical
    log-probs at -1) and dropping a dot must give a finite, different answer."""
    kw = dict(per_dot_logits=False, head_last_only=True,
              n_passes=2)
    m = build_iecnn(_cfg(**kw), 64)
    m.eval()
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        a = m(x)["final_log_probs"]
        b = m(x, ablate_dot=-1)["final_log_probs"]
        assert torch.equal(a, b)
        c = m(x, ablate_dot=0)["final_log_probs"]
        d = m(x, ablate_dot=1)["final_log_probs"]
    assert torch.isfinite(c).all() and torch.isfinite(d).all()
    assert (a - c).abs().max().item() > 1e-5
    assert (c - d).abs().max().item() > 1e-5


def test_pool_only_dot_is_the_trained_path_one_hot():
    """`pool_only_dot=k` is how the audit judges a dot ALONE (per-dot logits
    are an untrained side output, so they cannot answer "is this dot any
    good"). It must be inert at -1 and exact: the one-hot pool has to
    reproduce the pooled answer when there is only ONE dot to pick."""
    kw = dict(per_dot_logits=False, head_last_only=True,
              n_passes=2)
    m = build_iecnn(_cfg(**kw), 64)
    m.eval()
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        a = m(x)["final_log_probs"]
        assert torch.equal(a, m(x, pool_only_dot=-1)["final_log_probs"])
        outs = [m(x, pool_only_dot=k)["final_log_probs"] for k in range(4)]
    for o in outs:
        assert torch.isfinite(o).all()
        assert o.shape == a.shape
    assert (outs[0] - outs[1]).abs().max().item() > 1e-5


def test_gate_agree_is_inert_at_init_and_trains():
    """gate_agree gives the gate the one thing it cannot see: whether a dot
    agrees with the committee. Zero init means the arm must start
    bit-identical to the arm without it, and the scalars must actually
    receive gradient (otherwise the mechanism silently does nothing)."""
    kw = dict(per_dot_logits=False, head_last_only=True,
              n_passes=1, n_dots=3)
    base = build_iecnn(_cfg(**kw), 64).eval()
    m = build_iecnn(_cfg(gate_agree=True, **kw), 64).eval()
    # copy BASE's weights INTO m (m has one extra parameter, c_agree, which
    # must stay at its zero init) — loading the other way round would leave
    # the two models with different random weights and the test would fail
    # for the wrong reason.
    m.load_state_dict(base.state_dict(), strict=False)
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        assert torch.allclose(base(x)["final_log_probs"],
                              m(x)["final_log_probs"], atol=1e-6)
        # a non-zero scale must move the output
        m.regions[0].c_agree.fill_(2.0)
    assert not torch.allclose(base(x)["final_log_probs"],
                              m(x)["final_log_probs"], atol=1e-6)
    m.train()
    with torch.no_grad():
        m.regions[0].c_agree.zero_()   # leaf param: in-place needs no_grad
    out = m(x)
    out["final_log_probs"].exp().gather(
        -1, torch.zeros(2, 12, 1, dtype=torch.long)).sum().backward()
    g = m.regions[0].c_agree.grad
    assert g is not None and torch.isfinite(g).all()


def test_reread_is_inert_at_init_causal_and_trains():
    """reread adds a causal span-8 read of the head block's own output between
    blocks. Three things must hold or the mechanism is a lie: the zero-init
    out projection makes step 0 bit-identical to the arm without it, the read
    cannot see the future (causality is the whole reason it is a window and
    not a full read), and the new parameters receive gradient."""
    kw = dict(per_dot_logits=False, head_last_only=True,
              n_passes=1, n_dots=3, head_post=32, head_post_layers=3)
    base = build_iecnn(_cfg(**kw), 64).eval()
    m = build_iecnn(_cfg(reread=2, **kw), 64).eval()
    m.load_state_dict(base.state_dict(), strict=False)
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        assert torch.allclose(base(x)["final_log_probs"],
                              m(x)["final_log_probs"], atol=1e-6)

    # causality: perturb ONE late position and check that no earlier position
    # moves (the read is causal and the rest of the model is per position).
    reg = m.regions[0]
    with torch.no_grad():
        torch.nn.init.normal_(reg.rr_o.weight, std=0.5)   # switch the read on
        h = torch.randn(2, 12, reg.d)
        h2 = h.clone()
        # NOT a uniform +1: the read starts with a LayerNorm, which is
        # invariant to a constant shift along d (it subtracts the mean), so a
        # uniform perturbation is the one change the read cannot see.
        h2[:, -1] += torch.randn(reg.d)
        a, b = reg._reread(h), reg._reread(h2)
        assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
        assert not torch.allclose(a[:, -1], b[:, -1], atol=1e-6)

    m.train()
    out = m(x)
    out["final_log_probs"].exp().gather(
        -1, torch.zeros(2, 12, 1, dtype=torch.long)).sum().backward()
    for p in (reg.rr_q.weight, reg.rr_k.weight, reg.rr_v.weight,
              reg.rr_o.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert reg.rr_o.weight.grad.abs().sum() > 0


def test_generate_bytes_is_deterministic_and_greedy_is_argmax():
    """The long runs report what the model says, so the decoder has to agree
    with the logits the harness scores, reproduce for a fixed seed, and leave
    the model untouched (eval mode, no gradients, prompt not modified).

    It is also the only decode path shared by the harness and the probes, so
    this test is what stops a probe from sampling differently than a run.
    """
    from models.generate import generate_bytes
    m = build_iecnn(_cfg(per_dot_logits=False,
                         n_passes=1, n_dots=3, head_post=32,
                         head_post_layers=2), 64).eval()
    prompt = torch.randint(0, 64, (1, 6))
    lp = m(prompt)["final_log_probs"][:, -1]
    g = generate_bytes(m, prompt, 10, mode="greedy", ctx=12)
    assert len(g) == 10 and all(0 <= b < 64 for b in g)
    assert g[0] == int(lp.argmax(-1))          # greedy == the scored argmax

    p0 = prompt.clone()
    a = generate_bytes(m, prompt, 16, mode="sample", seed=11, ctx=12)
    b = generate_bytes(m, prompt, 16, mode="sample", seed=11, ctx=12)
    assert a == b and torch.equal(prompt, p0)
    assert all(q.grad is None for q in m.parameters())
    assert m.training is False

    # a prompt longer than the context still decodes (truncated, not an error)
    assert len(generate_bytes(m, torch.randint(0, 64, (1, 20)), 4, ctx=8)) == 4
    # and the shape contract is enforced rather than guessed
    try:
        generate_bytes(m, torch.zeros(4, dtype=torch.long), 1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for a 1-D prompt")


def test_generate_bytes_forwards_an_inference_ablation():
    """`model_kwargs` exists so a probe can decode with ONE mechanism changed
    on identical weights (`ablate_dot=k`, `pool_only_dot=k`).

    Two properties matter and both are cheap to pin: the default is the trained
    path exactly (no kwargs == the old call), and a real ablation reaches every
    forward pass rather than being silently dropped -- a decoder that ignored
    the kwarg would make an ablation report "no difference" for a mechanism it
    never actually disabled.
    """
    from models.generate import generate_bytes
    m = build_iecnn(_cfg(per_dot_logits=False,
                         n_passes=1, n_dots=3, head_post=32,
                         head_post_layers=2), 64).eval()
    prompt = torch.randint(0, 64, (1, 8))
    base = generate_bytes(m, prompt, 12, mode="greedy", ctx=12)
    assert base == generate_bytes(m, prompt, 12, mode="greedy", ctx=12,
                                  model_kwargs={})
    assert base == generate_bytes(m, prompt, 12, mode="greedy", ctx=12,
                                  model_kwargs=None)
    seen = []

    def _record(_module, _args, kwargs):
        seen.append(dict(kwargs))

    handle = m.register_forward_pre_hook(_record, with_kwargs=True)
    try:
        ablated = generate_bytes(m, prompt, 12, mode="greedy", ctx=12,
                                 model_kwargs={"ablate_dot": 0})
    finally:
        handle.remove()
    assert len(ablated) == 12
    # the kwarg is the same one the harness scores and must reach every decode
    # forward call; the decoded first byte matches the ablated scoring path
    lp = m(prompt, ablate_dot=0)["final_log_probs"][:, -1]
    assert ablated[0] == int(lp.argmax(-1))
    assert seen and all(k.get("ablate_dot") == 0 for k in seen)


def test_reread_span_ladder_defaults_identical_and_is_causal():
    """reread_spans gives each reread site its own exact horizon (2/8/32).

    The default is uniform `reread_span` at every site, so the flag must leave
    an arm bit-identical when it is not set -- this is a re-allocation of the
    existing read, not a new mechanism. It also must not change the parameter
    count (rr_* stay shared across sites) and it must stay causal at the
    longest rung, since span 32 is a real window and not a masked full read.
    """
    kw = dict(per_dot_logits=False, head_last_only=True,
              n_passes=1, n_dots=3, head_post=32, head_post_layers=3)
    x = torch.randint(0, 64, (2, 12))

    # 1) default and explicit-uniform are the same arm
    a = build_iecnn(_cfg(reread=2, **kw), 64).eval()
    b = build_iecnn(_cfg(reread=2, reread_spans=(8, 8), **kw), 64).eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        assert torch.allclose(a(x)["final_log_probs"],
                              b(x)["final_log_probs"], atol=1e-6)
    assert a.regions[0].reread_spans == (8, 8) == b.regions[0].reread_spans

    # 2) a short ladder repeats its last rung, and the ladder adds no params
    lad = build_iecnn(_cfg(reread=3, reread_spans=(2, 8, 32), **kw), 64)
    assert lad.regions[0].reread_spans == (2, 8, 32)
    assert lad.regions[0]._reread_span_at(0) == 2
    assert lad.regions[0]._reread_span_at(2) == 32
    short = build_iecnn(_cfg(reread=3, reread_spans=(4,), **kw), 64)
    assert short.regions[0].reread_spans == (4, 4, 4)
    ref = build_iecnn(_cfg(reread=3, **kw), 64)
    assert (sum(p.numel() for p in lad.parameters())
            == sum(p.numel() for p in ref.parameters()))

    # 3) the ladder actually reads different horizons (switch the read on,
    #    because rr_o is zero-initialised and would hide every difference)
    lad.load_state_dict(ref.state_dict())
    with torch.no_grad():
        for reg in (lad.regions[0], ref.regions[0]):
            torch.nn.init.normal_(reg.rr_o.weight, std=0.5)
        assert not torch.allclose(lad(x)["final_log_probs"],
                                  ref(x)["final_log_probs"], atol=1e-4)

    # 4) causality at the longest rung, and end to end through the ladder
    reg = lad.regions[0]
    h = torch.randn(2, 12, reg.d)
    h2 = h.clone()
    h2[:, -1] += torch.randn(reg.d)     # not a uniform shift: LN ignores those
    with torch.no_grad():
        p, q = reg._reread(h, 32), reg._reread(h2, 32)
        assert torch.allclose(p[:, :-1], q[:, :-1], atol=1e-6)
        assert not torch.allclose(p[:, -1], q[:, -1], atol=1e-6)
        x2 = x.clone()
        x2[:, -1] = (x2[:, -1] + 1) % 64
        lad.eval()
        l1, l2 = lad(x)["final_log_probs"], lad(x2)["final_log_probs"]
        assert torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5)

    # 5) the shared read still trains through a ladder
    lad.train()
    lad(x)["final_log_probs"].exp().gather(
        -1, torch.zeros(2, 12, 1, dtype=torch.long)).sum().backward()
    for p_ in (reg.rr_q.weight, reg.rr_k.weight, reg.rr_v.weight,
               reg.rr_o.weight):
        assert p_.grad is not None and torch.isfinite(p_.grad).all()
    assert reg.rr_o.weight.grad.abs().sum() > 0


def test_gather_windows_plain_flag_matches_the_tensor_check():
    """The compile-safe `plain` argument must be a pure optimisation: for the
    default sliding window it has to return bit-identical windows to the eager
    tensor comparison, and for a non-default window it must NOT take the fast
    path. (The tensor comparison itself is what made torch.compile fail with a
    data-dependent guard, so it can never come back into a trained forward.)"""
    from models.memory import gather_windows
    x = torch.randn(2, 9, 4)
    for span in (3, 8):
        offs = torch.arange(span) - span + 1
        a, va = gather_windows(x, span, offs, None)   # eager tensor check
        b, vb = gather_windows(x, span, offs, True)   # compile-safe path
        assert torch.equal(a, b) and torch.equal(va, vb)
        odd = offs.clone()
        odd[0] = offs[0] - 1        # one slot further back: a real difference
        c, _ = gather_windows(x, span, odd, False)
        assert not torch.equal(a, c)


# --------------------------------------------------------------------------
# channel-capacity probe (scripts/probe_channels.py)
# --------------------------------------------------------------------------
def test_channel_probe_truncation_is_exact():
    """The probe's ablations must be exact reparametrisations, or the deltas
    it reports are measuring its own arithmetic instead of the model."""
    from scripts.probe_channels import (basis_pca, basis_prefix, basis_random,
                                        project_out, spectrum, truncate_keys,
                                        truncate_values)
    torch.manual_seed(0)
    sd = build_iecnn(_cfg(), 64).state_dict()
    dv = sd["regions.0.w_v.weight"].shape[0]
    dq = sd["regions.0.w_k.weight"].shape[0]
    assert "regions.0.rr_v.weight" not in sd          # plain arm: no reread

    # P = I must be bit-identical in every tensor the probe touches, or the
    # "k = d" row of a table would not be a valid zero point.
    for key, val in truncate_values(sd, torch.eye(dv)).items():
        assert torch.equal(val, sd[key]), key
    for key, val in truncate_keys(sd, torch.eye(dq)).items():
        assert torch.equal(val, sd[key]), key

    # P P^T is a projection: applying it twice is applying it once. Measured
    # on a random basis, where the second application is a real matmul rather
    # than a 0/1 mask, so the tolerance is the arithmetic's, not zero.
    P = basis_random(dv, dv - 3, seed=3)
    once = project_out(sd["regions.0.w_v.weight"], P, 0)
    assert torch.allclose(once, project_out(once, P, 0), atol=1e-6, rtol=0)

    # keeping the first dv-3 dims must zero exactly the LAST 3 rows of w_v and
    # of the cell input, leave the kept rows untouched, and -- the bug the CPU
    # kernel caught -- leave the non-ctx rows of the cell input alone.
    out = truncate_values(sd, basis_prefix(dv, dv - 3))
    assert out["regions.0.w_v.weight"][:dv - 3].equal(
        sd["regions.0.w_v.weight"][:dv - 3])
    cell = out["regions.0.dots.w_ih"]
    assert cell[..., dv:, :].equal(sd["regions.0.dots.w_ih"][..., dv:, :])
    for k in range(dv - 3, dv):
        assert out["regions.0.w_v.weight"][k].abs().sum() == 0
        assert cell[..., k, :].abs().sum() == 0

    # keys: same contract, no consumer tensor (a dot product has no weights)
    out = truncate_keys(sd, basis_prefix(dq, 2))
    assert out["regions.0.w_k.weight"][:2].abs().sum() > 0
    for k in range(2, dq):
        assert out["regions.0.w_k.weight"][k].abs().sum() == 0

    # a PCA basis is orthonormal and keeps the leading directions
    x = torch.randn(400, dv) @ torch.diag(torch.linspace(4.0, 0.1, dv))
    Q = basis_pca(x, 3)
    assert Q.shape == (dv, 3)
    assert torch.allclose(Q.t() @ Q, torch.eye(3), atol=1e-5)
    s = spectrum(x)
    assert s["dim"] == dv and 1.0 <= s["participation_ratio"] <= dv
    assert s["cum"][3] < s["cum"][8] <= s["cum"][15] <= 1.0

    # the reread value channel has its OWN width (32 by default, not d_v): a
    # dot-sized basis must be refused rather than silently broadcast, and its
    # own basis must hit rr_v and rr_o.
    sd2 = build_iecnn(_cfg(reread=1), 64).state_dict()
    drr = sd2["regions.0.rr_v.weight"].shape[0]
    assert drr != dv                                  # otherwise no test here
    for key, val in truncate_values(sd2, torch.eye(dv), torch.eye(drr)).items():
        assert torch.equal(val, sd2[key]), key
    try:
        truncate_values(sd2, torch.eye(dv), torch.eye(dv))
        raise AssertionError("mismatched reread basis was accepted")
    except SystemExit:
        pass
    out = truncate_values(sd2, torch.eye(dv), basis_prefix(drr, drr - 4))
    assert out["regions.0.rr_v.weight"][drr - 1].abs().sum() == 0
    assert out["regions.0.rr_o.weight"][:, drr - 1].abs().sum() == 0
    assert out["regions.0.w_v.weight"].equal(sd2["regions.0.w_v.weight"])


def test_generation_probe_text_stats():
    """distinct-n is a type/token ratio, and the probe reads it as one:
    all-unique text scores 1.0 at every n, repetition scores below it, and the
    longest repeated n-gram is a count of occurrences."""
    from scripts.probe_generation import distinct, longest_repeat
    u = bytes(range(256))
    for n in (1, 2, 8):
        assert distinct(u, n) == 1.0
    assert longest_repeat(u, 4) == 1

    a = b"the [[wiki]] text " * 3
    assert distinct(a, 1) < 1.0                       # 10 byte types, 54 slots
    assert 0.0 < distinct(a, 8) < 0.5                 # 8-grams repeat
    assert distinct(a * 2, 8) < distinct(a, 8)        # more repeat, lower ratio
    assert longest_repeat(a * 2, 4) > longest_repeat(a, 4)

def test_generation_probe_entropy_is_finite():
    """The matched-entropy arm printed nan because log_softmax on a -inf mask
    gives `0 * -inf` in the entropy sum, which made match_temp fall back to the
    coldest grid point for BOTH models. The truncation must be finite and must
    keep exactly k entries."""
    import torch.nn.functional as F
    from scripts.probe_generation import _entropy_from_logits
    torch.manual_seed(0)
    logits = torch.randn(7, 64)
    full = _entropy_from_logits(logits, 64)
    top4 = _entropy_from_logits(logits, 4)
    assert torch.isfinite(full).all() and torch.isfinite(top4).all()
    # truncation can only remove mass, and a 4-way mixture is capped at log 4
    assert (top4 <= full + 1e-5).all()
    assert (top4 <= math.log(4) + 1e-5).all()
    # exactly k entries survive: equals the entropy of the top-k renormalised
    top = logits.topk(4, dim=-1).values
    ref = -(F.softmax(top, -1) * F.log_softmax(top, -1)).sum(-1)
    assert torch.allclose(top4, ref, atol=1e-5)
    # k = 1 is a point mass, entropy 0
    assert torch.allclose(_entropy_from_logits(logits, 1), torch.zeros(7), atol=1e-6)


def test_no_lag0_masks_the_self_slot_and_stays_finite():
    """no_lag0 removes the distance-0 window slot, which leaves position 0 with
    NO valid slot at all (the read is empty and ctx is zero). That path must
    not produce nan, and the flag must actually change the forward when
    everything else is held fixed."""
    m = build_iecnn(_cfg(no_lag0=True), 64)
    x = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        a = m(x)["final_log_probs"]
    assert torch.isfinite(a).all()

    # same weights, flag off: only no_lag0 can differ
    m2 = build_iecnn(_cfg(), 64)
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        b = m2(x)["final_log_probs"]
    assert not torch.allclose(a, b, atol=1e-6)
    assert (a[:, 0] - b[:, 0]).abs().max() > 0

def test_transformer_window_limits_exact_access_and_default_is_identical():
    """The baseline's `window` knob is a diagnostic: window=k must restrict
    every query to the k most recent positions (k includes itself), and
    window=0 must be bit-identical to the default model.

    Direction of the invariant: position i reads j in [i-k+1, i], so
    perturbing token t may only move outputs at i in [t, t+k-1]. Everything
    at i >= t+k is required to be EXACTLY unchanged -- the mask makes the
    weight on those slots exactly zero, so the only thing that could move a
    later position is a real leak of the exact-access horizon.
    """
    from models.baselines import TransformerLanguageModel

    x = torch.randint(0, 64, (2, 16))

    def logits(m):
        with torch.no_grad():
            return m(x)["logits"]

    # 1) default is full causal attention and window=0 is the same object
    full = TransformerLanguageModel(64, 48, 4, 2)
    zero = TransformerLanguageModel(64, 48, 4, 2, window=0)
    zero.load_state_dict(full.state_dict())
    full.eval(); zero.eval()
    assert torch.equal(logits(full), logits(zero))

    # 2) window=1 is position-local: perturbing t must not move any other
    #    position, and must move t itself
    w1 = TransformerLanguageModel(64, 48, 4, 2, window=1)
    w1.eval()
    a = logits(w1)
    t = 7
    x2 = x.clone()
    x2[:, t] = (x2[:, t] + 5) % 64
    with torch.no_grad():
        b = w1(x2)["logits"]
    others = torch.cat([a[:, :t], a[:, t + 1:]], dim=1)
    others2 = torch.cat([b[:, :t], b[:, t + 1:]], dim=1)
    assert torch.equal(others, others2), "window=1 leaked across positions"
    assert (a[:, t] - b[:, t]).abs().max() > 0, "perturbation had no effect at t"

    # 3) the horizon is PER LAYER, so L stacked window-k blocks reach
    #    1 + L*(k-1) positions, not k. This is the invariant that matters for
    #    the diagnostic: a 3-layer window-8 transformer sees 22 positions, not
    #    8, and is therefore NOT the dot model's 8-slot read.
    k, t2 = 8, 3
    w1 = TransformerLanguageModel(64, 48, 4, 1, window=k)   # one layer: k
    w2 = TransformerLanguageModel(64, 48, 4, 2, window=k)   # two: 1+2(k-1)
    w1.eval(); w2.eval()
    x3 = x.clone()
    x3[:, t2] = (x3[:, t2] + 5) % 64
    for m, layers in ((w1, 1), (w2, 2)):
        a = logits(m)
        with torch.no_grad():
            b = m(x3)["logits"]
        horizon = 1 + layers * (k - 1)                 # positions t..t+h-1
        if t2 + horizon < a.shape[1]:                  # a far region exists
            far = a[:, t2 + horizon:] - b[:, t2 + horizon:]
            assert far.abs().max() == 0, (
                f"L={layers} window={k} leaked past t+{horizon - 1}: "
                f"{far.abs().max()}")
        near = (a[:, t2 + 1:t2 + horizon] - b[:, t2 + 1:t2 + horizon]).abs().max()
        assert near > 1e-6, "the window did not use the perturbed token at all"

    # 4) the knob is carried through the config builder
    from models.baselines import build_transformer_baseline
    cfg = {"model": {"kind": "transformer", "d_model": 48, "n_heads": 4,
                     "n_layers": 2, "window": 8},
           "data": {"seq_len": 16}}
    m = build_transformer_baseline(cfg, 64)
    assert m.window == 8 and all(blk.window == 8 for blk in m.blocks)


def test_single_dot_population_builds_trains_and_is_finite():
    """N=1 is a legal population, not a corner case: consensus has nothing to
    vote over, pooling is the identity on that one dot, and the forward and
    backward must both be finite. An arm in the registry builds N=1, so the
    consensus code's n<=1 branches must work through the whole path."""
    m = build_iecnn(_cfg(n_dots=1), 64)
    x = torch.randint(0, 64, (2, 12))
    out = m(x)
    lp = out["final_log_probs"]
    assert lp.shape == (2, 12, 64) and torch.isfinite(lp).all()
    w = out["per_pass_last_region"][-1]["weights"]
    assert w.shape[-1] == 1
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1))), w
    lp.reshape(-1, 64).log_softmax(-1)[:, 0].sum().backward()
    g = m.regions[0].w_k.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
