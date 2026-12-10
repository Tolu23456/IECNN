"""Per-dot low-rank key residual: each dot gets its own address space.

`query_per_dot` varied only *what a dot asks*; all dots still shared `w_k`, so
a ~1.5-dimensional key space could not support three distinct answers. This
gives each dot a zero-init rank-r residual on the shared key projection, so a
dot can differ in *what it looks up*. U is zero at init, so flags-off and step
0 are value-identical; the residual only exists once it is trained.
"""
import pytest

torch = pytest.importorskip("torch")


def _cfg(**kw):
    from scripts.arm_specs import iecnn
    base = dict(seq_len=48, n_passes=1, n_dots=3, d_s=32, d=64, d_q=8,
                d_v=8, spans=(8,), global_read=True, read_ln=True,
                head_ln=True, global_decay=True, suffix_copy=0,
                per_dot_logits=False)
    # arm_specs pins fast_dot_math; override in the built dict.
    pin = {k: kw.pop(k) for k in ("fast_dot_math",) if k in kw}
    base.update(kw)
    cfg = iecnn(**base)
    cfg["model"].update(pin)
    return cfg


def _build(cfg):
    from models.iecnn import build_iecnn
    torch.manual_seed(0)
    return build_iecnn(cfg, 256)


def _x():
    return torch.randint(0, 256, (2, 48),
                         generator=torch.Generator().manual_seed(1))


def test_zero_init_residual_is_exactly_the_shared_key():
    m = _build(_cfg(k_residual=8))
    r = m.regions[0]
    rows = torch.randn(2, 12, 64, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        k = r._project_keys(rows)
    assert k.shape == (2, 12, 3, 8)                 # [B,T,N,d_q]
    shared = r.w_k(rows).unsqueeze(2).expand_as(k)
    assert torch.equal(k, shared)                   # adding exactly 0


def test_flags_off_and_step_zero_match_the_shared_key_model():
    base = _build(_cfg(k_residual=0))
    res = _build(_cfg(k_residual=8))
    bsd, rsd = base.state_dict(), res.state_dict()
    # The private-generator init must not shift the shared trunk.
    for k, v in bsd.items():
        assert k in rsd and torch.equal(v, rsd[k]), k
    assert set(rsd) - set(bsd) == {"regions.0.w_kr_v", "regions.0.w_kr_u"}
    x = _x()
    with torch.no_grad():
        yb = base(x)["final_log_probs"]
        yr = res(x)["final_log_probs"]
    assert torch.allclose(yb, yr, atol=1e-6, rtol=1e-5)


def test_param_delta_is_n_times_rank_times_d_plus_dq():
    base = _build(_cfg(k_residual=0))
    res = _build(_cfg(k_residual=8))
    pb = sum(p.numel() for p in base.parameters())
    pr = sum(p.numel() for p in res.parameters())
    assert pr - pb == 3 * (64 * 8 + 8 * 8)          # N*(d*r + d_q*r)


def test_per_dot_keys_disagree_after_training():
    m = _build(_cfg(k_residual=8))
    r = m.regions[0]
    with torch.no_grad():
        r.w_kr_u.copy_(torch.randn_like(r.w_kr_u))
    rows = torch.randn(2, 12, 64, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        k = r._project_keys(rows)
    for i in range(3):
        for j in range(i + 1, 3):
            assert (k[:, :, i] - k[:, :, j]).abs().max() > 0, (i, j)


def test_gradients_reach_the_residual_and_v_becomes_live():
    m = _build(_cfg(k_residual=8))
    r = m.regions[0]
    x = _x()
    y = torch.randint(0, 256, (2, 48),
                      generator=torch.Generator().manual_seed(3))
    logp = m(x)["final_log_probs"]
    torch.nn.functional.nll_loss(logp.reshape(-1, 256), y.reshape(-1)).backward()
    # U is the zero factor: it must move first (V's grad is 0 while U == 0).
    assert r.w_kr_u.grad is not None and r.w_kr_u.grad.abs().sum() > 0
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    opt.step()
    m.zero_grad(set_to_none=True)
    logp = m(x)["final_log_probs"]
    torch.nn.functional.nll_loss(logp.reshape(-1, 256), y.reshape(-1)).backward()
    assert r.w_kr_v.grad is not None and r.w_kr_v.grad.abs().sum() > 0


def test_reference_and_incompatible_reads_are_refused():
    with pytest.raises(ValueError, match="fast_dot_math"):
        _build(_cfg(k_residual=8, fast_dot_math=False))
    with pytest.raises(ValueError, match="read_heads"):
        _build(_cfg(k_residual=8, read_heads=2))
    with pytest.raises(ValueError, match="dynamic_query"):
        _build(_cfg(k_residual=8, dynamic_query=True))
