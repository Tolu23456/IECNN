"""Region and pass tests (spec 03, section 10)."""
import sysconfig
from pathlib import Path

import pytest
import torch

from config import load_config
from models.iecnn import build_iecnn
from utils import set_seed


def _require_inductor_headers():
    """Skip compiler tests when Python development headers are unavailable."""
    header = Path(sysconfig.get_paths()["include"]) / "Python.h"
    if not header.exists():
        pytest.skip(f"PyTorch Inductor requires missing compiler header: {header}")


def _model(name="e1_weights_passes", overlay="tiny.yaml"):
    set_seed(0)
    cfg = load_config(f"configs/{name}.yaml", *( [overlay] if overlay else [] ))
    return build_iecnn(cfg, 512)


def test_region_weights_sum_to_one():
    model = _model()
    x = torch.randint(0, 512, (2, 32))
    out = model(x)
    for r, ro in enumerate(out["region_outputs"]):
        err = (ro["weights"].sum(-1) - 1).abs().max().item()
        assert err < 1e-5, f"region {r} weights sum off by {err}"


def test_e0_config_reproduces_uniform_ensemble_exactly():
    """E0 (P=1, R=1, uniform weights, mixture pooling) IS the plain average
    of its dots' distributions, exactly."""
    model = _model("e0_plain_ensemble")
    model.eval()
    x = torch.randint(0, 512, (2, 32))
    with torch.no_grad():
        out = model(x)
        log_pi = out["region_outputs"][0]["per_pass"][0]["log_pi"]   # [B,T,N,V]
        plain_mean = log_pi.exp().mean(-2)
        plain_mean = plain_mean / plain_mean.sum(-1, keepdim=True)
    assert torch.allclose(out["final_log_probs"], plain_mean.log(), atol=1e-6), \
        "E0 is not the plain uniform ensemble"


def test_zeroing_round_signal_changes_outputs():
    """The pass-index embedding must matter (otherwise passes are identical)."""
    model = _model("e1_weights_passes")
    model.eval()
    x = torch.randint(0, 512, (1, 24))
    with torch.no_grad():
        base = model(x)["final_log_probs"]
    saved = model.regions[0].dots.round_emb.weight.clone()
    with torch.no_grad():
        model.regions[0].dots.round_emb.weight.zero_()
        pert = model(x)["final_log_probs"]
    model.regions[0].dots.round_emb.weight.data = saved
    assert not torch.allclose(base, pert), "round signal had no effect"


def test_shared_vs_unshared_param_count_differs_by_P():
    """Unsharing the pass parameters multiplies the per-pass dot weights by P."""
    m_shared = _model("e1_weights_passes")
    set_seed(0)
    import copy
    cfg = load_config("configs/e1_weights_passes.yaml", "tiny.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["model"]["share_pass_params"] = False
    cfg["model"]["cache_attention"] = False
    m_unshared = build_iecnn(cfg, 512)
    dot_shared = m_shared.regions[0].dots
    dot_unshared = m_unshared.regions[0].dots
    P = dot_shared.P
    # only the per-pass parameters should scale; the round embedding must not
    excl = ()    # all listed stacked params scale by P exactly
    for name in ("w_ih", "w_hh", "p_out", "c_w", "g_w", "s0", "q", "b_ih", "c_b", "g_b"):
        a = getattr(dot_shared, name)
        b = getattr(dot_unshared, name)
        assert b.shape[0] == P and a.shape[0] == 1, (name, a.shape, b.shape)
        assert b.shape[1:] == a.shape[1:], (name, a.shape, b.shape)
    n_shared = sum(p.numel() for p in dot_shared.parameters())
    n_un = sum(p.numel() for p in dot_unshared.parameters())
    round_emb = dot_shared.round_emb.weight.numel()
    assert (n_un - round_emb) == (n_shared - round_emb) * P


def test_final_output_valid_distribution():
    model = _model("e1_weights_passes")
    x = torch.randint(0, 512, (3, 32))
    lp = model(x)["final_log_probs"]
    err = (lp.exp().sum(-1) - 1).abs().max().item()
    assert err < 1e-5 and torch.isfinite(lp).all()


def test_dot_drops_its_pooled_weight():
    """Spec table at E4: '5% of steps, one random dot masked per region'.
    With dropout forced ON in training mode, exactly one dot's pooled weight
    is 0 and the rest renormalize to 1; with dropout off, train == eval."""
    from models.iecnn import build_iecnn

    set_seed(0)
    cfg = load_config("configs/e1_weights_passes.yaml", "tiny.yaml")
    cfg["model"]["dot_dropout"] = 1.0            # mask on every training step
    model = build_iecnn(cfg, 512)
    model.train()
    torch.manual_seed(123)
    x = torch.randint(0, 512, (2, 32))
    out = model(x)
    for ro in out["region_outputs"]:
        w = ro["weights"]                        # [B, N]
        assert torch.isclose(w.sum(-1), torch.ones_like(w.sum(-1))).all()
        zeros_per_row = (w.broadcast_to(w.shape) < 1e-9).float().sum(-1)
        assert (zeros_per_row == 1).all(), zeros_per_row

    # dropout off: identical with model in train and eval mode
    cfg["model"]["dot_dropout"] = 0.0
    model0 = build_iecnn(cfg, 512)
    model0.train()
    a = model0(x)["final_log_probs"]
    model0.eval()
    b = model0(x)["final_log_probs"]
    assert torch.allclose(a, b)



# ---- speed opt 4: chunked consensus (2026-11-14) ---------------------------
def test_chunked_consensus_matches_single_slice():
    """Chunked consensus (IECNN_CONS_CHUNK) must reproduce the single-slice
    math: same outputs to 1e-5 (pooling GEMM reassociation is last-bit), same
    loss, and every dot still gets gradients."""
    import os
    from train.losses import main_loss

    model = _model()
    torch.manual_seed(0)
    x = torch.randint(0, 512, (2, 32))
    y = torch.randint(0, 512, (2, 32))

    saved = os.environ.get("IECNN_CONS_CHUNK")
    try:
        os.environ["IECNN_CONS_CHUNK"] = "0"          # single slice
        out1 = model(x)
        loss1 = main_loss(out1["final_log_probs"], y)
        loss1.backward()
        g1 = {n: p.grad.detach().clone() for n, p in model.named_parameters()
              if p.grad is not None}
        model.zero_grad(set_to_none=True)

        os.environ["IECNN_CONS_CHUNK"] = "7"          # ragged chunks
        model2 = _model()
        out7 = model2(x)
        loss7 = main_loss(out7["final_log_probs"], y)
        loss7.backward()
    finally:
        if saved is None:
            os.environ.pop("IECNN_CONS_CHUNK", None)
        else:
            os.environ["IECNN_CONS_CHUNK"] = saved

    assert abs(loss1.item() - loss7.item()) < 1e-5, (loss1.item(), loss7.item())
    for a, b in ((out1["final_log_probs"], out7["final_log_probs"]),):
        assert (a - b).abs().max().item() < 1e-5
    for r, (ro1, ro7) in enumerate(zip(out1["region_outputs"],
                                       out7["region_outputs"])):
        assert (ro1["weights"] - ro7["weights"]).abs().max().item() < 1e-5, r
        assert (ro1["log_b"] - ro7["log_b"]).abs().max().item() < 1e-5, r
    for n_, p in model2.named_parameters():
        if n_ in g1 and g1[n_].abs().sum() > 0:
            assert p.grad is not None and torch.isfinite(p.grad).all(), n_


# ---- fused consensus core (training.compile_consensus, speed goal rd 2) ----
def test_compiled_consensus_matches_eager_full_model():
    """training.compile_consensus=true (torch.compile/inductor fusion of the
    per-pass [B,T,N,V] chain) must reproduce the eager model: same outputs
    to 1e-6 (inductor reassociation is last-bit class), same loss, and every
    parameter that gets an eager gradient gets a matching one."""
    _require_inductor_headers()
    from train.losses import main_loss

    x = torch.randint(0, 512, (2, 32))
    y = torch.randint(0, 512, (2, 32))

    model_e = _model()
    out_e = model_e(x)
    loss_e = main_loss(out_e["final_log_probs"], y)
    loss_e.backward()
    grads_e = {n: p.grad.detach().clone() for n, p in model_e.named_parameters()
               if p.grad is not None}

    set_seed(0)
    cfg = load_config("configs/e1_weights_passes.yaml", "tiny.yaml")
    cfg["training"]["compile_consensus"] = True
    model_c = build_iecnn(cfg, 512)
    out_c = model_c(x)
    loss_c = main_loss(out_c["final_log_probs"], y)
    loss_c.backward()

    assert torch.allclose(out_e["final_log_probs"], out_c["final_log_probs"],
                          atol=1e-6), (out_e["final_log_probs"]
                                       - out_c["final_log_probs"]).abs().max()
    for r, (ro_e, ro_c) in enumerate(zip(out_e["region_outputs"],
                                         out_c["region_outputs"])):
        assert torch.allclose(ro_e["log_b"], ro_c["log_b"], atol=1e-6), r
        assert torch.allclose(ro_e["weights"], ro_c["weights"], atol=1e-6), r
    for n, g_e in grads_e.items():
        p_c = dict(model_c.named_parameters())[n]
        assert p_c.grad is not None, f"{n} got no gradient under compile"
        assert torch.allclose(g_e, p_c.grad, atol=1e-4), \
            f"{n} grad mismatch {(g_e - p_c.grad).abs().max()}"


def test_compiled_consensus_matches_eager_with_verifier():
    """E6 variant: the verifier features stay eager (they need pi before the
    core); the folded verdict must reproduce eager trust/weights/log_b."""
    _require_inductor_headers()
    from train.losses import main_loss

    x = torch.randint(0, 512, (2, 24))
    y = torch.randint(0, 512, (2, 24))

    model_e = _model("e6_consensus_v2")
    out_e = model_e(x)
    loss_e = main_loss(out_e["final_log_probs"], y)
    loss_e.backward()

    set_seed(0)
    cfg = load_config("configs/e6_consensus_v2.yaml", "tiny.yaml")
    cfg["training"]["compile_consensus"] = True
    model_c = build_iecnn(cfg, 512)
    out_c = model_c(x)
    loss_c = main_loss(out_c["final_log_probs"], y)
    loss_c.backward()

    assert torch.allclose(out_e["final_log_probs"], out_c["final_log_probs"],
                          atol=1e-6), (out_e["final_log_probs"]
                                       - out_c["final_log_probs"]).abs().max()
    for n, p_e in model_e.named_parameters():
        if p_e.grad is None:
            continue
        p_c = dict(model_c.named_parameters())[n]
        assert p_c.grad is not None, f"{n} got no gradient under compile"
        assert torch.allclose(p_e.grad, p_c.grad, atol=1e-4), n


def test_cached_attention_is_bit_exact():
    """speed opt 7: with share_pass_params + static queries the attention
    block is identical across passes; caching ctx (pass 1 computes, later
    passes reuse) must be BIT-EXACT vs recomputing every pass — same tensor,
    same ops. cache_attention: false restores the recompute path."""
    x = torch.randint(0, 512, (2, 24))
    y = torch.randint(0, 512, (2, 24))

    outs = []
    for cached in (True, False):
        set_seed(0)
        cfg = load_config("configs/e1_weights_passes.yaml", "tiny.yaml")
        cfg["model"]["cache_attention"] = cached
        m = build_iecnn(cfg, 512)
        m.eval()
        with torch.no_grad():
            outs.append(m(x)["final_log_probs"])
    assert torch.equal(outs[0], outs[1]), \
        (outs[0] - outs[1]).abs().max().item()
