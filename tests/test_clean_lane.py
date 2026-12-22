"""Research-lane contracts for clean UBM capacity and specialization."""

import pytest

from config import load_config


def test_specialization_loss_is_finite_and_trains_states_and_routing():
    torch = pytest.importorskip("torch")
    from train.losses import specialization_loss

    states = torch.randn(2, 5, 4, 32, requires_grad=True)
    raw_weights = torch.randn(2, 5, 4, requires_grad=True)
    weights = raw_weights.softmax(-1)
    loss = specialization_loss(states, weights)
    assert torch.isfinite(loss)
    loss.backward()
    assert states.grad is not None and torch.isfinite(states.grad).all()
    assert raw_weights.grad is not None and torch.isfinite(raw_weights.grad).all()


def test_clean_baseline_has_explicit_research_capacity():
    cfg = load_config("configs/clean_ubm_single.yaml")
    model = cfg["model"]
    assert (model["d"], model["d_q"], model["d_v"], model["d_s"]) == (
        192, 48, 96, 192)
    assert model["independent_dots"] is True
    assert model["state_carry"] is True
    assert model["cell"] == "lug"
    assert model["head_mode"] == "prob"
    assert model["head_post"] == 0
    assert cfg["data"]["corpus"] == "big"


def test_clean_multiscale_state_banks_prototype_builds():
    torch = pytest.importorskip("torch")
    from models.iecnn import build_iecnn

    cfg = load_config("configs/clean_ubm_multiscale.yaml")
    assert cfg["model"]["clean_mode"] is True
    assert cfg["model"]["state_banks"] == 4
    model = build_iecnn(cfg, 512)
    reg, dots = model.regions[0], model.regions[0].dots
    assert dots.state_banks == 4
    assert dots.state_decay_logit.shape == (1, 4, 4)
    assert (dots.state_decay_logit[0, 0].diff() > 0).all()
    x = torch.randint(0, 512, (1, 16))
    out = model(x)
    assert out["final_log_probs"].shape == (1, 16, 512)
    assert torch.isfinite(out["final_log_probs"]).all()


def test_clean_baseline_wires_carry_ln_and_dropout():
    pytest.importorskip("torch")
    from models.iecnn import build_iecnn

    cfg = load_config("configs/clean_ubm_single.yaml")
    model = build_iecnn(cfg, 512)
    reg, dots = model.regions[0], model.regions[0].dots
    assert dots.cell == "lug" and dots.carry_state is True
    assert dots.state_banks == 1 and dots.state_decay_logit is None
    assert dots.in_ln is not None
    assert reg.dot_dropout == pytest.approx(0.10)
    assert reg.w_k.shape == (4, 192, 48)
    assert reg.w_v.shape == (4, 192, 96)


def test_clean_state_carry_requires_lug_cell():
    pytest.importorskip("torch")
    from models.iecnn import build_iecnn

    cfg = load_config("configs/clean_ubm_single.yaml")
    cfg["model"]["cell"] = "gru"
    with pytest.raises(ValueError, match="state_carry requires cell='lug'"):
        build_iecnn(cfg, 512)


def test_conflicting_cell_ln_aliases_raise():
    pytest.importorskip("torch")
    from models.iecnn import build_iecnn

    cfg = load_config("configs/clean_ubm_single.yaml")
    cfg["model"]["cell_ln"] = False       # config already has in_ln: true
    with pytest.raises(ValueError, match="conflicting values"):
        build_iecnn(cfg, 512)


def test_clean_prob_head_dropout_ablation_and_pool_only_are_wired():
    torch = pytest.importorskip("torch")
    from models.iecnn import build_iecnn

    cfg = load_config("configs/clean_ubm_single.yaml")
    model = build_iecnn(cfg, 512).eval()
    x = torch.randint(0, 512, (1, 8))
    with torch.no_grad():
        base = model(x)["final_log_probs"]
        assert torch.equal(base, model(x, ablate_dot=-1,
                                       pool_only_dot=-1)["final_log_probs"])
        dropped = model(x, ablate_dot=0)["final_log_probs"]
        alone = model(x, pool_only_dot=0)["final_log_probs"]
    assert torch.isfinite(dropped).all() and torch.isfinite(alone).all()
    assert (base - dropped).abs().max().item() > 1e-6
    assert (base - alone).abs().max().item() > 1e-6

    # Model.training mode + training.dot_dropout must mask exactly one dot
    # per row in the prob-space path too (not just the hidden path).
    cfg["training"]["dot_dropout"] = 1.0
    dropped_model = build_iecnn(cfg, 512).train()
    out = dropped_model(torch.randint(0, 512, (2, 8)))
    w = out["per_pass_last_region"][-1]["weights"]
    assert ((w < 1e-9).sum(-1) == 1).all()
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)))


def test_clean_mode_rejects_capacity_starvation():
    pytest.importorskip("torch")
    from models.iecnn import build_iecnn

    cfg = load_config("configs/clean_ubm_single.yaml")
    cfg["model"]["d_s"] = 64
    with pytest.raises(ValueError, match="research-capacity"):
        build_iecnn(cfg, 512)


@pytest.mark.parametrize("key,value", [
    ("global_read", True),
    ("dynamic_query", True),
    ("suffix_copy", 3),
    ("use_messages", True),
    ("window_mode", "quad"),
])
def test_removed_mechanisms_fail_loudly_at_construction(key, value):
    pytest.importorskip("torch")
    from models.iecnn import build_iecnn

    cfg = load_config("configs/clean_ubm_single.yaml")
    cfg["model"][key] = value
    with pytest.raises(ValueError, match="removed IECNN mechanisms"):
        build_iecnn(cfg, 512)


def test_prob_head_rejects_dead_hidden_post_blocks():
    pytest.importorskip("torch")
    from models.iecnn import build_iecnn

    cfg = load_config("configs/clean_ubm_single.yaml")
    cfg["model"]["clean_mode"] = False
    cfg["model"]["head_post"] = 384
    with pytest.raises(ValueError, match="dead post blocks"):
        build_iecnn(cfg, 512)


@pytest.mark.parametrize("key,value", [
    ("no_lag0", True),
    ("head_post", 32),
    ("post_glu", True),
    ("reread", 1),
    ("k_residual", 4),
    ("read_ln", True),
    ("head_last_only", True),
    ("interleave", True),
    ("gate_agree", True),
])
def test_clean_mode_rejects_legacy_non_shortcut_branches(key, value):
    pytest.importorskip("torch")
    from models.iecnn import build_iecnn

    cfg = load_config("configs/clean_ubm_single.yaml")
    cfg["model"][key] = value
    with pytest.raises(ValueError):
        build_iecnn(cfg, 512)
