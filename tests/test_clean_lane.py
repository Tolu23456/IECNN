"""Research-lane contracts for clean UBM capacity and specialization."""

import pytest
import torch


def test_specialization_loss_is_finite_and_trains_states_and_routing():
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
    from config import load_config

    cfg = load_config("configs/clean_ubm_single.yaml")
    model = cfg["model"]
    assert (model["d"], model["d_q"], model["d_v"], model["d_s"]) == (
        192, 48, 96, 192)
    assert model["independent_dots"] is True
    assert model["state_carry"] is True


def test_clean_mode_rejects_capacity_starvation():
    from config import load_config
    from models.iecnn import build_iecnn

    cfg = load_config("configs/clean_ubm_single.yaml")
    cfg["model"]["d_s"] = 64
    with pytest.raises(ValueError, match="research-capacity"):
        build_iecnn(cfg, 512)
