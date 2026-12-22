"""Opt-in balanced-consensus routing tests."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from config import load_config
from models import consensus
from models.iecnn import build_iecnn

ROOT = Path(__file__).resolve().parents[1]


def _cfg(*, balanced: bool = True, **model_overrides) -> dict:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg["model"].update({
        "kind": "iecnn", "d": 16, "d_q": 8, "d_v": 12, "d_s": 16,
        "n_dots": 3, "n_regions": 1, "n_passes": 2, "spans": [5],
        "share_pass_params": True, "use_weights": True,
        "pooling": "log_linear", "use_cross_region": False,
        "cell": "lug", "state_carry": True, "carry_chunk": 4,
        "head_mode": "prob", "per_dot_logits": True, "in_ln": True,
        "clean_mode": False, "independent_dots": True,
        "fast_dot_math": True, "fused_read": False,
        "balanced_consensus": balanced,
    })
    cfg.setdefault("training", {})["dot_dropout"] = 0.0
    cfg["model"].update(model_overrides)
    return cfg


def test_compute_weights_bias_is_post_temperature_logit_offset():
    trust = torch.tensor([[2.0, 0.0, -1.0]])
    bias = torch.tensor([0.0, 3.0, -2.0])
    w_plain = consensus.compute_weights(trust, tau=0.5)
    w_biased = consensus.compute_weights(trust, tau=0.5, bias=bias)
    expected = torch.softmax(trust.clamp(-20, 20) / 0.5 + bias, dim=-1)
    assert torch.allclose(w_biased, expected, atol=1e-6)
    assert not torch.allclose(w_biased, w_plain)
    assert torch.allclose(consensus.compute_weights(trust, 0.5),
                          w_plain)


def test_balanced_consensus_default_off_preserves_state_dict_and_output():
    baseline = build_iecnn(_cfg(balanced=False), 64)
    balanced = build_iecnn(_cfg(balanced=True), 64)
    base_keys = set(baseline.state_dict())
    bal_keys = set(balanced.state_dict())
    assert "regions.0.consensus_balance_bias" not in base_keys
    assert bal_keys - base_keys == {"regions.0.consensus_balance_bias"}
    assert torch.equal(
        balanced.regions[0].consensus_balance_bias,
        torch.zeros(2, 3))

    # Loading baseline weights into the balanced arm leaves the bias at zero,
    # so step 0 is identical.
    missing, unexpected = balanced.load_state_dict(
        baseline.state_dict(), strict=False)
    assert missing == ["regions.0.consensus_balance_bias"]
    assert unexpected == []
    baseline.eval()
    balanced.eval()
    x = torch.randint(0, 64, (2, 9))
    out_base = baseline(x)["final_log_probs"]
    out_bal = balanced(x)["final_log_probs"]
    assert torch.allclose(out_base, out_bal, atol=1e-6, rtol=1e-5)


def test_balanced_consensus_updates_only_during_training_and_is_clipped():
    model = build_iecnn(_cfg(balanced=True), 64)
    reg = model.regions[0]
    x = torch.randint(0, 64, (2, 9))

    model.train()
    before = reg.consensus_balance_bias.clone()
    out = model(x)
    loss = out["final_log_probs"].mean()
    loss.backward()
    after = reg.consensus_balance_bias.detach().clone()
    assert not torch.allclose(before, after)
    assert after.shape == (2, 3)
    # The controller subtracts a zero-sum usage error, so without clipping
    # each pass's bias keeps its zero sum.
    assert torch.allclose(after.sum(-1), before.sum(-1), atol=1e-5)
    assert reg.consensus_balance_bias.grad is None
    assert any(p.grad is not None for p in model.parameters())

    model.eval()
    frozen = reg.consensus_balance_bias.clone()
    with torch.no_grad():
        model(x)
    assert torch.equal(frozen, reg.consensus_balance_bias)

    # Direct controller test: a dominant dot gets a negative bias, an
    # underused dot a positive one, and values stay inside the clip.
    reg.consensus_balance_bias.zero_()
    reg.balance_rate = 0.5
    reg.balance_clip = 0.2
    reg._update_consensus_balance([
        torch.tensor([0.8, 0.15, 0.05]),
        torch.tensor([0.8, 0.15, 0.05]),
    ])
    assert (reg.consensus_balance_bias[:, 0] < 0).all()
    assert (reg.consensus_balance_bias[:, 1] > 0).all()
    assert reg.consensus_balance_bias.abs().max() <= 0.2 + 1e-7


def test_balanced_consensus_updates_reach_the_weights():
    model = build_iecnn(_cfg(balanced=True), 64)
    reg = model.regions[0]
    reg.eval()
    x = torch.randint(0, 64, (2, 9))
    with torch.no_grad():
        base_out = model(x)["final_log_probs"]
        reg.consensus_balance_bias.copy_(
            torch.tensor([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0]]))
        shifted_out = model(x)["final_log_probs"]
    assert not torch.allclose(base_out, shifted_out, atol=1e-4)


@pytest.mark.parametrize("overrides,match", [
    ({"head_mode": "hidden"}, "head_mode='prob'"),
    ({"use_weights": False}, "requires use_weights=True"),
    ({"n_dots": 1}, "at least two dots"),
    ({"balance_rate": 0.0}, "balance_rate must be in"),
    ({"balance_clip": 0.0}, "balance_clip must be positive"),
])
def test_balanced_consensus_guards(overrides, match):
    cfg = _cfg(balanced=True, **overrides)
    if "balance_rate" in overrides or "balance_clip" in overrides:
        for k in ("balance_rate", "balance_clip"):
            if k in overrides:
                cfg.setdefault("consensus", {})[k] = overrides[k]
    with pytest.raises(ValueError, match=match):
        build_iecnn(cfg, 64)


def test_balanced_consensus_rejects_compiled_consensus():
    cfg = _cfg(balanced=True)
    cfg.setdefault("training", {})["compile_consensus"] = True
    with pytest.raises(ValueError, match="not wired into the compiled"):
        build_iecnn(cfg, 64)


def test_balanced_consensus_config_builds_clean_model():
    cfg = load_config(ROOT / "configs" / "clean_ubm_balanced.yaml")
    model = build_iecnn(cfg, 512)
    reg = model.regions[0]
    assert reg.balanced_consensus is True
    assert reg.consensus_balance_bias.shape == (3, 4)
    assert torch.equal(
        reg.consensus_balance_bias, torch.zeros(3, 4))
