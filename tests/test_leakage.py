"""Target-leakage checks for the forward and evaluation paths.

The contract is that ``forward(prefix, mask)`` never sees targets and that a
spot's predictive distribution depends only on the known prefix and earlier
target tokens (never on targets at that spot or later spots).  These tests
cover both the factorized law and the causal chain law.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    import torch
    HAS_TORCH = True
except Exception:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


def _snapshot_tensors(value, prefix: str = "") -> dict[str, "torch.Tensor"]:
    """Flatten all tensors in a forward output dict for exact comparison."""
    found: dict[str, torch.Tensor] = {}
    if torch.is_tensor(value):
        found[prefix] = value.detach().cpu().clone()
    elif isinstance(value, dict):
        for key, item in value.items():
            found.update(_snapshot_tensors(item, f"{prefix}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.update(_snapshot_tensors(item, f"{prefix}[{index}]"))
    return found


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestTargetLeakage(unittest.TestCase):
    def _cfg(self, **overrides):
        from iecnn.torch_model import IECNNConfig

        values = dict(
            vocab_size=11,
            num_dots=2,
            block_size=4,
            prefix_window=6,
            max_rounds=2,
            writes_per_dot=2,
            embed_dim=4,
            hidden_dim=8,
            support_threshold=0.5,
            conflict_threshold=0.5,
            change_threshold=0.2,
            stable_rounds=2,
            seed=11,
        )
        values.update(overrides)
        return IECNNConfig(**values)

    @staticmethod
    def _spot_distribution(outputs, earlier_targets, spot, vocab_size, tail):
        """Log p(v | earlier targets, prefix) for every v at ``spot``.

        ``tail`` fills targets after ``spot``; a causal scorer must ignore it.
        """
        from iecnn.losses import block_spot_logprob

        batch, block_size = earlier_targets.shape
        rows = []
        for token in range(vocab_size):
            targets = earlier_targets.clone()
            if spot + 1 < block_size:
                targets[:, spot + 1:] = tail[:, spot + 1:]
            targets[:, spot] = token
            rows.append(block_spot_logprob(outputs, targets)[:, spot])
        return torch.stack(rows, dim=-1)  # [B, V]

    def _assert_no_leak(self, model, prefix, mask) -> None:
        from iecnn.losses import block_spot_logprob

        vocab_size = model.cfg.vocab_size
        block_size = model.cfg.block_size
        torch.manual_seed(101)
        base_targets = torch.randint(0, vocab_size, (prefix.shape[0], block_size))
        outputs = model(prefix, mask)

        for split in range(block_size):
            changed = base_targets.clone()
            # Make every target from ``split`` onward differ.
            changed[:, split:] = (changed[:, split:] + 1 + torch.arange(
                block_size - split
            ).unsqueeze(0)) % vocab_size
            self.assertFalse(torch.equal(base_targets, changed))

            # Forward receives no target argument; its outputs must also stay
            # bitwise identical after targets are changed/scored.
            outputs_again = model(prefix, mask)
            snap_a = _snapshot_tensors(outputs)
            snap_b = _snapshot_tensors(outputs_again)
            self.assertEqual(set(snap_a), set(snap_b))
            for name in snap_a:
                self.assertTrue(
                    torch.equal(snap_a[name], snap_b[name]),
                    f"forward output {name} changed after target perturbation",
                )

            # Spots strictly before ``split`` have unchanged target values and
            # unchanged earlier context, so their log probabilities must match.
            lp_base = block_spot_logprob(outputs, base_targets)
            lp_changed = block_spot_logprob(outputs, changed)
            self.assertTrue(
                torch.equal(lp_base[:, :split], lp_changed[:, :split]),
                f"leak: spot logprob before split {split} used changed targets",
            )

            # For every position <= split, the predictive distribution must be
            # identical even when the targets after that position differ.
            for spot in range(split + 1):
                dist_base = self._spot_distribution(
                    outputs, base_targets, spot, vocab_size, base_targets
                )
                dist_changed = self._spot_distribution(
                    outputs, base_targets, spot, vocab_size, changed
                )
                self.assertTrue(
                    torch.allclose(dist_base, dist_changed, atol=1e-6),
                    f"leak: distribution at spot {spot} depends on future "
                    f"targets changed from spot {split} onward",
                )

    def test_factorized_no_target_leakage(self) -> None:
        from iecnn.torch_model import IECNN

        torch.manual_seed(0)
        model = IECNN(self._cfg(joint_mode="factorized"))
        prefix = torch.tensor([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 1]])
        mask = torch.tensor(
            [[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.float32
        )
        self._assert_no_leak(model, prefix, mask)

    def test_chain_no_target_leakage(self) -> None:
        from iecnn.torch_model import IECNN

        torch.manual_seed(1)
        model = IECNN(self._cfg(
            joint_mode="chain",
            chain_lags=2,
            chain_recurrent=True,
            chain_hidden=5,
            chain_prefix_step=True,
            prefix_recurrent=True,
            prefix_scan_hidden=4,
        ))
        # Nonzero pair maps make the chain conditionals genuinely depend on
        # earlier targets, so the causal boundary is exercised.
        with torch.no_grad():
            model.pair_maps.normal_(0.0, 0.2)
        prefix = torch.tensor([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 1]])
        mask = torch.tensor(
            [[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.float32
        )
        self._assert_no_leak(model, prefix, mask)

    def test_causal_workspace_no_target_leakage(self) -> None:
        from iecnn.torch_model import IECNN

        prefix = torch.tensor([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 1]])
        mask = torch.tensor(
            [[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.float32
        )
        for index, uniform in enumerate((False, True)):
            torch.manual_seed(3 + index)
            model = IECNN(self._cfg(
                block_size=1,
                writes_per_dot=1,
                joint_mode="factorized",
                prefix_recurrent=True,
                prefix_scan_hidden=4,
                causal_workspace=True,
                uniform_dots=uniform,
            ))
            self._assert_no_leak(model, prefix, mask)

    def test_chain_unary_ablations_no_target_leakage(self) -> None:
        from iecnn.torch_model import IECNN

        prefix = torch.tensor([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 1]])
        mask = torch.tensor(
            [[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.float32
        )
        for index, source in enumerate(("uniform", "unigram")):
            torch.manual_seed(2 + index)
            model = IECNN(self._cfg(
                joint_mode="chain",
                chain_lags=2,
                chain_recurrent=True,
                chain_hidden=5,
                chain_prefix_step=True,
                prefix_recurrent=True,
                prefix_scan_hidden=4,
                unary_source=source,
            ))
            if source == "unigram":
                model.set_frozen_unigram_logp(
                    torch.log_softmax(torch.linspace(0.0, 1.0, 11), dim=-1)
                )
            with torch.no_grad():
                model.pair_maps.normal_(0.0, 0.2)
            self._assert_no_leak(model, prefix, mask)


if __name__ == "__main__":
    unittest.main()
