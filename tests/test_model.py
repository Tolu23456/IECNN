"""Pure-Python reference model mechanics tests (G2 subset)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.reference_model import (  # noqa: E402
    ReferenceConfig,
    ReferenceIECNN,
    coverage_assignment,
)
from iecnn.settlement import SettlementConfig  # noqa: E402


def tiny_config(**overrides) -> ReferenceConfig:
    kwargs = dict(
        vocab_size=11,
        num_dots=3,
        block_size=4,
        prefix_window=5,
        max_rounds=6,
        writes_per_dot=2,
        embed_dim=4,
        hidden_dim=5,
        seed=7,
        settle=SettlementConfig(
            support_threshold=0.5,
            conflict_threshold=0.5,
            change_threshold=0.2,
            stable_rounds=2,
        ),
    )
    kwargs.update(overrides)
    return ReferenceConfig(**kwargs)


class TestCoverage(unittest.TestCase):
    def test_every_spot_covered_and_budget_respected(self) -> None:
        bids = [
            [0.9, 0.8, 0.1, 0.0],
            [0.95, 0.1, 0.2, 0.3],
            [0.1, 0.9, 0.8, 0.7],
        ]
        unresolved = [0, 1, 2, 3]
        writes = coverage_assignment(bids, unresolved, writes_per_dot=2)
        spots = {s for _, s in writes}
        self.assertEqual(spots, set(unresolved))
        for d in range(3):
            self.assertLessEqual(sum(1 for dd, _ in writes if dd == d), 2)
        self.assertEqual(writes, coverage_assignment(bids, unresolved, 2))

    def test_exact_capacity_and_settled_excluded(self) -> None:
        bids = [[0.1, 0.2, 0.9], [0.9, 0.8, 0.1]]
        writes = coverage_assignment(bids, unresolved=[0, 1, 2], writes_per_dot=2)
        self.assertEqual({s for _, s in writes}, {0, 1, 2})
        with self.assertRaises(ValueError):
            coverage_assignment(bids, unresolved=[0, 1, 2], writes_per_dot=1)
        with self.assertRaises(ValueError):
            coverage_assignment(bids, unresolved=[0], writes_per_dot=0)


class TestReferenceModel(unittest.TestCase):
    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            tiny_config(num_dots=2, block_size=5, writes_per_dot=2).validate()
        with self.assertRaises(ValueError):
            tiny_config(max_rounds=0).validate()
        with self.assertRaises(ValueError):
            tiny_config(vocab_size=0).validate()

    def test_forward_shapes_bounds_and_finite(self) -> None:
        model = ReferenceIECNN(tiny_config())
        out = model.forward([1, 2, 3, 4, 5])
        self.assertEqual(len(out.final_beliefs), 4)
        self.assertEqual(len(out.committed), 4)
        self.assertGreaterEqual(out.rounds_run, 1)
        self.assertLessEqual(out.rounds_run, 6)
        for p in out.final_beliefs:
            self.assertEqual(len(p), 11)
            self.assertAlmostEqual(sum(p), 1.0, places=10)
            self.assertTrue(all(math.isfinite(x) and x >= 0 for x in p))
        for tok in out.committed:
            self.assertTrue(0 <= tok < 11)
        first = out.history[0]
        self.assertEqual(set(first.unresolved), {0, 1, 2, 3})
        # round 1 coverage fills every spot
        for st in first.states_after:
            self.assertTrue(st.filled)
            self.assertTrue(0.0 <= st.support <= 1.0)
            self.assertTrue(0.0 <= st.conflict <= 1.0)

    def test_deterministic_and_prefix_window(self) -> None:
        model = ReferenceIECNN(tiny_config())
        a = model.forward([1, 2, 3, 4, 5])
        b = model.forward([1, 2, 3, 4, 5])
        self.assertEqual(a.final_beliefs, b.final_beliefs)
        self.assertEqual(a.committed, b.committed)
        # older tokens beyond W are not visible
        c = model.forward([9, 9, 9, 9, 1, 2, 3, 4, 5])
        self.assertEqual(a.final_beliefs, c.final_beliefs)
        # prefix_mask pads/masks correctly
        d = model.forward([2, 3, 4, 5], prefix_mask=[True, True, True, False])
        e = model.forward([9, 2, 3, 4], prefix_mask=[False, True, True, True])
        # d masks its last slot; e's first slot is masked but others differ, so just check shapes
        self.assertEqual(len(d.final_beliefs), len(e.final_beliefs))

    def test_dots_have_independent_weights(self) -> None:
        model = ReferenceIECNN(tiny_config())
        self.assertEqual(len(model.dots), 3)
        self.assertIsNot(model.dots[0].E, model.dots[1].E)
        self.assertNotEqual(model.dots[0].E, model.dots[1].E)
        # perturbing one dot leaves another dot's private maps untouched
        before = [row[:] for row in model.dots[1].W_in]
        model.dots[0].W_in[0][0] += 1.0
        self.assertEqual(model.dots[1].W_in, before)

    def test_prefix_order_sensitivity_and_legacy_ablation(self) -> None:
        tagged = ReferenceIECNN(tiny_config(prefix_mode="tagged"))
        a = tagged.forward([1, 2, 3, 4, 5])
        b = tagged.forward([1, 3, 2, 4, 5])
        self.assertNotEqual(a.final_beliefs, b.final_beliefs)
        # The legacy sum fold is order-blind for equal-length prefixes.
        blind = ReferenceIECNN(tiny_config(prefix_mode="sum"))
        c = blind.forward([1, 2, 3, 4, 5])
        d = blind.forward([1, 3, 2, 4, 5])
        for pa, pb in zip(c.final_beliefs, d.final_beliefs):
            for xa, xb in zip(pa, pb):
                self.assertAlmostEqual(xa, xb, places=12)

    def test_coverage_voluntary_extras_threshold(self) -> None:
        bids = [[0.9, 0.2], [0.8, 0.7]]
        # m=2: coverage assigns one per spot, extras only above threshold.
        writes = coverage_assignment(
            bids, [0, 1], writes_per_dot=2, extra_write_threshold=0.95
        )
        self.assertEqual(len(writes), 2)
        self.assertEqual({s for _, s in writes}, {0, 1})
        writes_all = coverage_assignment(
            bids, [0, 1], writes_per_dot=2, extra_write_threshold=0.0
        )
        self.assertEqual(len(writes_all), 4)
        with self.assertRaises(ValueError):
            coverage_assignment(bids, [0, 1], writes_per_dot=1,
                                extra_write_threshold=1.5)

    def test_degenerate_one_dot_one_spot_one_round(self) -> None:
        cfg = tiny_config(
            num_dots=1, block_size=1, writes_per_dot=1, max_rounds=1,
            settle=SettlementConfig(stable_rounds=99),
        )
        model = ReferenceIECNN(cfg)
        out = model.forward([])
        self.assertEqual(len(out.final_beliefs), 1)
        self.assertEqual(out.rounds_run, 1)
        self.assertTrue(out.final_states[0].filled)
        self.assertFalse(out.final_states[0].settled)

    def test_left_padding_at_sequence_start(self) -> None:
        model = ReferenceIECNN(tiny_config(prefix_window=5))
        out = model.forward([4, 5])
        self.assertEqual(len(out.final_beliefs), 4)
        self.assertTrue(all(math.isfinite(x) for p in out.final_beliefs for x in p))


if __name__ == "__main__":
    unittest.main()
