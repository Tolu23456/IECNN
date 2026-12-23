"""Extended local tests: UBM validation, settlement properties, generation, losses, metrics."""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.metrics import block_metrics  # noqa: E402
from iecnn.reference_losses import ObjectiveWeights, reference_loss  # noqa: E402
from iecnn.reference_model import (  # noqa: E402
    ReferenceConfig,
    ReferenceIECNN,
    coverage_assignment,
)
from iecnn.settlement import (  # noqa: E402
    Claim,
    SettlementConfig,
    SpotState,
    merge_spot,
    merge_spot_plain_average,
)
from iecnn.ubm import (  # noqa: E402
    BOS_ID,
    END_ID,
    PAD_ID,
    UBM,
)


def tiny_config(**overrides) -> ReferenceConfig:
    kwargs = dict(
        vocab_size=9,
        num_dots=3,
        block_size=3,
        prefix_window=5,
        max_rounds=5,
        writes_per_dot=2,
        embed_dim=4,
        hidden_dim=5,
        seed=11,
        settle=SettlementConfig(
            support_threshold=0.5,
            conflict_threshold=0.5,
            change_threshold=0.2,
            stable_rounds=2,
        ),
    )
    kwargs.update(overrides)
    return ReferenceConfig(**kwargs)


class TestUBMExtended(unittest.TestCase):
    def test_special_tokens_decode_to_nothing(self) -> None:
        tok = UBM(atoms=["a"])
        a = tok.atom_to_id["a"]
        self.assertEqual(tok.decode([PAD_ID, BOS_ID, a, END_ID]), b"a")
        self.assertEqual(
            [tok.token_byte_length(i) for i in (PAD_ID, BOS_ID, END_ID)], [0, 0, 0]
        )

    def test_validation_rejects_bad_tables(self) -> None:
        with self.assertRaises(ValueError):
            UBM(atoms=["a", "a"])
        with self.assertRaises(ValueError):
            UBM(atoms=["ab"])
        base = UBM(atoms=["A", "B"])
        A, B = base.atom_to_id["A"], base.atom_to_id["B"]
        bad = base.to_dict()
        bad["compounds"] = [{"children": [A], "flat_atom_ids": [A]}]
        with self.assertRaises(ValueError):
            UBM.from_dict(bad)
        bad2 = base.to_dict()
        bad2["compounds"] = [{"children": [A, B], "flat_atom_ids": [B, A]}]
        with self.assertRaises(ValueError):
            UBM.from_dict(bad2)
        bad3 = base.to_dict()
        bad3["compounds"] = [{"children": [A, B]}, {"children": [A, B]}]
        with self.assertRaises(ValueError):
            UBM.from_dict(bad3)

    def test_saved_compound_records_have_flat_ids(self) -> None:
        tok = UBM.train(b"ABABABAB" * 4, max_compounds=2, max_len=3, min_occ=2, mu=0.5)
        data = tok.to_dict()
        self.assertGreater(len(data["compounds"]), 0)
        for rec in data["compounds"]:
            self.assertIn("children", rec)
            self.assertIn("flat_atom_ids", rec)
            self.assertTrue(rec["flat_atom_ids"])

    def test_zero_compounds_and_bad_learning_args(self) -> None:
        data = b"abcabcabc"
        tok = UBM.train(data, max_compounds=0)
        self.assertEqual(len(tok.compounds), 0)
        self.assertEqual(tok.decode(tok.encode(data)), data)
        with self.assertRaises(ValueError):
            UBM(atoms=[]).learn_bases(data, max_len=1)
        with self.assertRaises(ValueError):
            UBM(atoms=[]).learn_bases(data, max_compounds=-1)
        with self.assertRaises(ValueError):
            UBM(atoms=[]).learn_bases(data, min_occ=0)
        with self.assertRaises(ValueError):
            UBM(atoms=[]).learn_bases(data, mu=-1.0)


class TestSettlementExtended(unittest.TestCase):
    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            SettlementConfig(support_threshold=1.2)
        with self.assertRaises(ValueError):
            SettlementConfig(conflict_threshold=-0.1)
        with self.assertRaises(ValueError):
            SettlementConfig(change_threshold=2.0)
        with self.assertRaises(ValueError):
            SettlementConfig(stable_rounds=0)

    def test_random_order_and_bounds(self) -> None:
        rng = random.Random(123)
        cfg = SettlementConfig()
        for _ in range(25):
            V = 5
            claims = []
            for d in range(rng.randint(1, 5)):
                raw = [rng.random() ** 2 for _ in range(V)]
                total = sum(raw)
                claims.append(Claim(d, [x / total for x in raw], rng.random()))
            base_state = (
                SpotState()
                if rng.random() < 0.4
                else SpotState(
                    belief=[1 / V] * V,
                    support=rng.random(),
                    conflict=rng.random() * 0.5,
                )
            )
            a, ai = merge_spot(base_state, claims, cfg)
            shuffled = list(claims)
            rng.shuffle(shuffled)
            b, bi = merge_spot(base_state, shuffled, cfg)
            self.assertEqual(a.belief, b.belief)
            self.assertAlmostEqual(a.support, b.support, places=12)
            self.assertAlmostEqual(a.conflict, b.conflict, places=12)
            self.assertAlmostEqual(ai.delta, bi.delta, places=12)
            if a.belief is not None:
                self.assertAlmostEqual(sum(a.belief), 1.0, places=10)
                self.assertTrue(all(x >= 0 and math.isfinite(x) for x in a.belief))
            for x in (a.support, a.conflict, ai.delta):
                self.assertGreaterEqual(x, 0.0)
                self.assertLessEqual(x, 1.0)

    def test_disjoint_claims_raise_conflict_and_lower_support(self) -> None:
        claims = [Claim(0, [1.0, 0.0], 1.0), Claim(1, [0.0, 1.0], 1.0)]
        st, info = merge_spot(SpotState(), claims)
        # Each one-hot overlaps the mixed collective belief by 1/2.
        self.assertAlmostEqual(st.conflict, 0.5)
        self.assertAlmostEqual(st.support, (2.0 / 3.0) * 0.5)
        self.assertAlmostEqual(st.belief[0], 0.5)

    def test_plain_average_ablation(self) -> None:
        cfg = SettlementConfig(
            support_threshold=0.4, conflict_threshold=0.2,
            change_threshold=0.5, stable_rounds=3,
        )
        claims = [Claim(0, [0.8, 0.2], 0.75), Claim(1, [0.0, 1.0], 0.25)]
        st, info = merge_spot_plain_average(SpotState(), claims, cfg)
        self.assertAlmostEqual(st.belief[0], 0.6)
        self.assertAlmostEqual(st.belief[1], 0.4)
        self.assertEqual(st.conflict, 0.0)
        self.assertAlmostEqual(st.support, 0.5)
        self.assertTrue(info.claimed)
        frozen = SpotState(belief=[1.0, 0.0], support=1.0, settled=True)
        again, inf = merge_spot_plain_average(frozen, claims, cfg)
        self.assertEqual(again.belief, frozen.belief)
        self.assertFalse(inf.claimed)


class TestReferenceExtended(unittest.TestCase):
    def test_coverage_forces_second_choice(self) -> None:
        bids = [[0.9, 0.1], [0.8, 0.2]]
        writes = coverage_assignment(bids, [0, 1], writes_per_dot=1)
        self.assertEqual(len(writes), 2)
        self.assertEqual({s for _, s in writes}, {0, 1})
        self.assertEqual(sum(1 for d, _ in writes if d == 0), 1)
        self.assertEqual(sum(1 for d, _ in writes if d == 1), 1)
        # Dot 0 has the higher bid on spot 0 and should keep it.
        self.assertIn((0, 0), writes)
        self.assertIn((1, 1), writes)

    def test_plain_average_forward_and_validation(self) -> None:
        model = ReferenceIECNN(tiny_config(merge_mode="plain_average"))
        out = model.forward([1, 2, 3, 4, 5])
        self.assertEqual(len(out.final_beliefs), 3)
        for p in out.final_beliefs:
            self.assertAlmostEqual(sum(p), 1.0, places=10)
        with self.assertRaises(ValueError):
            tiny_config(merge_mode="nope").validate()

    def test_generation_deterministic_and_stops(self) -> None:
        model = ReferenceIECNN(tiny_config())
        self.assertEqual(model.generate([1, 2, 3], 0), [])
        with self.assertRaises(ValueError):
            model.generate([1, 2, 3], -1)
        a = model.generate([1, 2, 3], 7)
        b = model.generate([1, 2, 3], 7)
        self.assertEqual(len(a), 7)
        self.assertEqual(a, b)
        self.assertTrue(all(0 <= t < 9 for t in a))
        # Force a stop on the first generated token by treating all ids as EOS.
        stopped = model.generate([1, 2, 3], 5, eos_ids=range(9))
        self.assertEqual(len(stopped), 1)
        # Sampling is deterministic under a fixed RNG seed.
        s1 = model.generate([1, 2, 3], 5, eos_ids=(), temperature=1.0, rng=random.Random(7))
        s2 = model.generate([1, 2, 3], 5, eos_ids=(), temperature=1.0, rng=random.Random(7))
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 5)

    def test_generation_matches_manual_block_loop(self) -> None:
        model = ReferenceIECNN(tiny_config())
        prefix = [1, 2, 3]
        out = model.forward(prefix)
        manual = list(out.committed) + list(model.forward(prefix + out.committed).committed)
        self.assertEqual(model.generate(prefix, 6), manual)

    def test_reference_loss_matches_manual_terms(self) -> None:
        model = ReferenceIECNN(tiny_config())
        out = model.forward([1, 2, 3, 4, 5])
        targets = [2, 4, 6]
        bd = reference_loss(out, targets)
        self.assertTrue(all(math.isfinite(x) for x in bd.as_dict().values()))
        self.assertGreaterEqual(bd.block, 0.0)
        manual_block = sum(-math.log(out.final_beliefs[s][targets[s]]) for s in range(3)) / 3
        self.assertAlmostEqual(bd.block, manual_block, places=12)
        writes = sum(len(rec.writes) for rec in out.history)
        self.assertAlmostEqual(bd.cost, writes / 3.0, places=12)
        self.assertGreaterEqual(bd.bid, 0.0)
        self.assertGreaterEqual(bd.conf, 0.0)
        self.assertAlmostEqual(
            bd.total,
            bd.block + 1.0 * bd.claim + 0.2 * bd.conf + 0.2 * bd.bid + 0.01 * bd.cost,
            places=12,
        )
        # Changing only targets cannot change the forward output.
        out2 = model.forward([1, 2, 3, 4, 5])
        self.assertEqual(out.final_beliefs, out2.final_beliefs)
        bd2 = reference_loss(out2, [1, 1, 1])
        self.assertNotEqual(bd.block, bd2.block)
        with self.assertRaises(ValueError):
            reference_loss(out, targets + [1])
        with self.assertRaises(ValueError):
            ObjectiveWeights(bid_tau=0.0)

    def test_metrics_primary_and_secondary(self) -> None:
        model = ReferenceIECNN(tiny_config())
        out = model.forward([1, 2, 3, 4, 5])
        targets = [2, 4, 6]
        byte_lengths = [0, 0, 1, 1, 1, 1, 1, 1, 1]
        m = block_metrics(out, targets, byte_lengths)
        nll = sum(-math.log(max(out.final_beliefs[s][targets[s]], 1e-12)) for s in range(3))
        self.assertAlmostEqual(m["nats"], nll, places=12)
        self.assertAlmostEqual(m["bpb"], nll / math.log(2) / 3, places=12)
        self.assertAlmostEqual(m["bits_per_token"], nll / math.log(2) / 3, places=12)
        self.assertGreaterEqual(m["accuracy"], 0.0)
        self.assertLessEqual(m["accuracy"], 1.0)
        self.assertGreaterEqual(m["settle_rate"], 0.0)
        self.assertLessEqual(m["settle_rate"], 1.0)
        claims = m["claims_per_dot"]
        self.assertEqual(sum(claims), sum(len(rec.writes) for rec in out.history))
        self.assertEqual(len(m["claim_accuracy_by_dot"]), 3)
        with self.assertRaises(ValueError):
            block_metrics(out, [1, 2])


if __name__ == "__main__":
    unittest.main()
