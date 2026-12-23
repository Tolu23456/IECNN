"""Settlement calculus property tests (G1)."""
from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.settlement import (  # noqa: E402
    Claim,
    SettlementConfig,
    SpotState,
    commit_token,
    merge_spot,
    sample_token,
    sat,
    settle_round,
    shared_mass,
)


ONE_HOT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
UNIFORM = [1 / 3, 1 / 3, 1 / 3]


class TestSettlement(unittest.TestCase):
    def test_helpers(self) -> None:
        self.assertEqual(sat(0.0), 0.0)
        self.assertAlmostEqual(sat(1.0), 0.5)
        self.assertLess(sat(100.0), 1.0)
        self.assertEqual(shared_mass(ONE_HOT[0], ONE_HOT[0]), 1.0)
        self.assertEqual(shared_mass(ONE_HOT[0], ONE_HOT[1]), 0.0)
        self.assertAlmostEqual(shared_mass(UNIFORM, UNIFORM), 1.0)

    def test_blank_fill_and_bounded(self) -> None:
        st, info = merge_spot(SpotState(), [Claim(0, [0.8, 0.2, 0.0], 0.9)])
        self.assertTrue(info.claimed)
        self.assertIsNotNone(st.belief)
        self.assertAlmostEqual(sum(st.belief), 1.0)
        self.assertEqual(st.conflict, 0.0)
        self.assertAlmostEqual(st.support, 0.9 / 1.9)
        self.assertAlmostEqual(info.delta, 1.0)
        for x in (st.support, st.conflict):
            self.assertGreaterEqual(x, 0.0)
            self.assertLessEqual(x, 1.0)

    def test_agreement_vs_conflict(self) -> None:
        agree = [Claim(0, ONE_HOT[0], 1.0), Claim(1, ONE_HOT[0], 1.0)]
        disagree = [Claim(0, ONE_HOT[0], 1.0), Claim(1, ONE_HOT[1], 1.0)]
        a, ai = merge_spot(SpotState(), agree)
        d, di = merge_spot(SpotState(), disagree)
        self.assertEqual(ai.claim_conflict, 0.0)
        self.assertGreater(di.claim_conflict, 0.0)
        self.assertGreater(a.support, d.support)
        self.assertLess(a.conflict, d.conflict)
        self.assertAlmostEqual(a.support, sat(2.0))

    def test_order_independence(self) -> None:
        claims = [
            Claim(2, [0.7, 0.2, 0.1], 0.6),
            Claim(0, [0.2, 0.6, 0.2], 0.9),
            Claim(1, [0.3, 0.3, 0.4], 0.5),
        ]
        cfg = SettlementConfig()
        a, ai = merge_spot(SpotState(), claims, cfg)
        for seed in range(5):
            shuffled = list(claims)
            random.Random(seed).shuffle(shuffled)
            b, bi = merge_spot(SpotState(), shuffled, cfg)
            self.assertEqual(a.belief, b.belief)
            self.assertAlmostEqual(a.support, b.support, places=12)
            self.assertAlmostEqual(a.conflict, b.conflict, places=12)
            self.assertAlmostEqual(ai.delta, bi.delta, places=12)

    def test_inertia_high_support_resists(self) -> None:
        cfg = SettlementConfig(support_threshold=0.5, conflict_threshold=0.5, change_threshold=0.5, stable_rounds=99)
        # Build two filled drafts: weak and strong, same belief.
        weak, _ = merge_spot(SpotState(), [Claim(0, ONE_HOT[0], 0.3)], cfg)
        strong, _ = merge_spot(
            SpotState(),
            [Claim(i, ONE_HOT[0], 1.0) for i in range(8)],
            cfg,
        )
        challenger = [Claim(0, ONE_HOT[1], 1.0)]
        w2, _ = merge_spot(weak, challenger, cfg)
        s2, _ = merge_spot(strong, challenger, cfg)
        # strong draft has higher resistance r, so it should keep more of token 0
        self.assertGreater(s2.belief[0], w2.belief[0])

    def test_freeze_ignores_claims(self) -> None:
        st = SpotState(belief=[0.2, 0.8, 0.0], support=0.8, conflict=0.1, stable_streak=2, settled=True)
        ns, info = merge_spot(st, [Claim(0, ONE_HOT[0], 1.0)])
        self.assertFalse(info.claimed)
        self.assertEqual(ns.belief, st.belief)
        self.assertTrue(ns.settled)

    def test_no_claim_preserves_filled_and_blank(self) -> None:
        blank, bi = merge_spot(SpotState(), [])
        self.assertFalse(blank.filled)
        self.assertFalse(bi.claimed)
        st = SpotState(belief=[0.4, 0.6, 0.0], support=0.8, conflict=0.1, stable_streak=0)
        ns, info = merge_spot(st, [], SettlementConfig(stable_rounds=1))
        self.assertEqual(ns.belief, st.belief)
        self.assertTrue(ns.settled)
        self.assertFalse(info.claimed)

    def test_settles_after_consecutive_stable_rounds(self) -> None:
        cfg = SettlementConfig(support_threshold=0.5, conflict_threshold=0.2, change_threshold=0.2, stable_rounds=2)
        claims = [[Claim(0, [0.9, 0.05, 0.05], 1.0), Claim(1, [0.9, 0.05, 0.05], 1.0)]]
        states = [SpotState()]
        r1, _ = settle_round(states, claims, cfg)
        self.assertTrue(r1[0].filled)
        self.assertFalse(r1[0].settled)  # blank -> first delta is 1.0, streak resets
        r2, _ = settle_round(r1, claims, cfg)
        self.assertFalse(r2[0].settled)  # first stable change round -> streak 1
        r3, _ = settle_round(r2, claims, cfg)
        self.assertTrue(r3[0].settled)
        # next round stable state frozen
        r4, infos = settle_round(r3, claims, cfg)
        self.assertTrue(r4[0].settled)
        self.assertFalse(infos[0].claimed)

    def test_commit_and_sample(self) -> None:
        st = SpotState(belief=[0.1, 0.7, 0.2])
        self.assertEqual(commit_token(st), 1)
        st_tie = SpotState(belief=[0.5, 0.5, 0.0])
        self.assertEqual(commit_token(st_tie), 0)
        rng = random.Random(0)
        picks = [sample_token(st, rng, temperature=1.0) for _ in range(20)]
        self.assertTrue(all(0 <= p < 3 for p in picks))
        with self.assertRaises(ValueError):
            commit_token(SpotState())
        with self.assertRaises(ValueError):
            merge_spot(SpotState(), [Claim(0, [1.0], 1.5)])


if __name__ == "__main__":
    unittest.main()
