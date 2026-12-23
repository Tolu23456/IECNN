"""Pure-Python dot-specialisation diagnostic tests."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.specialisation import summarise_dot_specialisation  # noqa: E402


class TestSpecialisation(unittest.TestCase):
    def test_uniform_dots_have_no_specialisation(self) -> None:
        counts = [[5, 5, 5, 5], [5, 5, 5, 5]]
        correct = [[2, 2, 2, 2], [2, 2, 2, 2]]
        out = summarise_dot_specialisation(counts, correct)
        self.assertEqual(out["num_dots"], 2)
        self.assertEqual(out["num_spots"], 4)
        self.assertEqual(out["total_claims"], 40.0)
        self.assertEqual(out["active_dots"], 2)
        self.assertEqual(out["mean_dot_spot_concentration"], 0.0)
        self.assertAlmostEqual(out["mean_spot_purity"], 0.5)
        self.assertEqual(out["spot_purity_excess"], 0.0)
        self.assertEqual(out["dots_per_spot"], [2, 2, 2, 2])
        for row in out["comparative_accuracy_advantage"]:
            for x in row:
                self.assertAlmostEqual(x, 0.0)
        for row in out["dot_spot_claim_accuracy"]:
            self.assertEqual(row, [0.4, 0.4, 0.4, 0.4])

    def test_perfect_spot_specialisation(self) -> None:
        # Two dots own disjoint pairs of spots; each spot is won by one dot.
        counts = [[10, 10, 0, 0], [0, 0, 10, 10]]
        correct = [[8, 8, 0, 0], [0, 0, 9, 9]]
        calib = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]]
        out = summarise_dot_specialisation(counts, correct, calib)
        self.assertAlmostEqual(out["mean_dot_spot_concentration"], 0.5)
        self.assertAlmostEqual(out["mean_spot_purity"], 1.0)
        self.assertAlmostEqual(out["spot_purity_excess"], 1.0)
        self.assertEqual(out["dots_per_spot"], [1, 1, 1, 1])
        self.assertEqual(out["dominant_spot_by_dot"], [0, 2])
        self.assertEqual(out["claims_by_dot"], [20.0, 20.0])
        self.assertEqual(out["claims_by_spot"], [10.0, 10.0, 10.0, 10.0])
        self.assertAlmostEqual(out["dot_spot_claim_accuracy"][0][0], 0.8)
        self.assertAlmostEqual(out["dot_spot_claim_accuracy"][1][2], 0.9)
        self.assertAlmostEqual(out["dot_spot_claim_calibration_mse"][0][0], 0.1)
        self.assertAlmostEqual(out["dot_spot_claim_calibration_mse"][1][2], 0.2)
        self.assertEqual(out["spot_dot_shares"][0], [1.0, 0.0])
        self.assertEqual(out["spot_dot_shares"][2], [0.0, 1.0])
        self.assertAlmostEqual(out["dot_spot_shares"][0][0], 0.5)
        # No peer made claims on this spot, so peer advantage is undefined
        # and reported as neutral zero.
        adv = out["comparative_accuracy_advantage"]
        self.assertEqual(adv[0][0], 0.0)
        self.assertEqual(adv[1][2], 0.0)

    def test_comparative_accuracy_advantage(self) -> None:
        counts = [[8, 2], [2, 8]]
        correct = [[8, 0], [0, 8]]
        out = summarise_dot_specialisation(counts, correct)
        adv = out["comparative_accuracy_advantage"]
        self.assertAlmostEqual(adv[0][0], 1.0)
        self.assertAlmostEqual(adv[0][1], -1.0)
        self.assertAlmostEqual(adv[1][0], -1.0)
        self.assertAlmostEqual(adv[1][1], 1.0)

    def test_single_dot_and_missing_counts_are_finite(self) -> None:
        out = summarise_dot_specialisation([[0, 0, 0, 0]])
        self.assertEqual(out["active_dots"], 0)
        self.assertEqual(out["dominant_spot_by_dot"], [None])
        self.assertEqual(out["spot_purity_excess"], 0.0)
        self.assertEqual(out["mean_spot_purity"], 0.0)
        out1 = summarise_dot_specialisation([[3, 1, 0, 0]], [[3, 1, 0, 0]])
        self.assertEqual(out1["active_dots"], 1)
        self.assertAlmostEqual(out1["mean_spot_purity"], 1.0)
        self.assertEqual(out1["spot_purity_excess"], 0.0)
        self.assertEqual(out1["dots_per_spot"], [1, 1, 0, 0])

    def test_validation_rejects_bad_shapes_and_values(self) -> None:
        with self.assertRaises(ValueError):
            summarise_dot_specialisation([])
        with self.assertRaises(ValueError):
            summarise_dot_specialisation([[1, 2], [3]])
        with self.assertRaises(ValueError):
            summarise_dot_specialisation([[-1, 2]])
        with self.assertRaises(ValueError):
            summarise_dot_specialisation([[1, 2]], [[2, 0]])
        with self.assertRaises(ValueError):
            summarise_dot_specialisation([[1, 0]], claim_correct=[[1, 0], [0, 0]])
        with self.assertRaises(ValueError):
            summarise_dot_specialisation([[float("nan"), 0]])


if __name__ == "__main__":
    unittest.main()
