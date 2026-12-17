"""Cross-check the optimized paired tests without using the public data."""

import math
import unittest
from itertools import combinations

import numpy as np

from expression import adjust, held_out_order
from expression import test_arms as compare_arms
from samples import match


def explicit_order(x, active):
    treated = np.flatnonzero(active)
    placebo = np.flatnonzero(1 - active)
    hits = 0
    for i in treated:
        for j in placebo:
            ai = x[treated[treated != i]].mean(axis=0)
            bj = x[placebo[placebo != j]].mean(axis=0)
            correct = ((x[i] - ai) ** 2 + (x[j] - bj) ** 2).sum()
            flipped = ((x[i] - bj) ** 2 + (x[j] - ai) ** 2).sum()
            hits += 0.5 if abs(correct - flipped) <= 2e-9 else float(correct < flipped)
    return hits


class Audit(unittest.TestCase):
    def test_unequal_arms(self):
        x = np.random.default_rng(123).normal(size=(11, 6))
        groups = np.array(
            [
                [float(i in choice) for i in range(11)]
                for choice in combinations(range(11), 5)
            ]
        )
        expected = np.array([explicit_order(x, g) for g in groups])
        np.testing.assert_array_equal(held_out_order(x @ x.T, groups), expected)
        summary, p, _ = compare_arms(x[:5], x[5:])
        self.assertEqual(summary["assignments"], math.comb(11, 5))
        self.assertAlmostEqual(
            summary["order_p"], np.mean(expected >= expected[0]), places=7
        )
        diffs = np.abs(
            np.asarray(
                [x[g == 1].mean(axis=0) - x[g == 0].mean(axis=0) for g in groups]
            )
        )
        np.testing.assert_allclose(p, np.mean(diffs >= diffs[0] - 1e-10, axis=0))

    def test_null_ties(self):
        a = np.ones((5, 7))
        summary, p, q = compare_arms(a, a)
        self.assertEqual(summary["correct_fraction"], 0.5)
        self.assertEqual(summary["order_p"], 1)
        np.testing.assert_array_equal(p, np.ones(7))
        np.testing.assert_array_equal(q, np.ones(7))

    def test_adjustment(self):
        np.testing.assert_allclose(
            adjust(np.array([0.2, 0.01, 0.5, 0.1, 0.1])),
            [0.25, 0.05, 0.5, 1 / 6, 1 / 6],
        )

    def test_sample_ambiguity(self):
        with self.assertRaises(ValueError):
            match(["A-1_S1", "A1_S3"], ["Placebo-0m"] * 2, [], "standard")
        with self.assertRaises(ValueError):
            match(["A-1_S1"], ["Placebo-0m"], [(1, 0, "Nilotinib", "A1")], "standard")
        with self.assertRaises(ValueError):
            match(["A-1_S1"], ["Placebo-0m"], [(1, 12, "Placebo", "A1")], "standard")


if __name__ == "__main__":
    unittest.main()
