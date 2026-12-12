"""Confirm the independent cross-products, allocations, gene overlap and decision rules."""

import itertools
import unittest

import numpy as np
import pandas as pd

from distance import decomposition, global_change, permutation, squared
from proteins import score
from source import MAIN, quantile


class Measurements(unittest.TestCase):
    def test_cross_products(self):
        rng = np.random.default_rng(14)
        a = rng.normal(size=(21, 3))
        c = rng.normal(size=(21, 2))
        explicit = [
            (a[:, i] - c[:, j]) * (a[:, ii] - c[:, jj])
            for i, ii in itertools.permutations(range(3), 2)
            for j, jj in itertools.permutations(range(2), 2)
        ]
        np.testing.assert_allclose(squared(a, c), np.mean(explicit, axis=0))

    def test_shared_baseline(self):
        # Average over independent, equal-variance random errors with no group change.
        v = np.array(list(itertools.product([-1.0, 1.0], repeat=9)))
        stats = decomposition(pd.DataFrame(v, columns=MAIN))
        self.assertAlmostEqual(stats.projection.mean(), 0)
        self.assertAlmostEqual(stats.ordinary_projection.mean(), 1 / 3)
        self.assertAlmostEqual(stats.displacement.mean(), 0)

    def test_quantile(self):
        x = pd.DataFrame({"a": [1, 1, 3], "b": [6, 2, 4]})
        np.testing.assert_allclose(quantile(x), [[2, 4.5], [2, 1.5], [4.5, 2.5]])

    def test_perfect_recovery(self):
        g = np.linspace(-1, 1, 31)
        x = pd.DataFrame(
            g[:, None] * np.array([0, 0, 0, 1, 1, 1, 0, 0, 0]), columns=MAIN
        )
        d, p, omit = global_change(2.0**x, "median")
        self.assertAlmostEqual(d["reduction"], 1)
        self.assertAlmostEqual(d["fraction_projected"], 1)
        self.assertTrue(d["passes"])
        self.assertEqual(len(p), 20)
        self.assertEqual(len(omit), 10)
        np.testing.assert_allclose(np.sort(p.change), np.sort(-p.change))
        direction = pd.DataFrame({"direct": g, "empirical": g, "separate": g})
        checks = score(x, direction).set_index("method")
        self.assertTrue(checks.loc["direct", "passes"])
        self.assertFalse(checks.loc["separate", "passes"])
        self.assertFalse(score(x.iloc[:10], direction).passes.any())

    def test_tie(self):
        x = pd.DataFrame(np.ones((30, 9)), columns=MAIN)
        p = permutation(x)
        self.assertTrue((p["rank"] == 20).all())


if __name__ == "__main__":
    unittest.main()
