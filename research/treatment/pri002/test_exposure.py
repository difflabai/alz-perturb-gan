"""Checks on synthetic trial records. No individual results are stored."""

import unittest

import numpy as np
from scipy.stats import spearmanr

from exposure import NAMES, errors, exact, forecast, reconcile, summaries


class Exposure(unittest.TestCase):
    def test_ties(self):
        x = np.array([2.0, 1.0, 1.0, 2.0])
        r, n, k, p = exact(x, x)
        self.assertAlmostEqual(r, 1.0)
        self.assertEqual((n, k, p), (24, 8, 1 / 3))
        y = np.array([-2.0, -1.0, -1.0, 0.0])
        self.assertAlmostEqual(exact(x, y)[0], spearmanr(x, y).statistic)

    def test_reconciliation(self):
        a = np.array(
            [
                [1.0, 2.0, 3.0, 2.0, 1.0],
                [1.0, 2.0, 4.0, 3.0, 2.0],
                [0.0, 3.0, 4.0, 6.0, 5.0],
            ]
        )
        m = np.c_[[1.0, 2.0, 3.0], [0.0, 2.0, 6.0]]
        f = np.array([[4.0, 0.0], [3.0, -0.5], [6.0, 1.5]])
        parts = list(reconcile({1: a}, {NAMES[0]: m}, f))
        correct = [v for v in parts if v["within_0.01_both"] == 3]
        self.assertEqual(len(correct), 1)
        self.assertEqual(correct[0]["csf"], "half_difference")
        self.assertEqual(correct[0]["exposure"], "peak")
        self.assertEqual(correct[0]["sorted_csf_max"], 0.0)
        b = a.copy()
        b[-1, 3] = np.nan
        self.assertTrue(np.isnan(summaries(b)["peak"][-1]))

    def test_training_rows_only(self):
        rng = np.random.default_rng(319)
        features = rng.normal(size=(7, 2))
        y = rng.normal(size=7)
        train = np.array([0, 1, 2, 3, 4])
        v = forecast(features, y, train, 5)
        features[6] = 1000
        y[5:] = np.nan
        np.testing.assert_allclose(forecast(features, y, train, 5), v)
        self.assertAlmostEqual(v[0], y[train].mean())

    def test_prediction(self):
        x = np.arange(7.0)
        y = np.c_[x, x + 5.0]
        y[0, 1] = np.nan
        x[1] = np.nan
        d = list(errors(x, y))
        self.assertEqual(len(d), 9)
        for row in d:
            self.assertEqual(row["n"], 5)
            self.assertAlmostEqual(row["mse"], 0.0)


if __name__ == "__main__":
    unittest.main()
