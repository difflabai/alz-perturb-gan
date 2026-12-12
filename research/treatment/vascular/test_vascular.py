"""No independent samples from duplicated nuclei, test-only RNA or model draws."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from cross import SIMPLE, compare, estimate, features
from signal_test import assess, covariates, pair_corr, programming, resample
from vascular_model import JOIN, TRANSPORT, match


class Pairing(unittest.TestCase):
    def setUp(self):
        self.n = 40
        self.rng = np.random.default_rng(155)
        self.meta = pd.DataFrame(
            {
                "case": [0, 1] * 20,
                "female": self.rng.integers(2, size=self.n),
                "age": self.rng.integers(60, 81, self.n),
                "top": [False, True] * 20,
                "microglia_n": 31,
                "endothelium_n": 28,
                "microglia_depth": 24300,
                "endothelium_depth": 19000,
            }
        )

    def test_mismatched_identity(self):
        left = self.meta.iloc[:12]
        right = left.iloc[::-1].copy()
        data = {"microglia": (None, left), "endothelium": (None, right)}
        np.testing.assert_array_equal(match(data), left.index)
        right.loc[0, "female"] = 9
        with self.assertRaises(ValueError):
            match(data)
        data["endothelium"] = (None, pd.concat([left, left]))
        with self.assertRaises(ValueError):
            match(data)

    def test_stratification(self):
        y = self.meta.case.to_numpy()
        ids = resample(y)
        self.assertEqual(ids.shape, (5000, len(y)))
        self.assertTrue((y[ids[:, :20]] == 0).all() and (y[ids[:, 20:]] == 1).all())

    def test_composite_weights(self):
        x = pd.DataFrame(np.eye(6), columns=JOIN + TRANSPORT)
        scores = programming(x)
        np.testing.assert_allclose(scores.combined, 1 / 6)
        np.testing.assert_allclose(scores.junction[:3], 1 / 3)
        np.testing.assert_allclose(scores.transport[:3], 0)

    def test_residualization(self):
        z = covariates(self.meta, True)
        a = self.rng.normal(size=(self.n, 1))
        y = a + z[:, 2:3] * 87
        self.assertAlmostEqual(pair_corr(a, y, z)[0, 0], 1)
        self.assertTrue(np.isnan(pair_corr(a, np.zeros_like(y), z)[0, 0]))

    def test_no_support_leak(self):
        x = self.rng.normal(size=(self.n, 8))
        centers = self.rng.normal(size=(128, 8))
        a = features(x, centers, np.arange(30))
        x[39] += 500
        b = features(x, centers, np.arange(30))
        np.testing.assert_array_equal(a[:39, :39], b[:39, :39])

    def test_held_context(self):
        s = SimpleNamespace(
            train=np.arange(30),
            test=np.arange(30, 40),
            coord=self.rng.normal(size=(self.n, 8)),
        )
        x = self.rng.normal(size=self.n)
        state = [
            {
                k: {
                    step: self.rng.normal(size=(2, 64, 8)) for step in (750, 1500, 3000)
                }
                for k in ("separate", "conditional")
            }
            for _ in (22, 251)
        ]
        y = self.rng.normal(size=self.n)
        p = estimate(self.meta, s, x, state, y[s.train])
        self.meta["endothelium_depth"] = 21
        self.meta["endothelium_n"] = 9
        y[s.test] += 15
        b = estimate(self.meta, s, x, state, y[s.train])
        for key in p:
            np.testing.assert_array_equal(p[key], b[key])
        with self.assertRaises(ValueError):
            estimate(self.meta, s, x, state, y)

    def test_no_pass_on_mean_tie(self):
        e = pd.DataFrame(
            np.ones((40, len(SIMPLE) + 1)), columns=[*SIMPLE, "separate 3000"]
        )
        self.assertFalse(compare(e, resample(self.meta.case.to_numpy()))[1])

    def test_no_pass_on_sparse_expression(self):
        a = pd.DataFrame(
            {
                "cell": ["microglia"],
                "gene": ["PLA2G7"],
                "fraction_control": [0.1],
                "fraction_case": [0.4],
            }
        )
        links = pd.DataFrame(
            {
                "predictor": ["PLA2G7"] * 3,
                "index": ["combined", "junction", "transport"],
                "adjusted": -0.4,
                "high": -0.2,
                "case": -0.1,
                "control": -0.4,
                "valid_draws": 5000,
            }
        )
        self.assertFalse(assess(a, links)["detected"])


if __name__ == "__main__":
    unittest.main()
