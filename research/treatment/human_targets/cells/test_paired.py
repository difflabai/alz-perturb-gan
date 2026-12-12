"""Tests of donor alignment, joint resampling and held-donor isolation."""

import unittest

import numpy as np
import pandas as pd

import effects as fx
import paired


class PairedCheck(unittest.TestCase):
    def test_match_and_fix_folds(self):
        a = pd.DataFrame({"age": [80, 78, 78, 79]}, index=["a", "b", "c", "d"])
        b = a.loc[["b", "d", "a"]]
        rows, meta, fold = paired.align(a, b, np.array([0, 1, 2, 2]))
        np.testing.assert_array_equal(rows["astrocytes"], [2, 0, 1])
        np.testing.assert_array_equal(rows["neurons"], [0, 1, 3])
        np.testing.assert_array_equal(fold, [0, 1, 2])
        self.assertEqual(meta.age.tolist(), [80, 78, 79])
        b.iloc[1, 0] = 30
        with self.assertRaises(AssertionError):
            paired.align(a, b, np.array([0, 1, 2, 2]))

    def test_align_rejects_duplicates(self):
        a = pd.DataFrame({"v": [1, 2, 3]}, index=["x", "y", "z"])
        with self.assertRaises(AssertionError):
            paired.align(a, a.loc[["x", "x", "y", "z"]], np.arange(3))

    def test_joint_resampling(self):
        x = np.arange(10, dtype=float).reshape(-1, 1, 1)
        y = np.repeat([0, 1], 5)
        z = np.concatenate([x, x + 1, np.ones_like(x)], axis=1)
        a, b = fx.bootstrap(z, y, 100)
        np.testing.assert_allclose((b - a)[:, 2], 0)
        np.testing.assert_allclose(a[:, 1] - a[:, 0], 1)
        self.assertLess(a[:, 0].max(), b[:, 0].min())

    def test_strata(self):
        age = np.array([65, 65, 73, 73, 73, 73, 90])
        y = np.array([0, 1, 0, 0, 1, 1, 1])
        sex = np.array(["m", "m", "f", "f", "f", "f", "f"])
        x = np.array([2, 3, -4, -4, -1, -1, 1000])[:, None]
        n, d = fx.adjusted(x, y, sex, age, 1)
        self.assertEqual(n, 6)
        np.testing.assert_allclose(d, (2 + 4 * 3) / 6)
        with self.assertRaises(ValueError):
            fx.adjusted(x, y, np.where(y, "m", "f"), age, 1)

    def test_prediction_ignores_held_expression(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((16, 5))
        z = rng.standard_normal((16, 3))
        train = np.arange(16) < 12
        y = np.arange(16) % 2
        gens = [
            {
                k: {s: rng.standard_normal((2, 64, 3)) for s in fx.STEPS}
                for k in ("conditional", "separate")
            }
            for _ in fx.SEEDS
        ]

        def result():
            return list(fx.forecasts(train, z, x, y, np.arange(16), gens))

        a = result()
        x[~train] *= -1000
        z[~train] = -90
        y[~train] = 0
        b = result()
        self.assertEqual(len(a), 11)
        for lhs, rhs in zip(a, b, strict=True):
            np.testing.assert_array_equal(lhs[-1], rhs[-1])

    def test_cell_interaction(self):
        y = np.tile([0, 1], 6)
        x = np.ones((12, len(fx.PANEL)))
        xx = {k: pd.DataFrame(x, columns=fx.PANEL) for k in fx.CELLS}
        xx["astrocytes"] = xx["astrocytes"].copy()
        xx["astrocytes"]["EGFR"] = 3 + 2 * y
        s = fx.observed(xx, y, np.repeat("f", 12), np.repeat(70, 12), np.arange(12) % 3)
        a = s[s.gene == "EGFR"].set_index("cell")
        self.assertTrue(a.loc["astrocytes", "consistent_increase"])
        self.assertEqual(a.loc["within_donor", "delta"], 2)
        self.assertFalse(a.loc["neurons", "consistent_increase"])


if __name__ == "__main__":
    unittest.main()
