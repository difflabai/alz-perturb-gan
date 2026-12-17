"""Small numerical checks against explicit refits on unrelated families."""

import unittest

import numpy as np
import pandas as pd

from fit import blocks, combine, margin, ridge_blocks
from inputs import CG, MAIN, OBS, PRIME, study
from roster import HERE, kernels, read


class FitTests(unittest.TestCase):
    def test_group_deletion(self):
        g = np.array(list("aacdddceffhijkkltsuuxyvz"))
        rng = np.random.default_rng(4)
        n = len(g)
        y = rng.normal(size=(n, 2))
        x = rng.normal(size=(n, 8))
        k = kernels.cosine(x)
        for subset in [np.arange(n), np.arange(0, n, 2), np.arange(9), np.arange(18)]:
            test = np.arange(n)
            pred = ridge_blocks(k, subset, test, g, y)
            self.assertEqual(pred.shape, y.shape)
            for i in test:
                fit = subset[g[subset] != g[i]]
                expected = (
                    kernels.ridge(k[np.ix_(fit, fit)], k[np.ix_([i], fit)]) @ y[fit]
                )
                np.testing.assert_allclose(pred[[i]], expected, atol=1e-12)
                yt = y.copy()
                yt[g == g[i]] = 1e8
                np.testing.assert_allclose(
                    pred[[i]], ridge_blocks(k, subset, np.array([i]), g, yt), atol=1e-12
                )
            m, h = blocks(k, subset, test, g, y)
            for i in test:
                fit = subset[g[subset] != g[i]]
                np.testing.assert_allclose(m[i], y[fit].mean(0))
                np.testing.assert_allclose(
                    h[[i]], kernels.neighbors(k[np.ix_([i], fit)]) @ y[fit]
                )

    def test_direction(self):
        y = np.array([[1, 3], [4, 2]])
        np.testing.assert_array_equal(margin(y, "copd"), [1, 2])
        np.testing.assert_array_equal(margin(y, "osteo"), [-1, -4])
        np.testing.assert_array_equal(margin(y, "alz"), [-3, -6])
        t = pd.DataFrame(
            {MAIN: [2, 1, 0], CG: [-4, 0, 100], "CellGemma measured": [2, 2, 1]}
        )
        z = combine(t)
        self.assertAlmostEqual(z[PRIME].max(), 2 / 3)
        self.assertGreater(z[OBS][0], z[OBS][1])

    def test_groups(self):
        v, k, order = study()
        self.assertEqual(set(v.family), set(order))
        a, b = np.where(k >= 0.50)
        np.testing.assert_array_equal(v.family.values[a], v.family.values[b])
        self.assertTrue((v.groupby(v.key.str[:14]).family.nunique() == 1).all())

    def test_concentrations(self):
        a = read(HERE / "amounts.csv")
        v = read(HERE / "compounds.csv")
        for pool, factor in [("near", 2), ("tight", 1.25), ("exact", 1)]:
            t = a[a.pool == pool]
            self.assertTrue((t.lowest >= v.um.iloc[0] / factor - 1e-9).all())
            self.assertTrue((t.highest <= v.um.iloc[0] * factor + 1e-9).all())
            self.assertTrue(set(t.key) <= set(a[a.pool == "all"].key))


if __name__ == "__main__":
    unittest.main()
