"""Guard donor omission, sensitivity analysis, permutations and seed recovery."""

import unittest

import numpy as np
import pandas as pd

from anticipate import PANEL
from lipids import diagnose, estimates, maximum_test
from sea_data import REGIONS
from stability import consensus
from vascular_model import SEEDS


class LipidSensitivity(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(849)
        self.a = pd.DataFrame(rng.normal(size=(25, 3)), columns=list("abc"))
        self.b = pd.DataFrame(rng.normal(size=(25, 2)), columns=list("uv"))
        self.z = np.column_stack([np.ones(25), rng.normal(size=25)])

    def test_no_own_label(self):
        p = self.b.u.to_numpy(copy=True)
        expected = estimates(self.z, p)
        p[4] += 1e7
        self.assertAlmostEqual(estimates(self.z, p)[4], expected[4])
        pred = estimates(self.z[:, :1], p)
        np.testing.assert_allclose(pred, (p.sum() - p) / (len(p) - 1))

    def test_deletions(self):
        vals = diagnose(self.a, self.b, self.z[:, :1], draws=25)[0]
        expected = [self.a.a.drop(i).corr(self.b.u.drop(i)) for i in self.a.index]
        self.assertAlmostEqual(vals["deletion_min"], min(expected))
        self.assertAlmostEqual(vals["deletion_max"], max(expected))
        self.assertAlmostEqual(vals["r"], self.a.a.corr(self.b.u))
        self.assertAlmostEqual(vals["rank"], self.a.a.corr(self.b.u, method="spearman"))

    def test_same_permutation(self):
        s1 = (self.a, self.b, self.z)
        s2 = (self.a.iloc[-2::-1], self.b.iloc[-2::-1], self.z[-2::-1])
        test = maximum_test(dict(zip(REGIONS, [s1, s2])), draws=59)
        self.assertTrue((test.p <= test.p_max).all())
        self.assertTrue(test.people.eq(24).all())
        self.assertEqual(test.groupby(["marker", "outcome"]).p_max.nunique().max(), 1)
        s2 = (self.a, self.b.iloc[::-1], self.z)
        with self.assertRaises(ValueError):
            maximum_test(dict(zip(REGIONS, [s1, s2])), draws=2)

    def test_seed_consensus(self):
        t = pd.DataFrame({"fold": np.repeat(np.arange(3), 2), "seed": list(SEEDS) * 3})
        x = np.arange(6 * len(PANEL)).reshape(6, len(PANEL))
        t[PANEL] = x
        result = dict(consensus(t, x.mean(0)))
        self.assertEqual(len(result), 12)
        np.testing.assert_allclose(result["omit fold 1"], x[[0, 1, 4, 5]].mean(0))
        np.testing.assert_allclose(result[f"seed {SEEDS[0]}"], x[::2].mean(0))
        with self.assertRaises(AssertionError):
            list(consensus(t, x.mean(0) + 1))


if __name__ == "__main__":
    unittest.main()
