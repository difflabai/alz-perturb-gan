import itertools
import unittest

import numpy as np
import pandas as pd

from learning import fit_slopes
from mouse import holm, reassign, sex_effects
from trajectory import conditional_latency


class AnimalUnits(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "sex": ["F"] * 6 + ["M"] * 5,
                "active": [True] * 4 + [False] * 2 + [True] * 2 + [False] * 3,
                "y": [3.0, 4.0, 9.0, 2.0, 7.0, 2.0, 5.0, 3.0, 2.0, 1.0, 2.0],
            }
        )

    def test_all_allocations(self):
        a = np.array([2.0, 3.0])
        b = np.array([0.0, 0.0, 7.0])
        z = np.r_[a, b]
        expected = []
        for pair in itertools.combinations(range(5), 2):
            expected.append(np.mean(z[list(pair)]) - np.mean(np.delete(z, pair)))
        np.testing.assert_allclose(reassign(a, b), expected)
        self.assertEqual(len(expected), 10)

    def test_missing_and_ties(self):
        d = self.df.assign(y=1.0)
        r = sex_effects(d, np.random.default_rng(5), True)
        self.assertEqual(r["difference"], 0.0)
        self.assertEqual(r["p"], 1.0)
        self.assertEqual(r["observed_pr"], 0.5)
        self.assertAlmostEqual(r["low_pr"], 7 / 72)
        self.assertAlmostEqual(r["high_pr"], 65 / 72)
        self.assertEqual(r["permutations"], 150)

    def test_drop_direct(self):
        d = self.df

        def est(x):
            m = x.groupby(["sex", "active"]).y.mean().unstack()
            return (m[True] - m[False]).mean()

        observed = sex_effects(d, np.random.default_rng(3), True)
        leave = [est(d.drop(i)) for i in d.index]
        self.assertAlmostEqual(observed["difference"], est(d))
        self.assertAlmostEqual(min(leave), observed["omit_min"])
        self.assertAlmostEqual(max(leave), observed["omit_max"])

    def test_holm(self):
        np.testing.assert_allclose(
            holm([0.03, 0.01, 0.035, 0.8]), [0.09, 0.04, 0.09, 0.80]
        )

    def test_same_direction(self):
        t = np.arange(1, 6)
        v = np.array([10.0 - 2 * t, 7.0 + t, 3 + 0 * t])
        np.testing.assert_allclose(fit_slopes(v, t), [2.0, -1.0, 0.0])
        np.testing.assert_allclose(fit_slopes(v[:, 1:], t[1:]), [2.0, -1.0, 0.0])

    def test_conditional_sign(self):
        m = self.df.rename(columns={"y": "Day1"})
        m["sex"] = m.sex.str.lower()
        m["treat"] = np.where(m.active, "EC5026", "control")
        m["Day5"] = m.Day1 * 0.4 + 3 - m.active * np.where(m.sex == "f", 2.0, 4.0)
        np.testing.assert_allclose(conditional_latency(m).values, 3.0)


if __name__ == "__main__":
    unittest.main()
