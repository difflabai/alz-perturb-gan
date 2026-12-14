import unittest

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, norm
from sklearn.metrics import average_precision_score

from claims import average_precision
from correction import check, wald
from curves import cox, steps


class Audit(unittest.TestCase):
    def test_ties_and_repeated_sets(self):
        gen = np.random.default_rng(225)
        y = gen.binomial(1, 0.3, 51)
        x = gen.integers(0, 6, 51)
        w = gen.integers(0, 4, size=(10, 51))
        score = average_precision(y, x, w)
        np.testing.assert_allclose(
            score,
            [average_precision_score(np.repeat(y, k), np.repeat(x, k)) for k in w],
        )

    def test_event_check(self):
        a = pd.DataFrame(
            {
                "survival": [1.0, 0.9, 0.9, 0.75],
                "at_risk": [10, 10, np.nan, 6],
                "time": [0, 1, 2, 3],
                "ci_upper": 1,
                "ci_lower": 0.2,
            }
        )
        result, counts, _ = steps(a)
        self.assertEqual(counts.sum(), 2)
        self.assertEqual(result["missing_risk_no_event"], 1)
        self.assertAlmostEqual(result["max_survival_error"], 0.0)
        a.loc[1, "at_risk"] = np.nan
        with self.assertRaises(AssertionError):
            steps(a)

    def test_group_score(self):
        v = np.ones(4)
        self.assertAlmostEqual(cox([v, 2 * v], [20 * v, 20 * v]), 0.5)
        self.assertAlmostEqual(cox([v, 2 * v], [10 * v, 20 * v]), 1.0)

    def test_wald_vertices(self):
        r = np.random.default_rng(45)
        for hr, sig in zip(
            r.uniform(0.34, 0.91, 100), r.uniform(0.01, 0.17, 100), strict=True
        ):
            lo, hi = hr * np.exp(np.array([-1, 1]) * norm.ppf(0.975) * sig)
            p = 2 * norm.sf(abs(np.log(hr)) / sig)
            small, large = wald(*np.round([hr, lo, hi], 2))
            self.assertLessEqual(small, p)
            self.assertGreaterEqual(large, p)

    def test_bh_ceiling(self):
        r = np.random.default_rng(49)
        beta = r.uniform(-0.51, -0.12, 210)
        se = r.uniform(0.046, 0.17, 210)
        p = 2 * norm.sf(abs(beta) / se)
        q = false_discovery_control(p)
        d = pd.DataFrame(
            {
                "Drug": np.arange(210),
                "method": "a",
                "HR_MCI": np.exp(beta).round(2),
                "Lower_CI": np.exp(beta - norm.ppf(0.975) * se).round(2),
                "Upper_CI": np.exp(beta + norm.ppf(0.975) * se).round(2),
                "FDR_MCI": q,
            }
        )
        for ix in (np.argsort(q)[:12], np.arange(12)):
            part, _ = check(d.iloc[ix])
            self.assertFalse(part.above_bh_ceiling.any())
            self.assertTrue(part.wald_low.notna().all())


if __name__ == "__main__":
    unittest.main()
