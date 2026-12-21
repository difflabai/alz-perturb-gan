"""No drug counts are needed to check interval coverage, ties, or substitutions."""

import unittest

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from scipy.stats.contingency import odds_ratio

from iteration_scope import local_imports

with local_imports():
    import metabolic_rank as rank
    from metabolic_math import Trial, conditional, grade, holm, log_multiply


class ConditionalTests(unittest.TestCase):
    def test_one_table(self):
        for a, n, b, m in [
            (2, 23, 6, 17),
            (0, 24, 4, 25),
            (7, 65, 0, 65),
            (2, 2, 3, 8),
            (4, 5, 7, 7),
            (6, 10, 8, 9),
            (147, 10230, 196, 10230),
        ]:
            est = conditional([Trial(a, n, b, m)])
            ref = odds_ratio([[a, n - a], [b, m - b]], kind="conditional")
            ci = ref.confidence_interval()
            np.testing.assert_allclose(
                [est["estimate"], est["low"], est["high"]],
                [ref.statistic, ci.low, ci.high],
                rtol=1e-9,
            )
            rv = hypergeom(n + m, a + b, n)
            self.assertAlmostEqual(
                min(1.0, 2 * min(rv.cdf(a), rv.sf(a - 1))), est["p"], places=9
            )

    def test_zero(self):
        for row in [Trial(0, 10, 0, 21), Trial(7, 7, 31, 31)]:
            a = conditional([row])
            self.assertEqual(a["informative"], 0)
            self.assertEqual(grade(a), "unknown")
            self.assertTrue(np.isnan(a["p"]))

    def test_invalid(self):
        for x in [(2, 1, 3, 4), (0, 0, 0, 2), (-1, 2, 3, 10), (0.0, 3, 1, 5)]:
            with self.assertRaises(ValueError):
                Trial(*x)

    def test_inverse(self):
        t = [Trial(1, 30, 0, 17), Trial(3, 38, 7, 53), Trial(0, 18, 4, 12)]
        u = [Trial(a.control, a.m, a.active, a.n) for a in t]
        x, y = conditional(t), conditional(u)
        self.assertAlmostEqual(x["p"], y["p"])
        self.assertAlmostEqual(x["estimate"] * y["estimate"], 1.0)
        self.assertAlmostEqual(x["low"] * y["high"], 1.0)
        self.assertAlmostEqual(x["high"] * y["low"], 1.0)

    def test_no_unstratified_contrast(self):
        # First arm has many more low-risk participants overall. Each trial is tied.
        t = [Trial(2, 100, 1, 50), Trial(14, 20, 140, 200)]
        a = conditional(t)
        self.assertEqual(a["direction"], 0)
        self.assertEqual(a["estimate"], 1.0)
        self.assertEqual(grade(a), "fail")
        self.assertLess(conditional([Trial(16, 120, 141, 250)])["high"], 1.0)

    def test_sum(self):
        t = [Trial(1, 7, 5, 8), Trial(2, 9, 4, 9), Trial(3, 4, 5, 6)]
        v = np.ones(1)
        log = np.zeros(1)
        for row in t:
            log = log_multiply(log, row.coefficients())
            p = hypergeom.pmf(
                np.arange(row.lower, row.upper + 1),
                row.n + row.m,
                row.active + row.control,
                row.n,
            )
            v = np.convolve(v, p)
        np.testing.assert_allclose(np.exp(log), v, rtol=1e-12)
        n = sum(row.active - row.lower for row in t)
        self.assertAlmostEqual(
            conditional(t)["p"], min(1.0, 2 * v[: n + 1].sum(), 2 * v[n:].sum())
        )

    def test_sparse(self):
        a = Trial(0, 100, 20, 100)
        b = Trial(0, 20, 0, 30)
        self.assertEqual(grade(conditional([a, b])), "unknown")
        self.assertEqual(grade(conditional([a, a])), "pass")
        self.assertEqual(grade(conditional([a, Trial(1, 100, 0, 100)])), "unknown")

    def test_adjustment(self):
        np.testing.assert_allclose(
            holm([0.04, np.nan, 0.002, 0.03]), [0.09, 1.0, 0.008, 0.09]
        )
        np.testing.assert_allclose(holm([np.nan] * 9), np.ones(9))


class RankTests(unittest.TestCase):
    def test_same_scores(self):
        q = pd.DataFrame(
            {
                "drug": list("xzbac"),
                "parent": range(5),
                "group": "q",
                "score": [0, 0, 1, 0, 0],
            }
        )
        a = rank.order(q, "score", "test")
        self.assertEqual(list(a.loc[a.picked, "drug"]), list("bac"))
        self.assertEqual(a.at[2, "worst"], 5)
        self.assertEqual(a.share.sum(), 3.0)
        self.assertEqual(a.share.iloc[2], 0.5)

    def test_panel(self):
        q, t, p = rank.prep.frozen()
        self.assertEqual(q.parent.nunique(), 15)
        self.assertEqual(q.trial.nunique(), 26)
        self.assertEqual(t.enrolled.sum(), q.enrolled.sum())
        self.assertEqual(t.molecule.sum(), len(p))
        self.assertEqual(t.generated.nunique(), 2 if rank.D == "copd" else 3)
        self.assertTrue(t.loc[t.molecule, "group"].isin(["dpp", "sglt"]).all())

    def test_no_assumed_arm_order(self):
        r = next(rank.prep.arms().itertuples())
        labels = [
            {"id": r.control, "title": "Placebo"},
            {"id": r.active, "title": "Oral " + r.drug},
        ]
        self.assertEqual(
            rank.prep.verify({"eventGroups": labels}, r), ("Oral " + r.drug, "Placebo")
        )
        labels[0]["title"] = r.drug
        with self.assertRaises(ValueError):
            rank.prep.verify({"eventGroups": labels}, r)


if __name__ == "__main__":
    unittest.main()
