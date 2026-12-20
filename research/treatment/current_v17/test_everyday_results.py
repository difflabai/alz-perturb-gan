"""Checks for decisions, missing data, signs, counts, shared uncertainties and replay."""

import itertools
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.stats import ttest_ind_from_stats

from everyday_compare import bounds, budget, families, precision, run
from everyday_read import (
    NAN,
    UNKNOWN,
    adjusted,
    analysis,
    interval,
    newcombe,
    resolve,
    welch,
)
from everyday_screen import OUT, D, read


class Report(unittest.TestCase):
    def test_thresholds(self):
        self.assertTrue(adjusted("<0.05", NAN, NAN, NAN))
        self.assertFalse(adjusted("0.05", NAN, NAN, NAN))
        self.assertFalse(adjusted(">0.1", NAN, NAN, NAN))
        self.assertIsNone(adjusted("<0.97", NAN, NAN, NAN))
        self.assertTrue(adjusted("", 0.1, 0.3, 95))
        self.assertFalse(adjusted("", 0.1, 1.1, 95, 1))
        self.assertIsNone(adjusted("", 1, 2, 90))
        self.assertIsNone(adjusted("0.001", -1, 2, 95))
        self.assertEqual(resolve(-1, True), "fail")
        self.assertEqual(resolve(1, True), "pass")
        self.assertEqual(resolve(1, False), "fail")
        self.assertEqual(resolve(NAN, False), UNKNOWN)
        self.assertEqual(resolve(1, None), UNKNOWN)
        with self.assertRaises(ValueError):
            adjusted("<0455", NAN, NAN, NAN)

    def test_matching(self):
        r = SimpleNamespace(analysis=1, kind="", unit="ADL")
        for changed in [
            {"groupIds": ["b", "c"]},
            {"ciNumSides": "ONE_SIDED"},
            {"estimateComment": "credible interval"},
        ]:
            with self.assertRaises(ValueError):
                analysis(
                    r,
                    {"analyses": [dict({"groupIds": ["a", "b"]}, **changed)]},
                    "a",
                    "b",
                )

    def test_crude(self):
        for a, b in [(0, 0), (0, 5), (7, 2), (14, 15)]:
            ab = np.array(newcombe(a, b, 14, 15))
            ba = np.array(newcombe(b, a, 15, 14))
            np.testing.assert_allclose(ab, -ba[::-1], atol=1e-12)
            self.assertTrue(np.all(abs(ab) <= 100))
        for a, b in [(1, 1), (1, 2), (1, 10)]:
            lo, hi = welch(a, b, 16, 27, 2, 3)
            test = ttest_ind_from_stats(a, 2, 16, b, 3, 27, equal_var=False)
            self.assertEqual(lo > 0 or hi < 0, test.pvalue < 0.05)
        for kind, spread in [
            ("MEAN", "Standard Error"),
            ("LEAST_SQUARES_MEAN", "Standard Deviation"),
        ]:
            with self.assertRaises(ValueError):
                interval(
                    SimpleNamespace(sample="table", arm_counts=""),
                    {"paramType": kind, "dispersionType": spread},
                    2,
                    3,
                    12,
                    12,
                    4,
                    3,
                    "points",
                )

    def test_ties(self):
        np.testing.assert_allclose(
            budget(np.array([3.0, 2, 2, 2, 1]), 2), [1, 1 / 3, 1 / 3, 1 / 3, 0]
        )
        self.assertAlmostEqual(
            precision(np.array([2, 2, 1]), np.array([0, 1, 1])), 0.25 + 1 / 3
        )
        self.assertTrue(np.isnan(precision(np.array([2]), np.array([0]))))
        w = np.array([1.0, 0, 0, -1, 1 / 3, -1 / 3])
        y = np.array([1, 0, 0, 0, 0, 0])
        u = np.array([False, True, False, True, True, True])
        values = [
            w @ (y + u * np.array(p)) for p in itertools.product((0, 1), repeat=6)
        ]
        np.testing.assert_allclose(bounds(w, y, u), [min(values), max(values)])
        g = families([{"a"}, {"b"}, {"a", "b"}, {"d"}, set(), set()])
        self.assertEqual(len(set(g[:3])), 1)
        self.assertEqual(len(set(g)), 4)

    def test_report(self):
        run(True)
        o = read(OUT / "results.csv")
        h = read(OUT / "harms.csv")
        q = read(OUT / "protocols.csv")
        for file in ("population", "harms", "results", "reports"):
            self.assertTrue(read(OUT / (file + ".csv")).trial.equals(q.trial))
        self.assertEqual(o[o.test_source == ""].outcome.unique().tolist(), ["unknown"])
        self.assertTrue(
            o[o.test_source == "report"].report.str.startswith("https://").all()
        )
        self.assertTrue((o.selected == q.selected).all())
        for key in ["serious", "deaths"]:
            missing = h[key + "_n_active"].eq("") | h[key + "_n_control"].eq("")
            self.assertTrue(h.loc[missing, key + "_per_100"].eq("").all())
        if D == "copd":
            r = o.set_index("trial")
            for k in ["NCT00662740", "NCT00668772", "NCT01006616", "NCT01862536"]:
                self.assertEqual(r.loc[k, "outcome"], UNKNOWN)
            self.assertEqual(r.loc["NCT02459080", "outcome"], "pass")
            self.assertEqual(r.loc["NCT02512510", "outcome"], "fail")
            self.assertAlmostEqual(
                float(r.loc["NCT02459080", "benefit"]), 100 * (70 / 148 - 46 / 136)
            )
        if D == "alz":
            self.assertEqual(o.loc[o.trial == "NCT00940589", "outcome"].item(), UNKNOWN)
            self.assertTrue(
                o.loc[o.pooled_baseline_sd.eq(""), "larger"].eq(UNKNOWN).all()
            )
            self.assertEqual(o.loc[o.trial == "NCT01504854", "larger"].item(), "yes")
            self.assertEqual(o.loc[o.trial == "NCT00679627", "larger"].item(), "no")
        if D == "osteo":
            self.assertEqual(o.loc[o.trial == "NCT00150969", "outcome"].item(), UNKNOWN)
            self.assertTrue(o.loc[o.unit == "events", "larger"].eq(UNKNOWN).all())
            self.assertAlmostEqual(
                float(o.loc[o.trial == "NCT00529373", "benefit"].item()),
                100 * (542 / 6910 - 251 / 6770),
            )


if __name__ == "__main__":
    unittest.main()
