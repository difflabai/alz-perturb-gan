import unittest

import pandas as pd

from window import exposure


class ExposureTest(unittest.TestCase):
    def setUp(self):
        self.pk = pd.DataFrame(
            [
                {
                    "study_mg": 1,
                    "n": 2,
                    "geometric_total_peak_nM": 1000.0,
                    "geometric_total_peak_ng_ml": 405.4,
                    "geometric_total_auc48_ng_h_ml": 405.4 * 24,
                }
            ]
        )
        self.a = pd.DataFrame(
            {
                "name": ["EC5026", "EC5026", "other"],
                "ok": [True] * 3,
                "assay": ["a", "b", "c"],
                "nm": [5.0, 10.0, 4.0],
                "relation": ["="] * 3,
            }
        )
        self.r = {
            "one": 1.0,
            "median": 0.5,
            "nearest": 0.1,
            "ridge": 0.2,
            "smaller_ratio": 0.05,
            "larger_ratio": 0.8,
        }

    def test_units_and_periods(self):
        z = exposure(self.pk, self.a, self.r).set_index(["period", "reference"])
        self.assertEqual(len(z), 6)
        peak = z.loc["peak", "a"]
        self.assertAlmostEqual(peak.implied_free_plasma_nM, 25)
        self.assertAlmostEqual(peak.central_ratio_needed, 0.2)
        self.assertAlmostEqual(peak.ridge_fold, 1)
        self.assertAlmostEqual(z.loc[("mean_48h", "b"), "ridge_fold"], 0.25)
        self.assertAlmostEqual(
            z.loc[("peak", "nominal_challenge"), "central_ratio_needed"], 4
        )
        self.assertTrue((z.smaller_ratio_fold < z.larger_ratio_fold).all())

    def test_censored_assay(self):
        self.a.loc[0, "relation"] = ">"
        with self.assertRaises(AssertionError):
            exposure(self.pk, self.a, self.r)

    def test_bad_units(self):
        self.pk["geometric_total_peak_ng_ml"] *= 1e3
        with self.assertRaises(AssertionError):
            exposure(self.pk, self.a, self.r)

    def test_nonpositive_average(self):
        self.pk["geometric_total_auc48_ng_h_ml"] = 0
        with self.assertRaises(AssertionError):
            exposure(self.pk, self.a, self.r)
