import unittest

import pandas as pd

from evaluate import exposures, group_scores, qualification


class Tests(unittest.TestCase):
    def test_hypotheses(self):
        x = pd.DataFrame(
            {
                "key": ["A", "B", "C", "D", "E"],
                "name": ["x", "y", "z", "a", "leflunomide"],
                "full": ["full" + i for i in "ABCDE"],
                "nominal_nM": [100.0, 100.0, 100.0, 200.0, 100.0],
            }
        )
        t = x.assign(
            row=0,
            total_uM=0.01,
            free_uM=0.003,
            fu=0.3,
            relation="=",
            copied=False,
            usable=True,
            duplicate=False,
            agrees=True,
            ppb_source="x",
            peak_source="y",
        )
        t.loc[1, "full"] = "stereoisomer"
        t.loc[2, "usable"] = False
        t.loc[3, "free_uM"] = 0.006
        out, _ = exposures(t, x, x[["key"]].assign(fraction=1))
        self.assertEqual(out.matched_peak.tolist(), [True, False, False, True, False])
        self.assertEqual(out.nominal_over_total.iloc[0], 10)
        self.assertAlmostEqual(out.nominal_over_free.iloc[0], 100 / 3)
        self.assertTrue(out.nominal_over_free.iloc[[1, 2, 4]].isna().all())
        self.assertEqual(out.nominal_over_higher_free.iloc[3], 20)

    def test_median_log(self):
        y = pd.DataFrame(
            {
                "key": ["x"] * 2,
                "logfu": [-3, -1],
                "row": [1, 2],
                "group": "k",
                "duplicate": True,
                "censoring": False,
                "ppb_source": "s",
            }
        )
        out = group_scores(y)
        self.assertEqual(len(out), 1)
        self.assertEqual(out.logfu.item(), -2)

    def test_boundaries(self):
        d = pd.DataFrame(
            {
                "model": ["trees", "ridge"],
                "test": 100,
                "lower": [0.0, 0.0],
                "within_three": 80,
                "over_ten": 5,
            }
        )
        self.assertEqual(
            qualification(d),
            {"above_baselines": False, "threefold": True, "overestimation": False},
        )
        d.loc[0, "lower"] = 0.01
        d.loc[1, "over_ten"] = 4
        self.assertTrue(all(qualification(d).values()))
