"""Checks for the exploratory memory comparison. Synthetic fixtures only."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_recall as r
require_local(r)


class RecallTests(unittest.TestCase):
    def test_same_people(self):
        v = pd.DataFrame(
            {
                "complete": [True, True, True, False, True],
                "y": [5, 8, 3, 9, 0],
                "CFDCST3": [7, 7, 9, 9, 1],
                "CFDAPP": [1, 1, 2, 1, 1],
                "CFDAST": [17, 8, 17, 24, np.nan],
                "CFDDPP": [1, 2, 1, 1, 1],
                "CFDDS": [0, 13, 25, 50, np.nan],
            }
        )
        for field, expected in [
            ("delay_minus_third", [-2, 1, -6, np.nan, -1]),
            ("naming", [17, 8, np.nan, np.nan, np.nan]),
            ("coding", [0, np.nan, 25, np.nan, np.nan]),
        ]:
            np.testing.assert_allclose(r.measurements(v, field), expected)
        self.assertRaises(KeyError, r.measurements, v, "fake")

    def test_unavailable_counts_in_the_family(self):
        q = pd.DataFrame(
            {
                "task": ["delay", "learning", *r.ADDED],
                "decision": ["comparable"] * 5 + ["little overlap"],
                "p": [0.0001, 0.002, 0.011, 0.02, 0.009, 0.0002],
            }
        )
        result = r.probabilities(q)
        np.testing.assert_allclose(
            result.holm_four, [np.nan, np.nan, 0.036, 0.04, 0.036, np.nan]
        )
        self.assertRaises(ValueError, r.probabilities, q.iloc[1:])
        q.loc[4, "p"] = np.nan
        self.assertRaises(ValueError, r.probabilities, q)

    def test_range_keeps_supported_refits_only(self):
        rows = [
            {"decision": "comparable", "difference": v, "low": v - 0.3, "high": v + 0.3}
            for v in (1.0, -0.2)
        ]
        rows.append({"decision": "little overlap", "difference": -100})
        self.assertEqual(
            r.range_only(rows, 1),
            {
                "tried": 3,
                "usable": 2,
                "low_estimate": -0.2,
                "high_estimate": 1.0,
                "reversed": 1,
                "covers_zero": 1,
            },
        )
        self.assertIsNone(r.range_only(rows[-1:], -1)["low_estimate"])

    def test_all_questions_preserved(self):
        rows = r.br.frozen()
        main = r.match(rows["background"], r.br.HOME, "main")
        self.assertIsInstance(main.difference, float)
        self.assertIsInstance(main.first_pct, float)
        estimates = r.sensitivities(rows)
        self.assertEqual(len(estimates), 90)
        self.assertTrue(
            estimates.holm_90.isna().equals(estimates.decision.ne("comparable"))
        )
        altered = rows.copy()
        altered["background_checks"] = rows["background_checks"].loc[
            lambda df: (df.survey != r.br.HOME) | (df["check"] != "severe")
        ]
        self.assertRaises(ValueError, r.sensitivities, altered)
        self.assertRaises(ValueError, r.match, rows["background"], r.br.HOME, "unused")

    @unittest.skipUnless(r.LOCK.exists(), "Waiting for recalculation")
    def test_frozen(self):
        q = r.frozen()
        self.assertEqual(len(q["recall_tasks"]), 6)
        self.assertEqual(len(q["recall_sensitivity"]), 90)
        self.assertEqual(len(q["recall_panels"]), 3)
        self.assertEqual(len(q["recall_weights"]), 4 + 3 * 5)
        for table in q.values():
            self.assertFalse(
                set(table)
                & set(
                    r.h.base.KEY
                    + r.ex.CLUSTER
                    + r.n.select.KEYS
                    + ["age", "year", "companions", "combo"]
                )
            )
        for name in ["recall_influence", "recall_panels"]:
            for z in q[name].itertuples():
                self.assertLessEqual(int(z.usable), int(z.tried))
                self.assertLessEqual(int(z.covers_zero), int(z.usable))
                self.assertLessEqual(int(z.reversed), int(z.usable))
