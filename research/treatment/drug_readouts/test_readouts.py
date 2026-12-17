"""Regression tests for equal budgets, whole families and unknown measurements."""

import json
import unittest

import numpy as np
import pandas as pd

from assess import ap, evaluate, targets
from display import svg
from predict import HERE, OLD_METHODS, ROUND, STUDY, order, project, read, unit


class Tests(unittest.TestCase):
    def test_transform(self):
        a = np.arange(880, dtype=float)
        c = pd.DataFrame({"fixed": a})
        x = pd.DataFrame([4 * a + 10, -a])
        x.loc[:, 879] = [np.nan, np.nan]
        c.at[879, "fixed"] = np.nan
        s, n = project(x, c)
        np.testing.assert_allclose(s.fixed, [1, -1], atol=1.0e-13)
        self.assertEqual(n["fixed"], 879)
        for flat in [[1.0, 1.0], [0.0, np.inf]]:
            with self.assertRaises(ValueError):
                unit(flat)

    def test_exposures(self):
        t = pd.DataFrame(
            {
                "id": ["drug@0.5", "drug@5", "two@5"],
                "key": ["a", "a", "b"],
                "anchor": [0.5, 5, 5],
                "seen_z05": [1.96, 1.96, 0.0],
                "seen_z5": [2.0, 2.0, -1.97],
            }
        )
        x = targets(t, "copd")
        self.assertEqual(list(x.slot), [0.0, 1.0, 0.0])
        self.assertEqual(list(x.parent), [1.0, 1.0, 0.0])
        self.assertEqual(list(x.flag), [False, False, True])
        # The lower level wins a tied within-drug prediction. No refill at the higher level.
        t = t.assign(rule="a", score=3.0)
        self.assertEqual(list(order(t).id), ["drug@0.5", "two@5"])
        with self.assertRaises(ValueError):
            order(pd.concat([t, t]))

    def test_unresolved(self):
        t = pd.DataFrame(
            {
                "id": list("ABCD"),
                "key": list("ABCD"),
                "anchor": 1,
                "seen_alp": [0.7, 0.75, 0.7, np.nan],
                "mts_warning": [False, False, False, True],
                "alp_high": [0.7, 0.77, 0.72, np.nan],
                "alp_low": [0.66, 0.73, 0.69, np.nan],
                "n_pass": [2, 0, 1, 0],
                "available": [2, 2, 2, 1],
            }
        )
        for study in ["osteo", "alz"]:
            self.assertEqual(
                targets(t, study).outcome.tolist(),
                ["pass", "fail", "unknown", "unknown"],
            )

    def test_precision(self):
        y = np.array([1, 0, 1], dtype=float)
        w = np.array([[1, 1, 1], [0, 1, 0], [2, 1, 2]])
        np.testing.assert_allclose(ap(y, w), [5 / 6, np.nan, 0.9], equal_nan=True)

    def test_archived(self):
        p = read("lincs/predictions.csv")
        p = p[(p.variant == "main") & (p["rank"] <= 5)]
        locked = json.loads((ROUND / "picks.json").read_text())
        for key, label in OLD_METHODS.items():
            if key == "observed_minimum" and STUDY != "alz":
                continue
            self.assertEqual(set(p[p.rule == key].id), set(locked[label]))
        self.assertIn("<desc", svg())

    def test_replay(self):
        evaluate(True)
        self.assertFalse(
            json.loads((HERE / "decision.json").read_text())["earns_followup"]
        )


if __name__ == "__main__":
    unittest.main()
