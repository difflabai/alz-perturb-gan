"""Boundary and data linkage checks for the paired RNA screen."""

import unittest

import numpy as np
import pandas as pd

from comparison import (
    COLUMNS,
    HERE,
    PROJECTS,
    STUDY,
    calibration,
    decisions,
    read,
    roster,
)
from learn import CONTROL, FINAL, check_lock, fit, top
from score import HIT, REPEAT, assess, evaluate, exceeds


class Checks(unittest.TestCase):
    def test_one_stronger_pattern(self):
        cal = pd.DataFrame({"mean": 0.0, "sd": 1.0, "cut": 0.2}, index=COLUMNS)
        v = pd.DataFrame(0.0, index=range(4), columns=COLUMNS)
        for r in ("first", "rest"):
            v[r + "_direct_" + STUDY] = 0.3
        other = next(s for s in PROJECTS if s != STUDY)
        v.loc[1, "rest_direct_" + other] = 0.4
        v.loc[2, "first_direct_" + other] = 0.3
        v.loc[3, "rest_direct_" + STUDY] = 0.2
        t = decisions(v, cal)
        self.assertEqual(t[HIT].tolist(), [True, False, False, False])
        self.assertEqual(t[REPEAT].tolist(), [True, True, True, False])
        np.testing.assert_allclose(t.direct_margin, [0.1, -0.1, 0, 0], atol=1e-14)
        v.loc[1, "rest_direct_" + other] = np.nan
        with self.assertRaises(ValueError):
            decisions(v, cal)

    def test_levels_and_ties(self):
        np.testing.assert_array_equal(
            exceeds(pd.Series([10.0] * 3), pd.Series([10.0, 9.0, np.nan])),
            ["within", "above", "unknown"],
        )
        np.testing.assert_array_equal(top(np.zeros(14)), np.arange(10))
        with self.assertRaises(ValueError):
            calibration(pd.DataFrame(0, index=range(10), columns=COLUMNS))

    def test_held_keys(self):
        d, h = roster()
        self.assertFalse(set(d.cluster) & set(h.cluster))
        s, v = assess()
        self.assertEqual(len(v), len(h))
        self.assertTrue((v.hit <= v.repeat).all())
        self.assertTrue(v.direct_margin.gt(0).equals(v.hit))
        self.assertEqual(v.all_three.sum(), 46)
        self.assertTrue(v.lower_hit.isna().equals(v.lower_pert_dose.isna()))
        self.assertTrue(v.adjusted_hit.isna().equals(v.fewest_controls.lt(4)))
        self.assertFalse((v.hit & v.blood.eq("within")).any())
        self.assertFalse(
            (
                v.lower_hit.eq(True)
                & v.lower_blood.eq("within")
                & v.lower_growth.eq("clear")
            ).any()
        )
        self.assertTrue(
            v.loc[v.hit & v.lower_hit.eq(True), "lower_growth"].eq("warning").all()
        )
        for suffix in ["", " repeat"]:
            self.assertEqual(
                set(top(s[FINAL + suffix].values)), set(top(s[CONTROL + suffix].values))
            )

    def test_replay(self):
        check_lock()
        fit(check=True, retrain=False)
        evaluate(check=True)
        pairs = read(HERE / "comparisons.csv")
        self.assertEqual(len(pairs), 100)
        self.assertFalse(pairs.loc[pairs.required, "clears"].all())
        self.assertEqual(read(HERE / "picks.csv").method.nunique(), 51)


if __name__ == "__main__":
    unittest.main()
