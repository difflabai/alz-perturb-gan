"""Historical readout checks, including threshold direction and unresolved slots."""

import json
import unittest

import numpy as np
import pandas as pd

from evaluate import call, evaluate, observed
from inputs import COMPS, PRIME
from roster import HERE, ROUND, D, read


class Tests(unittest.TestCase):
    def test_air(self):
        t = pd.DataFrame({"donor1": [1.96, 2, -3], "donor2a": [4, 2, -1]})
        x = call(t, "copd")
        self.assertEqual(list(x.outcome), ["fail", "pass", "fail"])
        self.assertEqual(list(x.flag), [False, False, True])
        with self.assertRaises(ValueError):
            call(t.assign(donor1=np.nan), "copd")

    def test_tau(self):
        t = pd.DataFrame(
            {"worst_tau": [-2.0, -3.0, -4.0], "worst_viability": [-1.0, -1.0, -1.01]}
        )
        x = call(t, "alz")
        self.assertEqual(list(x.outcome), ["fail", "pass", "fail"])
        self.assertEqual(list(x.flag), [False, False, True])

    def test_mts(self):
        t = pd.DataFrame(
            {
                "alp": [0.7, 0.7, 0.8, np.nan],
                "alp_low": [0.68, 0.69, 0.76, np.nan],
                "alp_high": [0.7, 0.72, 0.83, np.nan],
                "mts0": [0.7, 0.9, 0.5, 0.65],
                "mts14": [1.0, 1.0, 1.0, 0.1],
            }
        )
        x = call(t, "osteo")
        self.assertEqual(list(x.outcome), ["pass", "unknown", "fail", "unknown"])
        self.assertEqual(list(x.flag), [False, False, True, True])

    def test_held(self):
        t = read(HERE / "predictions.csv.gz")
        x = read(HERE / "coverage.csv")
        self.assertEqual(set(t[t.pool == "no RNA required"].key), set(x[x.test].key))
        expected = set(x[x.test & x.near].key)
        for p in ["near", "same drugs"]:
            a = t[(t.fraction == 1) & (t.pool == p)]
            self.assertEqual(set(a.key), expected)
            self.assertEqual(set(a.rule) & {PRIME, *COMPS}, {PRIME, *COMPS})
        self.assertTrue(
            (
                t.groupby(["pool", "fraction", "rule"]).key.nunique()
                == t.groupby(["pool", "fraction", "rule"]).size()
            ).all()
        )
        self.assertEqual(len(json.loads((ROUND / "picks.json").read_text())[PRIME]), 5)

    def test_exposure(self):
        x = observed()
        self.assertTrue(x.loc[~x.usable_listing, "free_peak_min_uM"].isna().all())
        self.assertTrue(x.loc[~x.strict, "earlier"].isna().all())
        if D == "osteo":
            self.assertTrue(x.screen_um.isna().any())

    def test_replay(self):
        evaluate(True)


if __name__ == "__main__":
    unittest.main()
