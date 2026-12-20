"""Count warnings, not simply any outcome on a short list."""

import unittest

import numpy as np
import pandas as pd

from three_eval import CORE, DELETIONS, PG, cross, decide, evaluate, lab_coverage
from three_read import FLAG


class Decisions(unittest.TestCase):
    def test_count_coverage_keeps_zero_and_excludes_missing(self):
        t = pd.DataFrame(
            {
                "image": [True, False, False],
                "rna": [True, False, True],
                "low": [0.0, np.nan, 0.2],
                "high": [1.1, 0, 1.9],
            }
        )
        self.assertEqual(lab_coverage(t), {"image": 1, "rna": 2, "low": 2, "high": 3})

    def setUp(self):
        n = 48
        keys = [f"k{i:02d}" for i in range(n)]
        order = np.arange(n)
        self.x = pd.DataFrame(
            {
                "key": keys,
                "family": keys,
                "fold": order // 12,
                "hit": order % 12 < 3,
                "level": 3 - order % 12,
                "isolated": order % 12 < 2,
                "warnings": np.where(
                    order % 12 < 2, 1, np.where(order % 12 == 2, 3, 0)
                ),
            }
        )
        self.z = self.x[["key", "fold"]].copy()
        self.z["id"] = keys
        self.z["fraction"] = 1.0
        self.z[PG] = self.x.level
        self.z["constant"] = 1.0
        self.z["reverse"] = -self.x.level
        self.z["copy"] = self.x.level
        rows = []
        for rule in [PG, "constant", "reverse", "copy"]:
            for k, q in self.z.groupby("fold"):
                t = q.sort_values([rule, "key"], ascending=[False, True]).head(5)
                rows.append(
                    t[["key", "fold"]].assign(position=np.arange(1, 6), rule=rule)
                )
        self.top = pd.concat(rows, ignore_index=True)

    def test_count_intervals_and_ties(self):
        u, b = evaluate(self.x, self.z, self.top, "Full", 1.0, 200)
        a = u.set_index("rule")
        self.assertEqual(a.at[PG, "hits"], 12)
        self.assertEqual(a.at[PG, "isolated"], 8)
        self.assertEqual(a.at[PG, "all_three"], 4)
        self.assertEqual(a.at["reverse", "hits"], 0)
        self.assertEqual(a.at["copy", "hits_gain_high"], 0)
        self.assertEqual(a.at["constant", "groups_tied"], 4)
        self.assertEqual(a.at[PG, "overlap"], 20)
        self.assertTrue((b[b.rule.eq("constant")].places == 5).all())
        self.assertEqual(a.at["reverse", "correct"], 0.0)
        self.assertEqual(a.at["constant", "correct"], 0.5)

    def test_repeated_family_not_extra_families(self):
        self.x.loc[0:2, "family"] = "repeat"
        q, _ = evaluate(self.x, self.z, self.top, "Full", 1.0, 140)
        a = q.set_index("rule")
        self.assertEqual(a.at[PG, "hit_families"], 10)
        self.assertEqual(a.at[PG, "hits"], 12)

    def test_crossed_family_and_changed_order_rejected(self):
        self.x.loc[0, "family"] = self.x.at[15, "family"]
        with self.assertRaises(ValueError):
            evaluate(self.x, self.z, self.top, "Full", 1.0, 20)
        with self.assertRaises(ValueError):
            evaluate(self.x, self.z.iloc[::-1], self.top, "Full", 1.0, 20)

    def test_three_tissues_never_count_target_as_predictor(self):
        x = self.x.assign(strict=True, previous_three=False, small_intersection=False)
        for j, flag in enumerate(FLAG.values()):
            x[flag] = np.arange(len(x)) % 3 == j
        v = cross(x)
        s = v[v.subset.eq("Full")]
        self.assertEqual(s.loc[s.others.eq(0), "hits"].sum(), 48)
        self.assertEqual(s.loc[s.others.gt(0), "hits"].sum(), 0)
        self.assertEqual(s.n.sum(), 3 * len(x))

    def test_all_baselines_must_be_beaten(self):
        a = pd.DataFrame({"rule": [PG, *CORE, *DELETIONS]}).assign(
            subset="Full",
            fraction=1.0,
            hits=10,
            correct=0.7,
            additional=2,
            hits_gain_low=1,
            extra_families=0,
            unknown=0,
        )
        self.assertTrue(decide(a)[0]["advance"])
        for k, val in {
            "additional": 1,
            "hits_gain_low": 0,
            "extra_families": -1,
            "unknown": 1,
        }.items():
            v = a.copy()
            v.loc[v.rule.eq(CORE[-1]), k] = val
            self.assertFalse(decide(v)[0]["advance"])


if __name__ == "__main__":
    unittest.main()
