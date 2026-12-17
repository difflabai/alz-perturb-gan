"""Independent checks of membership, pairs, comparisons and reporting."""

import itertools
import unittest

import numpy as np
import pandas as pd

from compare import MMP, PRIMARY
from display import BLOOD, HIT, LOCAL, WARN
from evaluate import orders
from inventory import evidence, selections
from panels import STUDY, assigned, read, verify


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify()
        cls.t = read("observations.csv.gz")
        cls.x = cls.t[cls.t.panel.eq(PRIMARY)]
        cls.m = cls.t[cls.t.panel.eq(MMP)]

    def test_membership(self):
        self.assertEqual(set(read("medicines.csv").key), set(assigned().key))
        self.assertEqual(set(self.x.key), LOCAL)
        self.assertEqual(set(self.m.loc[self.m.positive, "key"]) & WARN, WARN)
        self.assertFalse(self.t.duplicated(["panel", "key", "spid", "level"]).any())
        self.assertTrue(self.t.minimum.gt(0).all())
        self.assertTrue(self.t.repeats.ge(1).all())
        self.assertEqual(read("raw.csv").wells.sum(), 394620)

    def test_boundaries(self):
        t = self.m
        ready = (t["first"] <= -30) & (t.second >= -20)
        self.assertTrue(ready.eq(t.positive).all())
        self.assertTrue((ready & t.third.le(-15)).eq(t.support).all())
        self.assertTrue(t.level.eq(t.companion).all())
        self.assertFalse(t.raw.any())
        self.assertFalse(read("controls.csv").set_index("aeid").loc[796, "use"])
        self.assertTrue(t.verified.all())
        self.assertFalse(self.x.support.any())

    def test_no_invented_pairs(self):
        # Count from actual combinations of two observed levels, within each sample.
        s = read("samples.csv.gz")
        for (panel, scope), x in s.groupby(["panel", "scope"]):
            if scope not in ["all", "floor"]:
                continue
            rows = self.t[self.t.panel.eq(panel)]
            if scope == "floor":
                rows = rows[rows.maximum <= rows.floor]
            result = set()
            cases = set()
            seen = set()
            for (k, i), v in rows.groupby(["key", "spid"]):
                values = v[["level", "companion", "positive"]].to_numpy().tolist()
                for (a, b, u), (c, d, w) in itertools.combinations(values, 2):
                    if c < 2 * a or d < 2 * b:
                        continue
                    cases.add((k, i))
                    if u and w:
                        result.add((k, i))
                if len(values) >= 2:
                    seen.add(k)
            for subset, ref in [(x[x.pair], cases), (x[x.positive], result)]:
                self.assertEqual(set(zip(subset.key, subset.spid)), ref)
            if panel == MMP and scope == "floor":
                self.assertEqual({k for k, i in cases}, BLOOD)
                self.assertFalse(result)
            if panel == MMP and scope == "all":
                self.assertEqual({k for k, i in result}, WARN)
            self.assertTrue({k for k, i in cases} <= seen)

    def test_rules(self):
        v = self.x
        if STUDY == "copd":
            a = v["first"].le(70) & v.second.le(70)
            self.assertEqual(set(v[a].key), HIT)
            self.assertTrue(v[a].third.lt(80).all())
            self.assertEqual(len(v[a]), 16)
            self.assertEqual(v[v.fourth.notna()].key.nunique(), 4)
        elif STUDY == "osteo":
            a = v["first"].ge(30)
            self.assertEqual(set(v[a].key), HIT)
            self.assertEqual(set(v[a].name), {"tamoxifen", "dronedarone"})
            self.assertLess(v[a].second.max(), -95)
        else:
            self.assertFalse(v.duplicated(["key", "spid", "companion"]).any())
            self.assertTrue(v.maximum.le(1.25 * v.minimum).all())
            a = v[v["first"].le(-30) & v.second.le(-30)]
            self.assertEqual(len(a), 4)
            self.assertEqual(set(a[a.duplicated(["key", "spid"])].key), HIT)
            self.assertTrue(a.third.gt(-30).all())
            self.assertFalse(a.maximum.le(a.floor).any())
            self.assertEqual(a.maximum.le(a.ceiling).sum(), 1)

    def test_response_independent(self):
        x = self.t[self.t.panel.isin([MMP, PRIMARY])]
        a = selections(x)
        y = x.sample(frac=1, random_state=3).copy()
        for k in [
            "first",
            "second",
            "third",
            "positive",
            "support",
            "flag",
            "conflict",
        ]:
            y[k] = 0
        b = selections(y)
        cols = ["key", "panel", "spid", "level_high", "level_low", "chosen"]
        pd.testing.assert_frame_equal(a[cols], b[cols])
        self.assertFalse(a[a.chosen].duplicated(["panel", "key"]).any())

    def test_gaps(self):
        x = pd.concat([self.m.head(1)] * 4, ignore_index=True)
        x["level"] = x["companion"] = [1.0, 2.0, 4.0, 8.0]
        x["positive"] = [True, False, True, False]
        y = evidence(x).iloc[0]
        self.assertTrue(y.positive)
        self.assertFalse(y.unbroken or y.adjacent or y.nearest)
        x["spid"] = ["s1", "s1", "s2", "s2"]
        self.assertFalse(evidence(x).positive.any())

    def test_ranking(self):
        t = read("rankings.csv")
        self.assertEqual(len(orders()), 33)
        self.assertTrue(t.loc[t["mode"].eq("fixed")].chosen.eq(10).all())
        x = t[t["mode"].eq("matched")]
        self.assertTrue(x.chosen.eq(np.where(x.eligible.ge(20), 10, 0)).all())
        self.assertTrue(x.tested.eq(x.chosen).all())
        self.assertEqual(len(x), 330)
        self.assertEqual(x[x.panel.eq(MMP) & x.scope.eq("floor")].both.sum(), 0)

    def test_time(self):
        x = read("time_summary.csv")
        alltests = x[x.scope.eq("all")]
        self.assertEqual(alltests.matched.tolist(), [659, 659, 623, 273, 0])
        self.assertEqual(alltests.warnings.tolist(), [1, 1, 1, 0, 0])
        p = read("time_plans.csv")
        self.assertEqual(len(p), {"copd": 30, "osteo": 0, "alz": 35}[STUDY])
        y = read("positive_windows.csv")
        y = y[y.version.eq("all") & y.warning]
        self.assertEqual(
            y.name.to_list(), ["thioguanine", "thioguanine", "azacitidine"]
        )
        s = read("shared_lines.csv")
        g = s[s.version.eq("all") & s.shared].groupby("name")
        self.assertEqual(g.size().tolist(), [5, 5])
        self.assertEqual(g.shared_old.first().lt(-20).tolist(), [False, True])
        self.assertEqual(g.shared_long.first().lt(-20).tolist(), [True, False])

    def test_plans(self):
        q = read("proposals.csv")
        t = q[q.matched]
        self.assertTrue(t.paired_high.le(t.limit).all())
        self.assertTrue(t.paired_high.ge(2 * t.paired_low).all())
        self.assertTrue(t.worst.le(t.tolerance).all())
        self.assertFalse(t.either.eq(True).any())
        self.assertFalse(t.ATP_low_signal.eq(True).any())
        self.assertFalse(t.any_sample.eq(True).any())


if __name__ == "__main__":
    unittest.main()
