"""Keep the two screens, family split, lower amount and cell counts separate."""

import json
import sys
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pandas as pd

# The cross-project proposal module adds its own project to sys.path.
# Restore the ALZ discovery path before Python looks for the next test.
with patch.object(sys, "path", list(sys.path)):
    import amyloid_chart as chart
    import amyloid_eval as ev
    import amyloid_fit as af
    import amyloid_later as post
    from amyloid_fit import ROOT, ROUND, a, s


class LinkedScreens(unittest.TestCase):
    def test_boundaries(self):
        t = pd.DataFrame(
            {
                "ab42": [0.8, 0.80001, 0.8, 0.8],
                "ratio": [1.0, 1.0, 1.00001, 1.0],
                "survival": [0.9, 0.9, 0.9, 0.89999],
            }
        )
        self.assertEqual(a.gate(t).tolist(), [True, False, False, False])

    def test_remove_inputs(self):
        x = np.arange(1.0, 129.0).reshape(8, 16)
        for key, cols in af.CUT.items():
            u, v = af.masked(x, x[:2], key)
            ref = x.copy()
            ref[:, cols] = 0.0
            np.testing.assert_array_equal(u, ref)
            np.testing.assert_array_equal(v, ref[:2])
        self.assertTrue((x > 0).all())

    def test_similarity_ties(self):
        sim = np.array([[1.0] * 6, [0.0] * 6])
        names = pd.Series(["Z", "B", "D", "C", "A", "F"])
        labels = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(af.five(sim, names, labels), [0.2, 1.0 / 3.0])

    def test_family_counting(self):
        family = np.array(["a", "a", "b", "c"])
        pick = np.array([[1, 1], [0, 1], [0, 1], [1, 0]], bool)
        hit = np.array([1, 1, 0, 1], bool)
        w = np.array([[2, 1, 0], [0, 0, 3], [1, 1, 1]])
        b = ev.bootstrap(family, w, pick, hit)
        np.testing.assert_array_equal(b, [[2, 4], [3, 0], [2, 2]])

    def test_identity_and_groups(self):
        t = s.table(ROOT / "roster.csv")
        self.assertTrue(t.family.notna().all() and t.key.is_unique)
        self.assertEqual(t.groupby("family").fold.nunique().max(), 1)
        self.assertEqual(t.strict.sum(), 1009)
        origin = a.data(t.key)
        self.assertEqual(list(origin.key), list(t.key))
        self.assertEqual(origin.joint.sum(), 17)
        q, y = ev.retests(t)
        self.assertFalse(y[y.readings.eq(0)].retest_hit.any())
        self.assertTrue(q.loc[q.accepted, "retest_source_row"].is_unique)
        self.assertTrue(
            y[y.retest_hit]
            .readings.eq(t.set_index("key").loc[y.retest_hit, "rows"])
            .all()
        )

    def test_frozen_picks(self):
        t = s.table(ROOT / "roster.csv")
        table = s.table(ROOT / "scores.csv.gz")
        self.assertEqual(len(table), len(t) * 3)
        choices, picks = af.order(table, t)
        self.assertEqual(json.loads((ROUND / "picks.json").read_text()), picks)
        self.assertEqual(len(picks), 43)
        counts = (
            s.table(ROUND / "outcomes.csv")
            .set_index("id", verify_integrity=True)
            .outcome.eq("pass")
        )
        summary = (
            s.table(ROOT / "summary.csv")
            .query("fraction == 1")
            .set_index("rule", verify_integrity=True)
        )
        for r, ids in picks.items():
            self.assertEqual(counts.loc[ids].sum(), summary.at[r, "hits"])
        self.assertTrue(
            choices.groupby(["rule", "fraction", "fold"]).size().eq(5).all()
        )
        with self.assertRaises(ValueError):
            af.order(pd.concat([table, table.iloc[[0]]]), t)

    def test_missing_later_is_unknown(self):
        t = s.table(ROOT / "followup.csv")
        r = t[t.all_early].iloc[:1].copy()
        r["confirmation_repeat_positive"] = False
        self.assertFalse(post.check(r).open.any())
        r[post.CONFIRM] = np.nan
        self.assertTrue(post.check(r).open.all())
        r[post.CONFIRM[0]] = 1.0
        with self.assertRaises(ValueError):
            post.check(r)

    def test_chart(self):
        self.assertEqual(chart.render(), chart.CHART.read_text())
        ElementTree.fromstring(chart.render())


if __name__ == "__main__":
    unittest.main()
