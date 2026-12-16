"""Regression cases and independent counts for the EPA measurements."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

import assess
import bridge
import designs
import release
from archive_io import check_lock, read, study
from same_cells import align, assess_pair, blocks, line


class Matching(unittest.TestCase):
    def test_thresholds(self):
        for scale, x in [
            ("log10", np.log10(0.8)),
            ("log2", np.log2(0.8)),
            ("relative", -20),
        ]:
            self.assertAlmostEqual(release.conversion(scale, np.array([x]))[0], 80)
        self.assertEqual(release.conversion("native", np.array([-20]))[0], -20)
        with self.assertRaises(ValueError):
            release.conversion("native", np.array([np.nan]))
        with self.assertRaises(ValueError):
            release.conversion("unverified", np.array([1.0]))

    def test_controls(self):
        rows = pd.DataFrame({"aeid": [10], "use": [True]})
        n = 20

        def signals(k, low, control="Tetra"):
            return pd.DataFrame(
                {
                    "aeid": 10,
                    "spid": ["dmso"] * n + [control] * k,
                    "level": [1] * n + [2] * k,
                    "signal": [0] * n + [low] * k,
                }
            )

        for count, val, ok in [(20, -41, True), (19, -99, False), (20, -40, False)]:
            self.assertEqual(
                release.calibrate(rows, signals(count, val)).keep.item(), ok
            )
        bad = signals(40, -100)
        bad.loc[:19, "signal"] = 11
        self.assertFalse(release.calibrate(rows, bad).keep.item())

    def test_nearest(self):
        self.assertEqual(bridge.nearest([0.5, 2], 1, 2), 0.5)
        self.assertIsNone(bridge.nearest([0.799], 1, 1.25))
        self.assertEqual(bridge.nearest([0.8], 1, 1.25), 0.8)
        self.assertEqual(bridge.highest([1, 2, 3, 4], 3), (3, 1))
        self.assertEqual(bridge.highest([1, 2, 3, 4], 4), (4, 2))
        self.assertEqual(bridge.distinct([1.8, 1.2, 1.0, 0.9], 2, 1, 1.25), (1.8, 0.9))
        row = SimpleNamespace(flag20=False, activity=-20.0, wells=2, samples=1)
        result = bridge.inspect({1.0: row}, 2, 1, 2, 2, 2)
        self.assertEqual(result["match"], "same level twice")
        self.assertFalse(result["separated"])
        self.assertIsNone(bridge.inspect({}, 2, 1, 2, 2, 2)["warning"])

    def test_matching_requires_same_sample_and_endpoint(self):
        sample = {("a", 12, "x"): 2, ("a", 13, "y"): 1, ("a", 21, "z"): 0}
        alt = {("b", 12, "x"): -99, ("a", 22, "z"): -99, ("a", 13, "y"): 1}
        self.assertEqual(len(align(sample, alt)), 1)
        self.assertFalse(blocks({2: sample, 1: alt}, 2, 1, 2, 1.25))
        self.assertFalse(blocks({2: sample, 1: sample}, 2, 1, 1.99, 1.25))
        self.assertEqual(line("PR-UAS-bla-HEK293T"), line("HEK293-PR-A"))
        self.assertNotEqual(line("HepG2"), line("HeLa"))

    def test_match_never_selects_on_signal(self):
        strong = {("a", i, str(i)): -30 for i in range(3)}
        high = {k: 0 for k in strong}
        choice = blocks({1: high, 2: strong, 2.1: high}, 2, 1, 2.5, 1.25)
        result = assess_pair(choice)
        self.assertEqual(result["possible"], 2)
        self.assertEqual(result["at_high"], 2)
        self.assertTrue(result["warning"])
        self.assertEqual(result["low_line_warnings"], 0)
        self.assertNotIn("warning", assess_pair([]))

    def test_no_backfill(self):
        x = read("predictions_100.csv.gz")
        y = assess.anchor(x, read("cohorts.csv"), bridge.roster())
        z = read("panel.csv.gz")
        data = assess.label(y, z[z.version == "all"])
        rank = read("frozen_choices.csv.gz")
        first = rank[
            (rank.study == "joint") & (rank.scope == "all") & (rank.method == assess.PG)
        ].sort_values("rank")
        data.loc[data.key.eq(first.key.iloc[0]), "available"] = False
        score, choices, _ = assess.assess(
            data, [assess.PG], {"endpoint": "flag20"}, True, False
        )
        self.assertEqual((score[0]["top"], score[0]["checked"]), (10, 9))
        self.assertTrue(pd.isna(choices[0]["warning"]))
        self.assertEqual([v["key"] for v in choices[:10]], list(first.key))

    def test_limits(self):
        # An increased estimate can also change the selected readings.
        more = [("study", "a", 3, 5), ("study", "b", 0.6, 1)]
        notes = designs.screen_limits(more, [[4]], 2, 1, 2)
        self.assertFalse(any(x[-1] for x in notes))
        self.assertTrue(designs.screen_limits(more[:1], [[6]], 2, 1, 2)[0][-1])
        self.assertFalse(designs.screen_limits(more[:1], [[6]], 2, 1, 3.01)[0][-1])


class Published(unittest.TestCase):
    def test_integrity(self):
        check_lock()
        t = read("ledger.csv.gz")
        totals = t.groupby("decision").observations.sum()
        self.assertEqual(totals["unknown unit"], 2047)
        self.assertEqual(totals["low mapping confidence"], 16)
        self.assertEqual(totals["use"], 911764)
        self.assertEqual(read("raw_check.csv").linked.item(), 378466)
        self.assertEqual(read("controls.csv").keep.sum(), 41)
        self.assertEqual(read("inventory.csv").total.sum(), 20308673)

    def test_comparison(self):
        q = read("comparisons.csv.gz")
        t = q[q.version == "all"]
        self.assertEqual((len(t), t.key.nunique(), t.family.nunique()), (659, 99, 88))
        self.assertEqual((t.within.sum(), t[t.within].key.nunique()), (324, 76))
        self.assertTrue(t.available.all())
        self.assertEqual(list(t.loc[t.activity.lt(-20), "name"]), ["thioguanine"])
        self.assertFalse(t[t.within].activity.lt(-20).any())
        m = read("methods.csv")
        m = m[(m.study == "joint") & (m.scope == "all")]
        self.assertEqual(len(m), 44)
        self.assertTrue(m.checked.eq(10).all())
        p = read("predictions_100.csv.gz")
        y = p.merge(
            t[["key", "level", "activity"]], on=["key", "level"], validate="1:1"
        )
        for method in [assess.PG, "Curve", "Median", "Stack"]:
            error = (y[method] - y.activity.lt(-20).astype(float)) ** 2
            self.assertAlmostEqual(
                error.groupby(y.key).mean().mean(),
                m.loc[m.method == method, "brier"].item(),
            )

    def test_roster(self):
        data = read("coverage.csv")
        old = read("../parent_levels/current.csv")
        self.assertEqual(
            dict(zip(data.key, data.result)), dict(zip(old.key, old.result))
        )
        self.assertFalse(data[~data.positive].floor_pair.any())
        total, n, matched, strict, moved = {
            "copd": (529, 27, 11, 8, 4),
            "osteo": (329, 12, 3, 2, 2),
            "alz": (193, 25, 11, 9, 2),
        }[study()]
        s = read("next.csv")
        self.assertEqual(
            (
                len(data),
                s.original_high_uM.notna().sum(),
                s.same_test.sum(),
                s.strict.sum(),
                s.changed.eq(True).sum(),
            ),
            (total, n, matched, strict, moved),
        )
        z = s[s.same_test]
        self.assertTrue(
            set(z.key) <= set(data.loc[data.result == "Too little data", "key"])
        )
        self.assertTrue(z.gene_readings_needed.eq(2).all())
        self.assertTrue(
            (z.high_uM >= 2 * z.low_uM).all()
            and (z.matched_high_uM >= 2 * z.matched_low_uM).all()
        )
        for col in ["high_uM", "matched_high_uM"]:
            self.assertTrue((z[col] <= z.design_limit_uM).all())
        self.assertTrue((z.max_ratio <= 1.25).all())
        self.assertTrue(z.common_lines.ge(3).all())
        self.assertTrue(z[z.strict].common_lines.ge(4).all())

    def test_shared(self):
        t = read("three_studies.csv")
        self.assertEqual(
            (len(t), t.key.nunique(), t.strict.sum(), t[t.strict].key.nunique()),
            (25, 20, 19, 15),
        )
        self.assertFalse(t.duplicated(["key", "study"]).any())
        self.assertEqual(
            set(t[t.strict & t.same_levels_in.str.contains("[|]")].name),
            {"mebendazole", "domperidone", "nilutamide", "riluzole"},
        )
        self.assertEqual(set(t[t.tissue_caution.notna()].name), {"methotrexate"})
        if study() == "alz":
            q = read("tissue.csv")
            warnings = q[(q.name == "tretinoin") & q.flag]
            self.assertEqual(sorted(warnings.level), [0.01, 0.03])
            self.assertTrue(warnings.aeid.eq(2792).all())


if __name__ == "__main__":
    unittest.main()
