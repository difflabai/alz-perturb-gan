"""Regression checks using analytical counts, exhaustive examples and saved data."""

import itertools
import math
import unittest
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import pandas as pd

import cost_chart
import coverage_plan
from confirm import contrast
from fit import GENERATED, MEASURED, PRIMARY, REPAIR, SLOTS, replace
from judge import methods
from plates import project_pair
from sampling import HIGH, KEY, STUDY, cuts, data, minimum, passes, read, verify


class EqualRepeats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = read("levels.csv.gz")
        cls.p = read("plates.csv.gz")
        cls.plans = read("testing.csv")
        cls.common = cls.z[cls.z.common]

    def test_exact_pairs(self):
        for n in range(2, 9):
            for k in range(n + 1):
                v = np.r_[np.arange(k) + 1, -np.arange(n - k)]
                self.assertAlmostEqual(
                    minimum(v),
                    np.mean([min(pair) for pair in itertools.combinations(v, 2)]),
                )
                for m in range(1, n + 1):
                    self.assertAlmostEqual(
                        passes(k, n, m),
                        np.mean(
                            [
                                int(min(pair) > 0)
                                for pair in itertools.combinations(v, m)
                            ]
                        ),
                    )
        self.assertTrue(np.isnan(passes(1, 1)))
        with self.assertRaises(ValueError):
            minimum([0.1])
        with self.assertRaises(ValueError):
            passes(3, 2)

    def test_project_weights(self):
        # The project with 100 entries must have the same influence as each singleton.
        g = np.array([0] * 100 + [1, 2])
        x = np.array([1] * 100 + [2, -2])
        stats = project_pair(x, g, 0)
        self.assertAlmostEqual(stats["project_pair"], 1 / 3)
        self.assertAlmostEqual(stats["project_low"], -1)
        self.assertAlmostEqual(stats["project_hit"], 2 / 3)
        self.assertAlmostEqual(stats["project_sign"], 1 / 3)
        self.assertTrue(
            math.isnan(project_pair(x, np.zeros(len(g)), 0)["project_pair"])
        )

    def test_ids(self):
        self.assertFalse(self.p.duplicated([*KEY, "rna_plate"]).any())
        self.assertFalse(self.z.duplicated(KEY).any())
        self.assertFalse(self.p.project.isna().any())
        self.assertTrue(self.p.groupby("rna_plate").project.nunique().eq(1).all())
        self.assertFalse(self.z.gap.eq("material").any())
        self.assertTrue(self.z.two.isna().equals(self.z.n.lt(2)))
        self.assertTrue(self.z.project_pair.isna().equals(self.z.projects.lt(2)))
        self.assertTrue(self.z.adj_two.isna().equals(self.z.controls.lt(2)))

    def test_all_pairs(self):
        pairs = read("plate_pairs.csv.gz")
        self.assertEqual(len(pairs), sum(math.comb(n, 2) for n in self.z.n))
        self.assertFalse(pairs.duplicated([*KEY, "left", "right"]).any())
        self.assertTrue(pairs.left.ne(pairs.right).all())
        stats = self.z[self.z["repeat"]].set_index(KEY).sort_index()
        for f, k in [("direct", ""), ("separate", "pg_")]:
            g = pairs.groupby(KEY)
            np.testing.assert_allclose(g[f + "_both"].mean(), stats[k + "two"])
            np.testing.assert_allclose(g[f].mean(), stats[k + "mixture_mean"])
        self.assertTrue((self.z.one[self.z.n.ge(2)] >= self.z.two.dropna()).all())

    def test_third_plate(self):
        t = read("third_plate.csv.gz").set_index(KEY).sort_index()
        subset = self.z[self.z.n.ge(3)].set_index(KEY).sort_index()
        self.assertTrue(subset.index.equals(t.index))
        np.testing.assert_allclose(t.both_then, subset.three)
        np.testing.assert_allclose(t.single_then, subset.two)
        np.testing.assert_allclose(t.mix, t.mix_one + t.mix_neither + t.mix_both)
        np.testing.assert_allclose(
            t.mix_then, t.mix_one_then + t.mix_neither_then + t.mix_both_then
        )
        e = t[t.n.eq(3)].iloc[0]
        plates = self.p.set_index(KEY).sort_index().loc[e.name]
        pairs = read("plate_pairs.csv.gz").set_index(KEY).sort_index().loc[e.name]
        cut = cuts()["direct"]
        px = 0
        for r in pairs.itertuples():
            single = plates[~plates.rna_plate.isin([r.left, r.right])]
            self.assertEqual(len(single), 1)
            px += int(r.direct > cut and single.direct.iloc[0] > cut)
        self.assertAlmostEqual(e.mix_then, px / 3)

    def test_confirmation(self):
        t = pd.DataFrame(
            {
                "key": ["a", "a", "b"],
                "family": [1, 1, 2],
                "one": [1, 1, 1],
                "two": [1, 1, 0],
            }
        )
        values = contrast(t, ["one", "two"])
        self.assertAlmostEqual(values["rate"], 0.5)
        self.assertEqual(values["valid"], 5000)
        self.assertTrue(
            np.isnan(contrast(t.assign(one=0, two=0), ["one", "two"])["rate"])
        )
        main = (
            read("confirmation.csv")
            .query('scope=="common" and rule=="one then another"')
            .iloc[0]
        )
        self.assertAlmostEqual(main.rate, self.common.two.sum() / self.common.one.sum())
        self.assertLessEqual(int(main.drugs_repeated), int(main.drugs_with_hit))

    def test_coverage(self):
        g = self.plans
        self.assertEqual(len(g), len(read("../parent_levels/current.csv")))
        self.assertTrue(g.key.is_unique)
        self.assertEqual(
            set(g[g.on_agenda.eq(1)].key), set(read("../what_changes/agenda.csv").key)
        )
        for r in g.itertuples():
            if r.coverage in ["Check drug identity", "Verify exposure"]:
                self.assertTrue(pd.isna(r.additional_plate_readings))
                continue
            self.assertGreater(r.estimate_uM, 0)
            self.assertEqual(2 - r.selected, r.new_levels)
            self.assertEqual(
                2 * r.new_levels + r.extra_at_existing, r.additional_plate_readings
            )
            if r.selected:
                self.assertLessEqual(r.high_uM, r.estimate_uM)
                if r.selected == 2:
                    self.assertLessEqual(r.low_uM, r.high_uM / 2)
                    self.assertLessEqual(r.common_plates, min(r.high_n, r.low_n))
                    self.assertLessEqual(
                        r.common_hit, min(r.high_positive, r.low_positive)
                    )
        self.assertEqual(g.two_supported.sum(), 0)
        self.assertEqual(len(g[g.incomplete.eq(1) & g.two_repeated.eq(1)]), 0)

    def test_plate_cost(self):
        raw = pd.DataFrame(
            {"within": [True] * 4, "pert_dose": [3, 1.6, 0.7, 0.4], "n": [1, 7, 1, 4]}
        )
        picked = coverage_plan.choose(raw)
        self.assertEqual([v.pert_dose for v in picked], [3, 0.7])
        self.assertEqual(coverage_plan.needs(picked, True, True)[1:], (0, 2, 2))
        self.assertEqual(coverage_plan.needs([], True, True)[1:], (2, 0, 4))
        self.assertIsNone(coverage_plan.needs([], True, False)[-1])

    def test_training(self):
        verify("PICKS.sha256")
        tr, te, methods = data()
        self.assertEqual(len(methods), 33)
        self.assertFalse(set(tr.family) & set(te.family))
        self.assertFalse(set(tr.key) & set(te.key))
        self.assertTrue(tr.groupby("family").fold.nunique().eq(1).all())
        self.assertEqual(len(SLOTS), 16)
        self.assertEqual(set(te.key), set(self.common.key))
        self.assertNotIn("target", te)
        sample = np.arange(16).reshape(1, -1)
        x = replace(sample)
        np.testing.assert_equal(x[:, GENERATED], sample[:, MEASURED])
        self.assertEqual((x != sample).sum(), 3)

    def test_historical(self):
        t = read("../shared_tests/tests.csv")
        t = t[t.scope.eq(HIGH)].set_index("key").sort_index()
        old = self.common.set_index("key").sort_index()
        self.assertTrue(old.index.equals(t.index))
        np.testing.assert_equal(
            old.split_hit.astype(int).to_numpy(), t["pass"].to_numpy()
        )
        np.testing.assert_equal(old.n.to_numpy(), t.plates_high.to_numpy())

    def test_evaluation(self):
        scores = methods()
        recorded = read("methods.csv").query('panel=="common"')
        raw = read("choices.csv.gz").query('panel=="common"')
        self.assertEqual(len(scores.columns) - 3, len(recorded))
        self.assertEqual(len(raw), 10 * len(recorded))
        for r in recorded.itertuples():
            items = raw[raw.method.eq(r.method)]
            self.assertEqual(items.key.nunique(), 10)
            self.assertAlmostEqual(r.mean, items.low.mean())
            self.assertAlmostEqual(r.expected_hits, items.two.sum())
            self.assertEqual(r.paired_growth + r.warnings + r.unknown, r.hits_any)
        self.assertEqual(int(read("decisions.csv").advance.sum()), 0)
        f = read("precision.csv")
        self.assertIn(PRIMARY, scores)
        self.assertEqual(REPAIR + " repeat" in scores, STUDY == "copd")
        self.assertEqual(PRIMARY + " repeat" in scores, STUDY != "copd")
        if STUDY == "copd":
            self.assertEqual(f.step.tolist(), [12])
            self.assertTrue(f.recomputed_min.gt(0).all())
            self.assertEqual(len(read("earlier_check.csv")), 4)
        else:
            self.assertTrue(f.empty)

    def test_display(self):
        seen = Counter(cost_chart.PART.values())
        self.assertEqual(sum(seen.values()), self.plans.incomplete.sum())
        known = read("medicines.csv")
        self.assertTrue(known["Drug ID"].is_unique)
        self.assertEqual(len(known), len(self.plans))
        self.assertEqual(
            cost_chart.NEED, self.plans.query("incomplete==1 and new_levels>0").shape[0]
        )
        self.assertIn(
            cost_chart.alt(), "".join(ET.fromstring(cost_chart.chart()).itertext())
        )
        body = cost_chart.section("https://github.com/difflabai")
        for group, n in seen.items():
            self.assertGreater(n, 0)
            self.assertIn("#cost" + group, body)
        for k in cost_chart.MISSING:
            self.assertIn("#repeat-cost", cost_chart.note(k))


if __name__ == "__main__":
    unittest.main()
