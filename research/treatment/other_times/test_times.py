"""Check the unit of observation, time separation, exposure and locked choices."""

import unittest
import xml.etree.ElementTree as etree

import numpy as np
import pandas as pd

import time_chart as display
from combination import PRIMARY, SLOTS, available, build, transform
from compare import joined, resample, verify
from exposure import choose, flags
from local_data import BY_TIME, KEY, STUDY, cuts, early, later, read
from transfer import attach, models


class TestTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.early = early()
        cls.match = read("matched.csv.gz")
        cls.drugs = read("limits.csv.gz")
        cls.main = cls.drugs[cls.drugs.basis.eq("original")]
        cls.known = read("in_range.csv").query('basis=="original"')

    def test_roster(self):
        t = read("wells.csv.gz")
        selected = t[t.qc_pass.eq(1)]
        self.assertTrue(selected.sample_id.is_unique)
        self.assertEqual(len(selected), self.early.detections.sum())
        self.assertTrue(self.early.pert_time.ne(24).all())
        self.assertTrue(
            (self.early.pert_dose.gt(0) & self.early.pert_dose.le(10)).all()
        )
        self.assertFalse(
            set(selected.sample_id) & set(read("solvents.csv.gz").sample_id)
        )
        self.assertEqual(
            len(selected.drop_duplicates([*BY_TIME, "rna_plate", "rna_well"])),
            self.early.wells.sum(),
        )

    def test_plate_split(self):
        p = read("plates.csv.gz")
        self.assertFalse(p.duplicated([*BY_TIME, "rna_plate"]).any())
        counts = (
            p.sort_values(["rank", "rna_plate"])
            .groupby(BY_TIME)
            .agg(
                first=("direct", "first"),
                first_pg=("separate", "first"),
                minimum=("direct", "min"),
                plates=("rna_plate", "size"),
                controls=("controls", "min"),
            )
        )
        e = self.early.set_index(BY_TIME).loc[counts.index]
        np.testing.assert_allclose(
            counts.iloc[:, :3], e[["first", "first_pg", "min_direct"]], atol=1e-12
        )
        self.assertTrue(counts.plates.equals(e.plates))
        self.assertTrue(e.plates.eq(1).equals(e.later_direct.isna()))
        self.assertTrue(counts.controls.lt(4).equals(e.adjusted_direct.isna()))
        self.assertTrue(counts.controls.lt(4).equals(e.min_adjusted_pg.isna()))

    def test_match(self):
        y = later()
        expected = (
            self.early.merge(y, on=KEY, validate="m:1", suffixes=("_first", "_second"))
            .set_index(BY_TIME)
            .sort_index()
        )
        saved = self.match.set_index(BY_TIME).sort_index()
        self.assertTrue(saved.index.equals(expected.index))
        np.testing.assert_equal(
            saved.h24_direct.to_numpy(), expected.direct_second.to_numpy()
        )
        np.testing.assert_equal(
            saved.direct.to_numpy(), expected.direct_first.to_numpy()
        )

    def test_no_fill(self):
        t = flags(self.early)
        self.assertFalse(t.loc[t.plates.eq(1), "repeat_both"].any())
        self.assertTrue(t.d_every.isna().equals(t.plates.eq(1)))
        self.assertTrue(t.d_adjusted.isna().equals(t.min_controls.lt(4)))
        self.assertTrue(t.d.eq(t.direct > cuts()["direct"]).all())
        self.assertTrue(t.p.eq(t.separate > cuts()["separate"]).all())

    def test_selection(self):
        t = pd.DataFrame({"pert_dose": [0.1, 1, 3, 1.6, 0.5]})
        self.assertEqual(choose(t, 3)[1].pert_dose.tolist(), [3, 1])
        self.assertEqual(choose(t, 1)[1].pert_dose.tolist(), [1, 0.5])
        self.assertEqual(choose(t, 0.49)[1].pert_dose.tolist(), [0.1])
        self.assertTrue(choose(t, np.nan)[1].empty)
        self.assertTrue(choose(t, 0)[1].empty)

    def test_exposure(self):
        x = self.drugs
        self.assertTrue((x.loc[x.levels.gt(0), "limit"] > 0).all())
        self.assertTrue(x.high.isna().equals(x.levels.eq(0)))
        self.assertTrue(x.low.notna().equals(x.pair.eq(1)))
        self.assertTrue(x[x.pair.eq(1)].eval("high >= 2*low and high<=limit").all())
        self.assertEqual(int(self.main.levels.sum()), len(self.known))
        self.assertEqual(len(self.known), len(read("medicines.csv")))
        self.assertEqual(
            len(self.main),
            len(read("../parent_levels/current.csv")) * self.early.pert_time.nunique(),
        )
        self.assertFalse(self.main.duplicated(["key", "hours"]).any())
        all_hits = self.known[self.known.d | self.known.p]
        expected = {
            "copd": {"modafinil", "gefitinib"},
            "osteo": {"edaravone"},
            "alz": {"caffeine"},
        }
        self.assertEqual(set(all_hits.name), expected[STUDY])
        self.assertEqual(x.pair_d.sum() + x.pair_p.sum(), 0)

    def test_transfer(self):
        train, test = attach()
        self.assertFalse(set(train.family) & set(test.family))
        t = read("transfer.csv")
        for r in t.itertuples():
            self.assertEqual(r.early_found + r.early_false, r.early_yes)
            self.assertEqual(r.early_found + r.early_missed, r.later)
            self.assertLessEqual(r.both_times, r.early_found)
            self.assertLessEqual(r.repeat_both_times, r.both_times)
            if r.train_drugs < 24 and hasattr(r, "slope"):
                self.assertTrue(pd.isna(r.slope))
            if r.scope == "within estimate":
                self.assertEqual(
                    r.levels,
                    len(
                        self.known[
                            (self.known.pert_time == r.hours) & self.known.matched
                        ]
                    ),
                )

    def test_calibration(self):
        train = pd.DataFrame(
            {
                "key": list(range(24)) + [0] * 12,
                "direct": list(range(24)) + [0] * 12,
                "h24_direct": [2 * i + 1 for i in range(24)] + [1] * 12,
            }
        )
        test = pd.DataFrame({"direct": [5, 10], "separate": [1, 2]})
        p, f = models(train, test)
        self.assertAlmostEqual(p["average"], 24)
        np.testing.assert_allclose(f["calibrated"], [11, 21])
        self.assertNotIn("calibrated", models(train.head(23), test)[1])
        self.assertNotIn("constant", models(train.iloc[:0], test)[1])

    def test_features(self):
        x = np.array([[1, 3, np.nan], [2, 3, np.nan], [3, 3, np.nan]])
        z, means, sd = transform(x, np.array([[np.nan, 3, 2]]))
        np.testing.assert_allclose(means, [2, 3, 0])
        np.testing.assert_allclose(sd, [np.sqrt(2 / 3), 1, 1])
        np.testing.assert_allclose(z, [[0, 0, np.tanh(2)]])
        tr, te, fixed = build()
        self.assertEqual(len(SLOTS), 16)
        self.assertTrue(set(tr.family).isdisjoint(te.family))
        self.assertEqual(len(fixed), 33)
        self.assertNotIn("target", te)
        self.assertEqual(available(tr), STUDY != "osteo")

    def test_budget(self):
        verify()
        scores, seen = joined()
        results, top, omitted = resample(scores, seen.direct.to_numpy(), draws=40)
        for method, index in top.items():
            self.assertEqual(len(set(index)), 10)
            self.assertEqual(len(results[method]) + omitted, 41)
        self.assertEqual(PRIMARY in top, STUDY == "alz")
        self.assertEqual(PRIMARY + " repeat" in top, STUDY != "osteo")
        self.assertFalse(read("decision.csv").advance.any())
        self.assertEqual(len(scores), len(seen))
        self.assertFalse(read("methods.csv").repeated_clear.any())

    def test_all_draws_same_family(self):
        n = 15
        panels = pd.DataFrame(
            {"key": range(n), "name": range(n), "family": [1] * n, "direct": range(n)}
        )
        scored, top, missing = resample(panels, np.arange(n, dtype=float), draws=500)
        self.assertEqual(missing, 0)
        self.assertEqual(len(top["direct"]), 10)
        self.assertTrue((scored["direct"] == 9.5).all())

    def test_display(self):
        six = self.match[self.match.panel.eq("listed") & self.match.pert_time.eq(6)]
        self.assertEqual(len(six), display.TOTAL)
        self.assertEqual(int((six.d & six.h24_d).sum()), display.BOTH)
        self.assertEqual(int((six.d & ~six.h24_d).sum()), display.FIRST)
        self.assertEqual(int((~six.d & six.h24_d).sum()), display.LAST)
        self.assertEqual(display.NONE, int((~six.d & ~six.h24_d).sum()))
        self.assertEqual(set(self.known.key), set(display.LEVELS))
        self.assertTrue(display.HITS <= set(display.SPECIAL))
        self.assertIn(
            display.alt(), "".join(etree.fromstring(display.chart()).itertext())
        )
        for key in display.LEVELS:
            self.assertIn("#time-check", display.note(key))


if __name__ == "__main__":
    unittest.main()
