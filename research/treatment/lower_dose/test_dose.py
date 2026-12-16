"""Regression checks for forecasts, held drugs and the chart."""

import math
import unittest
from xml.etree import ElementTree as ET

import numpy as np

import display as ui
import fit
import score
from source_panel import CUT, GENERATED, MEASURED, SLOTS, STUDY, read


class Lower(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock, cls.order, cls.pred, cls.all, _, cls.test = score.inputs()
        cls.train = read("train.csv")
        cls.x = read("inputs.csv")

    def test_lock(self):
        self.assertEqual(len(self.order), 61)
        self.assertEqual(self.pred.shape[1], 28)
        self.assertEqual(len(self.test), {"copd": 229, "osteo": 120, "alz": 27}[STUDY])
        self.assertNotIn("target", self.x)
        self.assertFalse(set(self.x) & {"l_all", "l_first", "l_others", "l_growth"})

    def test_drugs(self):
        for col in ["family", "key", "inchikey"]:
            self.assertTrue(set(self.x[col]).isdisjoint(self.train[col]))
        self.assertEqual(self.train.groupby("family").fold.nunique().max(), 1)

    def test_window(self):
        for a in [self.train, self.test]:
            self.assertTrue(a.key.is_unique)
            self.assertTrue((a.high_plates >= 2).all() and (a.low_plates >= 2).all())
            self.assertTrue(a.low_uM.between(0.8, 1.25).all())

    def test_substitution(self):
        a = self.x[SLOTS].to_numpy()
        b = fit.swapped(a)
        np.testing.assert_equal(a[:, MEASURED], b[:, GENERATED])
        np.testing.assert_equal(a[:, MEASURED], b[:, MEASURED])

    def test_nested(self):
        small = set()
        for p in fit.FRACS:
            a = fit.at_fraction(self.train, p)
            self.assertTrue(small < set(a.family))
            small = set(a.family)
            self.assertTrue(a.equals(self.train[self.train.family.isin(small)]))
        self.assertEqual(len(small), self.train.family.nunique())

    def test_interval(self):
        n = self.train[self.train.fold == 4].family.nunique()
        self.assertEqual(math.ceil(0.9 * (n + 1)), self.lock["rank"])
        np.testing.assert_allclose(
            self.all.high - self.all.low, self.lock["radius"] * 2
        )
        self.assertTrue(self.all.below.eq(self.all.high <= CUT).all())

    def test_small_calibration(self):
        a = self.train
        k = set(a[a.fold == 4].family.iloc[:5])
        q, w = fit.calibration(a[(a.fold != 4) | a.family.isin(k)], self.x)
        self.assertIsNone(w["radius"])
        self.assertTrue(np.isposinf(q.high).all() and np.isneginf(q.low).all())
        self.assertTrue(q.below.eq(0).all())

    def test_resampling(self):
        a = score.family_counts(["p", "p", "q", "r"], n=50)
        np.testing.assert_equal(a[:, 0], a[:, 1])
        np.testing.assert_allclose(a.sum(axis=1), 1)

    def test_new_predictions(self):
        a = read("performance.csv").set_index("method")
        for k in self.pred:
            self.assertAlmostEqual(
                a.loc[k, "mse"], np.mean((self.pred[k] - self.test.l_all) ** 2)
            )
            sub = self.test.set_index("key").loc[self.order[k][:10]]
            self.assertEqual(a.loc[k, "top_ten_repeats"], sub.l_repeat.sum())

    def test_missing(self):
        q = self.all[self.all.projection == 1]
        self.assertTrue(q.l_all.isna().all() and q.fits.eq(1).all())
        self.assertTrue(q.below.eq(1).all() and q.incomplete.all())
        self.assertTrue(q.known.eq(0).all())
        self.assertFalse(set(q.key) & ui.SKIP)

    def test_plate_counts(self):
        t = read("matches.csv")
        self.assertTrue(t.l_repeat.eq((t.l_first > CUT) & (t.l_others > CUT)).all())
        self.assertEqual(len(t), len(ui.CHECKED))
        self.assertEqual(set(t[t.l_repeat == 1].key), ui.REPEAT)
        a = t.iloc[0]
        self.assertNotIn(a.l_first_plate, a.l_other_plates.split("|"))

    def test_earlier(self):
        t = read("overlap.csv")
        self.assertTrue(t.key.is_unique)
        z = t.merge(self.test, on="key", validate="1:1")
        self.assertTrue(z.level.eq(z.low_uM).all())
        self.assertEqual((t.old_over & t.l_repeat.eq(1)).sum(), ui.A["confirmed"])
        self.assertEqual(t.plate_over.sum(), ui.A["now"])

    def test_display(self):
        self.assertEqual(ui.C["skipped"], len(ui.SKIP))
        self.assertEqual(ui.C["repeats"], len(ui.REPEAT))
        self.assertEqual(ui.C["hits"], len(ui.OVER))
        self.assertEqual(ui.C["measured"], len(ui.CHECKED))
        self.assertEqual(ui.A["n"], len(read("overlap.csv")))
        self.assertTrue(ET.fromstring(ui.svg()).tag.endswith("svg"))
        self.assertTrue(all(ui.note(k) for k in ui.CHECKED))

    def test_skip(self):
        r = read("screening.csv")
        h = r[
            (r.group == "all")
            & (r.cutoff == CUT)
            & (r.question == "Upper bound below threshold")
        ].iloc[0]
        self.assertEqual(h.lost_hits, len(ui.SKIP & ui.OVER))
        self.assertEqual(h.lost_repeats, len(ui.SKIP & ui.REPEAT))
        self.assertEqual(h.would_measure, len(ui.CHECKED - ui.SKIP))


if __name__ == "__main__":
    unittest.main()
