"""Make trial identity, denominators, time and counting mistakes visible."""

import unittest
import xml.etree.ElementTree as et

import display
from compare import collect
from contrast import SKIP, defined_n, observed, scope, side
from intervals import interval, newcombe, welch
from scan import read


class Checks(unittest.TestCase):
    def test_numeric(self):
        self.assertFalse(observed(""))
        self.assertFalse(observed("NaN"))
        self.assertFalse(observed("inf"))
        self.assertTrue(observed("0"))

    def test_arms(self):
        self.assertEqual(defined_n("Week 8 (n= 2 / n=4)", 2), ["2", "4"])
        self.assertEqual(defined_n("n=8, 3, 1", 2), [])
        src = {"a": {"participants": "6", "n_category": "4"}}
        self.assertEqual(side("a", src, 1, "n=3,6", 2), ("6", "4", "check numbers"))
        self.assertEqual(side("a", src, 1, "n=4,6", 2), ("6", "4", "row"))

    def test_switch(self):
        r = {
            "idx": "1",
            "trial": "NCT01965756",
            "role": "first period",
            "ages": "ADULT",
        }
        for v in ["Baseline", "Week 16"]:
            self.assertEqual(scope("alz", r, v, False)[0], SKIP)
        self.assertNotEqual(scope("alz", r, "Week 8", False)[0], SKIP)
        r.update(trial="NCT01699685")
        self.assertEqual(scope("copd", r, "Day 6 at 4 hours", False)[0], SKIP)

    def test_range(self):
        v = welch(2, 1, 10, 2, 1, 10)
        self.assertAlmostEqual(v[1], -0.93956, places=4)
        self.assertAlmostEqual(v[1], -v[2])
        with self.assertRaises(ValueError):
            interval({"estimate": "MEDIAN"})
        with self.assertRaises(ValueError):
            welch(1, 1, 1, 2, 2, 2)
        a = newcombe(1, 78, 3, 78)
        self.assertAlmostEqual(a[1], -9.507076, places=5)
        self.assertAlmostEqual(a[2], -newcombe(3, 78, 1, 78)[1])
        with self.assertRaises(ValueError):
            newcombe(3, 2, 4, 4)

    def test_missing_is_unknown(self):
        _rows, selected = collect()
        self.assertEqual(len(selected), len({(r["key"], r["trial"]) for r in selected}))
        for r in selected:
            for s in ("drug", "control"):
                self.assertTrue(observed(r[s + "_value"]))
                self.assertGreater(float(r[s + "_n"]), 0)
        self.assertEqual(len(read("frozen.csv")), len(read("pairs.csv.gz")))

    def test_coverage(self):
        ids = lambda r, k: set(r[k + "_ids"].split("|")) - {""}
        for k, r in display.MEDS.items():
            for column, tail in [("after", "direct"), ("including_domains", "broader")]:
                self.assertEqual(ids(r, column), ids(r, "before") | ids(r, tail))
                self.assertEqual(int(r[column]), len(ids(r, column)))
                self.assertEqual(
                    ids(r, "added_" + tail), ids(r, tail) - ids(r, "before")
                )
            self.assertEqual(
                k in display.NEW, not ids(r, "before") and bool(ids(r, "direct"))
            )
            self.assertEqual(
                k in display.ITEM, not ids(r, "after") and bool(ids(r, "broader"))
            )

    def test_interpretations(self):
        z = {r["group"]: r for r in read("coverage.csv")}
        for s in ["", " repeat"]:
            for k in ["before", "after", "including_domains"]:
                self.assertEqual(
                    z["Measured substitute" + s][k], z["ParticleGAN" + s][k]
                )
        self.assertIn(display.POINT, et.fromstring(display.svg())[1].text)
        self.assertLess(float(display.FOCUS["low95"]), 0)
        self.assertGreater(float(display.FOCUS["high95"]), 0)
        for r in read("studies.csv"):
            if r["first_for_medicine"] == "1":
                self.assertEqual(r["target"], "False", r["trial"])


if __name__ == "__main__":
    unittest.main()
