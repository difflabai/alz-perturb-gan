"""Test fixed-list comparisons, reporting and bounds independent of external downloads."""

import unittest
from xml.etree import ElementTree as ET

import everyday_chart as chart
from everyday_sensitivity import missing


class Report(unittest.TestCase):
    def test_missing(self):
        q = missing(8, 3, 10, 10, 20, 20)
        self.assertAlmostEqual(q["assessed_gap"], 50)
        self.assertAlmostEqual(q["none_respond"], 25)
        self.assertAlmostEqual(q["worst"], -25)
        self.assertAlmostEqual(q["best"], 75)
        q = missing(8, 3, 10, 10, 10, 10)
        self.assertEqual(q["worst"], q["best"])
        with self.assertRaises(ValueError):
            missing(3, 1, 2, 3, 4, 5)
        with self.assertRaises(ValueError):
            missing(5, 4, 9, 8, 8, 9)

    def test_disclosure(self):
        _, rows, k = chart.rows()
        self.assertEqual(sum(bool(r[1]) for r in rows), k)
        self.assertEqual(sum(bool(r[2]) for r in rows), k)
        self.assertTrue(rows[0][1] and rows[0][2])
        self.assertEqual(rows[0][3], "pass")
        actual = chart.render()
        ET.fromstring(actual)
        self.assertEqual(chart.DEST.read_text(), actual)
        for name, _, _, v in rows:
            self.assertIn(name, actual)
            self.assertIn(chart.RESULTS[v][0], actual)

    def test_same_missing_outcomes(self):
        pairs = chart.read("paired")
        (v,) = [
            r
            for r in pairs
            if r["panel"] == "structure"
            and r["against"] == chart.CONTROL
            and r["subset"] == "all"
        ]
        self.assertLessEqual(float(v["maximum"]), 0)
        self.assertEqual(float(v["observed"]), 0)
        picks = chart.read("sensitivity")
        for r in picks:
            self.assertLessEqual(int(r["primary_only"]), int(r["nominal"]))
            self.assertLessEqual(int(r["larger_primary"]), int(r["primary_only"]))
            self.assertLessEqual(int(r["registry_only"]), int(r["nominal"]))


if __name__ == "__main__":
    unittest.main()
