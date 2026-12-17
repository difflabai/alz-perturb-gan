"""Recheck dose mapping, shared controls, complete groups and intervals."""

import csv

# Local scripts can have the same name in earlier searches.
import importlib.util
import unittest
from decimal import Decimal
from itertools import groupby
from pathlib import Path

import contrast
from assign import mg

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("multi_chart", HERE / "display.py")
chart = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chart)


def saved(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Checks(unittest.TestCase):
    def test_mass(self):
        for label in [
            "0.1 mg",
            "100 mcg",
            "100 μg",
            "100 µg",
            "100 micrograms",
            "0.0001g",
        ]:
            self.assertEqual(mg(label), Decimal("0.1"))
        for label in [
            "0mg",
            "5%",
            "2 mg/kg",
            "1mg + B",
            "2 mg to 4 mg",
            "1-2 mg",
            "2.0 ± 1 mg",
            "100mg/5mg",
            "up to 8mg",
            "5mg or 10mg",
        ]:
            self.assertIsNone(mg(label))

    def test_intervals(self):
        d, lo, hi = contrast.interval(9, 25, 3, 25, 3)
        self.assertAlmostEqual(d, 0.24)
        self.assertAlmostEqual(lo, -0.052, places=3)
        self.assertAlmostEqual(hi, 0.490, places=3)
        for n in [1, 2, 3, 6]:
            rev = contrast.interval(3, 25, 9, 25, n)
            self.assertEqual(
                contrast.interval(9, 25, 3, 25, n), (-rev[0], -rev[2], -rev[1])
            )
        with self.assertRaises(ValueError):
            contrast.interval(0, 0, 1, 2, 2)

    def test_problem(self):
        a = saved("arms.csv")
        a = [r for r in a if r["trial"] == a[0]["trial"]]
        b = [
            r
            for r in saved("counts.csv")
            if r["trial"] == a[0]["trial"] and r["endpoint"] == "serious total"
        ]
        b[1]["affected"] = ""
        results = list(contrast.contrasts(a, b))
        self.assertTrue(all(t["difference_pp"] == "" for t in results))
        with self.assertRaises(ValueError):
            list(contrast.contrasts(a, b[::-1]))
        a[2]["mg"] = a[1]["mg"]
        with self.assertRaises(ValueError):
            list(contrast.contrasts(a, b))

    def test_unique(self):
        data = saved("results.csv")
        for key, xs in groupby(
            data, key=lambda v: (v["trial"], v["endpoint"], v["index"])
        ):
            rows = list(xs)
            ids = {r["second_group"] for r in rows if r["comparison"] == "vs placebo"}
            self.assertEqual(len(ids), 1)
            (dose,) = [r for r in rows if r["comparison"] == "high vs low"]
            self.assertEqual(int(dose["planned_tests"]), len(rows))
            self.assertTrue(float(dose["first_mg"]) > float(dose["second_mg"]) > 0)
            self.assertNotIn(dose["first_group"], ids)
            self.assertNotIn(dose["second_group"], ids)
            if dose["status"] == "compared":
                for r in rows:
                    self.assertLessEqual(
                        float(r["simultaneous_lower"]), float(r["lower"])
                    )
                    self.assertLessEqual(
                        float(r["upper"]), float(r["simultaneous_upper"])
                    )

    def test_people(self):
        if not (HERE / "parkinson_events.csv").is_file():
            return
        report = saved("parkinson_events.csv")
        arm = [t for t in saved("arms.csv") if t["trial"] == "NCT02954978"]
        raw = [
            r
            for r in saved("counts.csv")
            if r["trial"] == "NCT02954978" and r["endpoint"] == "serious total"
        ]
        self.assertEqual(
            [
                sum(int(y["events"]) for y in report if y["group"] == r["group"])
                for r in arm
            ],
            [4, 6, 12],
        )
        self.assertEqual([int(r["affected"]) for r in raw], [3, 5, 9])

    def test_replay(self):
        contrast.replay(None, True)
        self.assertIn("<desc", chart.svg())
        for row in saved("coverage.csv"):
            self.assertEqual(
                int(row["prior_terms"]) + int(row["gain_all"]), int(row["all_terms"])
            )
            self.assertEqual(
                int(row["prior_total"]) + int(row["gain_total"]),
                int(row["either_total"]),
            )


if __name__ == "__main__":
    unittest.main()
