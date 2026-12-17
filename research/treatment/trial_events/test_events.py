"""Run with python3 -B -m unittest test_events in this directory."""

import math
import unittest

import display
from compare import compare, duration, interval, record, replay
from coverage_check import lookup
from match_arms import HERE, dictionary, norm, rows, screen, select, setup


class Checks(unittest.TestCase):
    def test_interval(self):
        for a, n, b, m, lo, hi in [
            (0, 52, 2, 49, -0.1371303230608007, 0.03405433005405591),
            (6, 108, 15, 112, -0.15940637, 0.00069932),
        ]:
            d, L, U = interval(a, n, b, m)
            self.assertAlmostEqual(L, lo)
            self.assertAlmostEqual(U, hi)
            self.assertTrue(all(math.isfinite(x) for x in (d, L, U)))
            rev = interval(b, m, a, n)
            self.assertEqual((d, L, U), (-rev[0], -rev[2], -rev[1]))
        for t in [(0, 0, 0, 11), (12, 11, 9, 24), (-1, 4, 0, 4)]:
            with self.assertRaises(ValueError):
                interval(*t)
        d, lo, hi = interval(0, 30, 0, 30)
        self.assertEqual(d, 0)
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_duration(self):
        for x in [
            "Baseline to Week 24",
            "baseline through 6 months",
            "1 Year",
            "168 days",
            "24 weeks",
        ]:
            self.assertEqual(duration(x), 1)
        for x in [
            "",
            "up to 48 weeks",
            "Week 24",
            "1 to 3 years",
            "6 months and 3 weeks",
            "3.5 years on average",
        ]:
            self.assertEqual(duration(x), "")
        self.assertEqual(duration("23 weeks"), 0)

    def test_exact_terms(self):
        self.assertNotIn(norm("subcutaneous emphysema"), dictionary("copd"))
        self.assertNotIn(norm("femur fracture"), dictionary("osteo"))
        self.assertNotIn(norm("poor concentration and/or memory"), dictionary("alz"))
        self.assertEqual(dictionary("osteo")[norm("Hip fracture")], "hip")

    def test_group_match(self):
        match = screen.matches(setup()[3])
        r = rows(HERE / "cohort.csv")[0]
        p = {
            "identificationModule": {"nctId": r["trial"]},
            "eligibilityModule": {"stdAges": ["OLDER_ADULT"]},
        }
        a = {
            "eventGroups": [
                {"id": "y", "title": "Placebo"},
                {"id": "x", "title": r["active_label"]},
            ]
        }
        p["armsInterventionsModule"] = {
            "armGroups": [
                {
                    "label": "One",
                    "type": "EXPERIMENTAL",
                    "interventionNames": ["Drug: " + r["drug_name"]],
                },
                {
                    "label": "Two",
                    "type": "PLACEBO_COMPARATOR",
                    "interventionNames": ["Drug: Placebo"],
                },
            ],
            "interventions": [
                {"name": "Placebo", "type": "DRUG", "armGroupLabels": ["Two"]},
                {"name": r["drug_name"], "type": "DRUG", "armGroupLabels": ["One"]},
            ],
        }
        _pre, reason, z = select(p, a, match)
        self.assertEqual(reason, "eligible")
        self.assertEqual((z["active"], z["control"]), ("x", "y"))
        a["eventGroups"][0]["id"] = "x"
        self.assertEqual(select(p, a, match)[1], "event labels")
        a["eventGroups"][0]["id"] = "y"
        a["eventGroups"][1]["title"] += " + another agent"
        self.assertEqual(select(p, a, match)[1], "complex label")
        p["eligibilityModule"]["stdAges"].append("CHILD")
        self.assertEqual(select(p, a, match)[1], "age")

    def test_unknown(self):
        r = rows(HERE / "cohort.csv")[0]
        r.update(enrollment=100, enrollment_type="ACTUAL")
        for x, status in [
            ((0, 50, 0, 50), "compared"),
            (("", 51, 0, 50), "missing number"),
            ((0, 0, 0, 50), "missing group"),
            ((0, 51, 0, 50), "exceeds enrollment"),
            ((51, 50, 1, 50), "invalid count"),
        ]:
            z = compare(r, record(r, "serious total", *x))
            self.assertEqual(z["status"], status)
            self.assertEqual(z["difference_pp"] == "", status != "compared")

    def test_saved(self):
        replay(None, True)
        lookup(True)
        self.assertIn("<desc", display.svg())
        plans = {
            r["key"]
            for r in rows(HERE.parent / "active_parent/plans.csv")
            if r["kept"] == "True"
        }
        current = {r["key"]: r for r in rows(HERE.parent / "parent_levels/current.csv")}
        meds = rows(HERE / "medicines.csv")
        self.assertEqual(plans, {r["key"] for r in meds if r["planned"] == "1"})
        self.assertEqual(set(current), {r["key"] for r in meds})
        for m in meds:
            self.assertEqual(m["lab"], current[m["key"]]["result"])
            self.assertLessEqual(int(m["serious_long_large"]), int(m["serious_timed"]))
            self.assertLessEqual(int(m["serious_timed"]), int(m["serious"]))
            self.assertLessEqual(
                int(m["either_term"]), int(m["serious_term"]) + int(m["other_term"])
            )


if __name__ == "__main__":
    unittest.main()
