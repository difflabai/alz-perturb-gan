"""Regression, accounting and negative controls for parent drug review."""

import itertools
import unittest
from collections import Counter

from common import before, lab, load, states, windows
from review_peaks import normalized, validate
from screen import convert, screening

EXPECTED = {
    # changes, blood gaps, all open, misses, groups, some pair, throughout, repeated
    "copd": (8, 55, 359, 170, 91, 5, 4, 4),
    "osteo": (2, 26, 168, 160, 105, 9, 6, 7),
    "alz": (4, 16, 183, 10, 45, 1, 1, 1),
}


class ParentReview(unittest.TestCase):
    def test_changes(self):
        old = before()
        new = lab.index(load("current.csv"))
        u = lab.index(load("updates.csv"))
        self.assertEqual(set(old), set(new))
        self.assertEqual({k for k in new if new[k] != old[k]}, set(u))
        self.assertTrue(
            all(old[k]["gap"] == "blood" and old[k]["reference"] == "none" for k in u)
        )
        gaps = Counter(r["gap"] for r in new.values())
        self.assertEqual(
            (
                len(u),
                gaps["blood"],
                len(new) - gaps[""],
                sum(r["result"] == "Fell short" for r in new.values()),
            ),
            EXPECTED[lab.STUDY][:4],
        )
        for k in u:
            r = new[k]
            if r["name"] == "benzydamine":
                self.assertEqual(r["result"], "Fell short")
                self.assertEqual(u[k]["repeat_check"], "Needs more readings")
            else:
                self.assertEqual(r["result"], "Too little data")
                self.assertEqual(float(r["free_peak_min_uM"]), 0)
                self.assertEqual(r["reference"], "total upper bound")

    def test_audit(self):
        prior = before()
        audit = lab.index(load("audit.csv"), "id")
        self.assertEqual(len(audit), 103)
        self.assertTrue(all(r["reason"] for r in audit.values()))
        for r in load("candidates.csv"):
            t = prior[r["key"]]
            if t["gap"] == "blood" or (
                r["binding"] == "1"
                and float(t["free_peak_min_uM"]) > 0
                and (
                    r["some_pair"] == "1"
                    or any(
                        windows.CLEAR in r["total_" + view] for view in windows.VIEWS
                    )
                )
            ):
                self.assertIn(r["id"], audit)
        for r in load("alternate_sources.csv"):
            self.assertEqual(audit[r["anchor"]]["action"], "see alternate_sources.csv")
        for r in load("binding.csv"):
            if r["action"] == "new":
                self.assertEqual(audit[r["anchor"]]["action"], "see literature.csv")

    def test_invalid_material_and_units(self):
        row = {
            "exact": "1",
            "age": "ADULT",
            "matrix": "PLASMA",
            "listed_route": "1",
            "mass": "250",
            "units": "ng/mL",
            "value": "1",
        }
        self.assertEqual(convert(row), 0.004)
        for k, v in {
            "exact": "0",
            "age": "CHILD",
            "matrix": "WHOLE BLOOD",
            "listed_route": "0",
            "units": "ng eq/mL",
            "value": "0",
        }.items():
            with self.subTest(field=k):
                bad = {**row, k: v}
                self.assertNotEqual(screening(bad), "read source")
                with self.assertRaises(ValueError):
                    convert(bad)
        self.assertAlmostEqual(convert({**row, "units": "nM", "value": "1000"}), 1)
        compounds, _ = validate(False)
        a = next(x for x in load("literature.csv") if x["name"] == "phenylephrine")
        self.assertAlmostEqual(float(normalized(a, compounds[a["key"]])["peak"]), 1.354)

    def test_two_catalogue_unit_errors(self):
        group = load("alternate_sources.csv")
        for i, peak, reported, catalogue in [
            ("1917", 13.7, "ng/mL", "μg/mL"),
            ("6011", 1755, "ng/L", "ng/mL"),
        ]:
            source = next(
                r for r in group if r["anchor"] == i and float(r["peak"]) == peak
            )
            self.assertEqual(source["units"], reported)
            lead = next((r for r in load("leads.csv") if r["id"] == i), None)
            if lead:
                self.assertEqual(lead["units"], catalogue)
                self.assertAlmostEqual(
                    convert(lead)
                    / convert({**lead, "value": source["peak"], "units": reported}),
                    1000,
                )
        self.assertFalse(
            any(
                r["name"] in {"paroxetine", "lofexidine"} and int(r["some_pair"])
                for r in load("alternatives.csv")
            )
        )

    def test_distinct_groups_and_alternatives(self):
        arms = load("alternate_sources.csv")
        self.assertEqual(len(lab.index(arms, "group_id")), 113)
        self.assertEqual(len({r["name"] for r in arms}), 13)
        selected = load("alternatives.csv")
        counts = [
            len({r["key"] for r in selected if int(r[label])})
            for label in ("some_pair", "always_pair", "repeated_pair")
        ]
        self.assertEqual((len(selected), *counts), EXPECTED[lab.STUDY][4:])
        current = lab.index(load("current.csv"))
        for r in selected:
            self.assertEqual(current[r["key"]]["result"], "Too little data")
            self.assertFalse(
                any(
                    int(r[k])
                    for k in (
                        "span_always_pair",
                        "any_clear",
                        "wells_any_clear",
                        "span_any_clear",
                        "wells_span_any_clear",
                        "wells_stress_any_clear",
                    )
                )
            )
            self.assertEqual(
                int(r["some_pair"]),
                int(
                    bool(r["first_pair_uM"])
                    and float(r["fraction_needed"]) <= float(r["free_high"])
                ),
            )
            if int(r["some_pair"]):
                for view in ("direct", "particle"):
                    self.assertIn(windows.FAIL, r[view])
                    self.assertNotIn(windows.WARN, r[view])
                    self.assertNotIn(windows.GAP, r[view])

    def test_parent_boundaries_and_plates(self):
        peaks = lab.index(load("results.csv"))
        levels = lab.load()[2]
        for r in load("updates.csv"):
            k = r["key"]
            for mode in ("profile", "wells"):
                seq = list(
                    states(levels[mode, k], float(r["peak_min"]), float(r["peak_max"]))
                )
                self.assertEqual(seq[-1]["include_right"], 1)
                self.assertEqual(sum(s["include_right"] for s in seq), 1)
                for a, b in itertools.pairwise(seq):
                    self.assertEqual(a["until_uM"], b["from_uM"])
                for s in seq:
                    self.assertNotIn(windows.CLEAR, (s["direct"], s["particle"]))
            if r["name"] == "benzydamine":
                self.assertAlmostEqual(
                    float(peaks[k]["upper_uM"]), 35 / 309.413, places=5
                )
                d = levels["profile", k]
                for t in states(d, float(r["peak_min"]), float(r["peak_max"])):
                    self.assertEqual((t["low_uM"], t["high_uM"]), (0.02849, 0.0854701))
                    self.assertEqual((t["low_plates"], t["high_plates"]), (1, 1))
                    self.assertFalse(
                        any(
                            t[pos + "_" + v]
                            for pos in ("high", "low")
                            for v in ("direct", "particle")
                        )
                    )

    def test_total_is_only_a_stress_check(self):
        hits = [r for r in load("alternatives.csv") if int(r["stress_any_clear"])]
        if lab.STUDY == "alz":
            self.assertEqual({r["name"] for r in hits}, {"tivozanib"})
            self.assertEqual(len(hits), 3)
            self.assertAlmostEqual(
                min(float(r["fraction_needed"]) for r in hits), 0.49622, places=5
            )
            for r in hits:
                self.assertIn(windows.CLEAR, r["stress_particle"])
                self.assertNotIn(windows.CLEAR, r["stress_direct"])
                self.assertLessEqual(float(r["free_high"]), 0.01)
        else:
            self.assertFalse(hits)


if __name__ == "__main__":
    unittest.main()
