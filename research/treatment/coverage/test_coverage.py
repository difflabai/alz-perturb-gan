"""Validate missing-data decisions against untouched measurements and boundaries."""

import math
import unittest
from collections import Counter

import audit
import studies


def point(x, gene="pass", growth="clear"):
    return {"dose": x, "pert_dose": str(x), "outcome": gene, "growth": growth}


class CoverageTests(unittest.TestCase):
    def test_each_threshold_and_gap(self):
        levels = [
            point(1),
            point(2),
            point(3, "fail"),
            point(4, growth="warning"),
            point(12, growth="unknown"),
        ]
        steps = audit.windows(levels)
        for p, expected in [
            (0, audit.NO),
            (1, audit.ONE),
            (math.nextafter(2, 0), audit.ONE),
            (2, audit.PASS),
            (3, audit.RNA),
            (4, audit.WARN),
            (12, audit.WARN),
        ]:
            self.assertEqual(audit.lookup(steps, p)[-1], expected)
        self.assertEqual(audit.lookup(steps, 3)[2]["dose"], 1)
        self.assertEqual(audit.lookup(steps, 4)[2]["dose"], 2)
        self.assertEqual(audit.decide(point(1), point(4, growth="unknown")), audit.GAP)
        with self.assertRaises(ValueError):
            audit.windows([point(1), point(1)])
        with self.assertRaises(ValueError):
            audit.lookup(steps, float("nan"))

    def test_decision_replay(self):
        files = audit.build()
        for file, contents in files.items():
            self.assertEqual(contents, (audit.HERE / file).read_text())
        drugs = audit.read(audit.HERE / "audit.csv")
        measured = Counter(r["original"] for r in drugs)
        expected = {440: (141, 34, 18), 186: (60, 16, 11), 172: (48, 10, 2)}[len(drugs)]
        second = [r for r in drugs if r["original"] == "no peak" and r["second_peak"]]
        self.assertEqual(
            (
                measured["no peak"],
                len(second),
                sum(r["second_result"] == audit.RNA for r in second),
            ),
            expected,
        )
        self.assertFalse(any(r["second_result"] == audit.PASS for r in drugs))

    def test_every_possible_pair_without_a_peak(self):
        raw = audit.read(audit.OLD / "concentrations.csv")
        levels = {}
        for r in raw:
            levels.setdefault(r["key"], {})[float(r["pert_dose"])] = r
        intervals = audit.read(audit.HERE / "intervals.csv")
        for r in intervals:
            lo = float(r["start_inclusive"])
            hi = float(r["stop_exclusive"] or "inf")
            self.assertGreater(hi, lo)
            observed = levels[r["key"]]
            for peak in (lo, math.nextafter(hi, 0)):
                x = max((v for v in observed if v <= peak), default=0)
                y = max((v for v in observed if v <= x / 2), default=0)
                self.assertEqual(x, float(r["higher"] or 0))
                self.assertEqual(y, float(r["lower"] or 0))
                self.assertEqual(
                    audit.decide(observed.get(x), observed.get(y)), r["result"]
                )

    def test_human_bounds(self):
        self.assertEqual(studies.build(), (audit.HERE / "studies.csv").read_text())
        rows = audit.read(audit.HERE / "studies.csv")
        positive = [r for r in rows if r["consistent_at_peak"] == "1"]
        if any(r["name"] == "azacitidine" for r in rows):
            self.assertEqual(
                [(r["name"], r["route"]) for r in positive], [("azacitidine", "IV")]
            )
            self.assertAlmostEqual(
                float(positive[0]["max_mean_hours_at_required_level"]),
                1440 / 244.207 / 10,
            )
            self.assertTrue(
                any(
                    r["name"] == "azacitidine"
                    and "both clear" in r["possible_at_reference"]
                    and "RNA miss" in r["possible_at_reference"]
                    for r in rows
                )
            )
        else:
            self.assertFalse(positive)
            self.assertTrue(
                all(
                    float(r["free_upper_uM"]) < float(r["required_at_least_uM"])
                    for r in rows
                )
            )


if __name__ == "__main__":
    unittest.main()
