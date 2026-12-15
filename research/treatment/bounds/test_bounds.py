"""Check identity, concentration boundaries and how many observations are still needed."""

import itertools
import json
import math
import unittest
from collections import Counter, defaultdict

from opportunities import add, build, screen
from resolve import (
    BEFORE,
    HERE,
    MISS,
    MIXED,
    UNKNOWN,
    audit,
    inputs,
    profiles,
    score,
    span,
)

EXPECTED = {
    "copd": (157, 372, 0, 13, 106, 263, 0, 41),
    "osteo": (149, 179, 1, 9, 54, 123, 1, 21),
    "alz": (10, 183, 0, 2, 29, 154, 0, 34),
}


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.which = json.loads((BEFORE / "summary.json").read_text())["study"]
        cls.data = profiles()
        cls.summary, cls.ranges = score()
        cls.cohort, cls.previous, cls.refs = inputs()
        cls.anchors = audit.read(HERE / "anchors.csv")
        cls.opportunities = build(cls.anchors)
        cls.expected = EXPECTED[cls.which]

    def test_sources_and_complete_counts(self):
        n, u, m, resolved, no_ref, *_ = self.expected
        c = Counter(r["result"] for r in self.summary)
        self.assertEqual(
            (c[MISS], c[UNKNOWN], c[MIXED], sum(c.values())), (n, u, m, n + u + m)
        )
        self.assertEqual(len(self.cohort), n + u + m)
        self.assertEqual(
            sum(r["previous"] != r["result"] for r in self.summary), resolved
        )
        self.assertEqual(sum(r["source"] == "none" for r in self.summary), no_ref)
        for r in self.summary:
            k = r["key"]
            self.assertEqual(self.previous[k]["result"], r["previous"])
            if r["previous"] != r["result"]:
                self.assertEqual((r["previous"], r["result"]), (UNKNOWN, MISS))
            if self.cohort[k]["peak"]:
                self.assertEqual(float(self.cohort[k]["peak"]), r["peak_min"])
                self.assertEqual(r["peak_min"], r["peak_max"])
            if r["source"] == "none":
                self.assertEqual(
                    (r["first_passing_peak"], r["possible_without_growth"]), ("", 0)
                )
                self.assertEqual(r["pg_first_passing_peak"], "")
            if r["result"] == UNKNOWN:
                self.assertFalse("both clear" in r["possible_results"])

    def test_inclusive_breakpoints(self):
        def good(d):
            return {"dose": d, "growth": "clear", "outcome": "pass"}

        steps = audit.windows([good(1), good(2), good(4)])
        self.assertEqual([r[0] for r in span(steps, 1, 4)], [1, 2, 4])
        self.assertEqual([r[0] for r in span(steps, 2, 2)], [2])
        self.assertEqual([r[0] for r in span(steps, 0, math.nextafter(2, 0))], [0, 1])
        with self.assertRaises(ValueError):
            span(steps, 1, 0.9)
        with self.assertRaises(ValueError):
            add([good(2)], (2,))
        with self.assertRaises(ValueError):
            audit.windows([good(2), good(2)])

    def test_pairs_from_raw_levels(self):
        for row in self.ranges:
            k = row["key"]
            cap = max(row["level_boundary"], row["peak_min"])
            self.assertLessEqual(cap, row["peak_max"])
            values = [t["dose"] for t in self.data[k] if t["dose"] <= cap]
            h = max(values, default="")
            low = max((v for v in values if 2 * v <= h), default="")
            self.assertEqual((h, low), (row["high"], row["low"]))
            if row["active"]:
                self.assertEqual(row["result"], row["pg_result"])

    def test_identity_records(self):
        for r in audit.read(HERE / "identity.csv"):
            if r["accept"] == "True":
                self.assertEqual(float(r["parent_count"]), 1)
                self.assertGreaterEqual(len(r["other_rows"].split("|")), 2)
                self.assertEqual(r["inchikey"], self.cohort[r["key"]]["inchikey"])
                self.assertEqual(r["relation"], "=")
        for r in audit.read(HERE / "products.csv"):
            if r["status"] == "accept":
                self.assertEqual(r["brand_match"], "True")
                self.assertEqual(r["inchikey"], self.cohort[r["key"]]["inchikey"])
                self.assertLessEqual(
                    abs(float(r["mw_reported"]) - float(r["mw_calculated"])), 0.1
                )
                self.assertTrue(
                    0 <= float(r["binding_lower"]) <= float(r["binding_upper"]) <= 1
                )

    def test_all_possible_single_additions(self):
        # With one new level, the chosen pair can change only at an existing
        # dose, its double, half of it or the cap. Test intervals and boundaries.
        for r in self.opportunities:
            cap = min(float(r["peak"]), 10.0)
            measurements = self.data[r["key"]]
            original = {t["dose"] for t in measurements}
            points = sorted(
                {0.0, cap}
                | {v for d in original for v in (d / 2, d, 2 * d) if v <= cap}
            )
            midpoints = {(a + b) / 2 for a, b in itertools.pairwise(points)}
            possible = any(
                audit.lookup(add(measurements, (q,)), cap)[3] == audit.PASS
                for q in (set(points) | midpoints) - original - {0.0}
            )
            self.assertEqual(
                possible, r["profiles_needed"] in ("one lower", "one higher"), r["name"]
            )

    def test_growth_match(self):
        *_, fixed, n1, n2 = self.expected
        self.assertEqual(len(self.opportunities), fixed)
        counts = Counter(r["missing_profiles_at_anchors"] for r in self.opportunities)
        self.assertEqual((counts[1], counts[2]), (n1, n2))
        seen = defaultdict(dict)
        for s in self.anchors:
            self.assertNotIn(s["anchor"], seen[s["key"]])
            seen[s["key"]][s["anchor"]] = s
        for r in self.opportunities:
            k = r["key"]
            if not r["unmeasured_levels"]:
                continue
            new = tuple(map(float, r["unmeasured_levels"].split("|")))
            self.assertEqual(len(new), r["missing_profiles_at_anchors"])
            for level in new:
                anchor = next(v for d, v in seen[k].items() if float(d) == level)
                self.assertEqual(screen(anchor, self.which == "copd"), "clear")
                self.assertLessEqual(float(anchor["high"]), r["peak"])
                self.assertTrue(
                    all(
                        max(level / x["dose"], x["dose"] / level) > 1.1
                        for x in self.data[k]
                    )
                )
            self.assertEqual(
                audit.lookup(add(self.data[k], new), r["peak"])[3], audit.PASS
            )
            self.assertEqual(self.previous[k]["result"], UNKNOWN)

    def test_published_decisions(self):
        import hashlib

        # Keep checking the exact archived bytes after the clinical review.
        pin = (HERE.parent / "clinical_levels/SHA256SUMS").read_text().splitlines()
        expected = next(
            s.split()[0] for s in pin if s.endswith("../bounds/current.csv")
        )
        self.assertEqual(
            hashlib.sha256((HERE / "current.csv").read_bytes()).hexdigest(), expected
        )
        published = {r["key"]: r["result"] for r in audit.read(HERE / "current.csv")}
        self.assertEqual(published, {r["key"]: r["result"] for r in self.summary})
        if self.which == "osteo":
            self.assertEqual(published["CHEMBL1201746"], MISS)
            self.assertEqual(published["CHEMBL325041"], UNKNOWN)
            self.assertEqual(published["CHEMBL1489"], MIXED)
            self.assertEqual(
                {x["result"] for x in audit.read(HERE / "pralatrexate.csv")},
                {"RNA miss", "growth warning"},
            )


if __name__ == "__main__":
    unittest.main()
