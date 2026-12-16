"""Check each reported blood estimate, selected pair, study, model and conclusion."""

import itertools
import json
import math
import unittest
from collections import Counter

import validate_media as media
from limits import (
    GRID,
    MISSING,
    ROOT,
    Blood,
    analyze,
    audit,
    detail,
    index,
    intersects,
    possible,
    resolve,
    run,
    weight,
)

SITE = json.loads((ROOT / "extended/summary.json").read_text())["study"]


class Binding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.records, cls.grid, cls.flags = analyze()
        cls.cohort, cls.original, cls.blood = index()
        cls.data = resolve.profiles()

    def test_archives(self):
        run(True)
        media.run(True)

    def test_no_change_of_decision(self):
        self.assertEqual(
            {r["key"]: r["original"] for r in self.rows},
            {k: r["result"] for k, r in self.original.items()},
        )
        for r in self.rows:
            k = r["key"]
            self.assertEqual(self.original[k]["name"], r["name"])
            sources = [b for b in self.blood[k] if b.active]
            self.assertEqual(
                r["total_peak_max_uM"],
                max((b.total_high for b in sources), default=None),
            )
            levels = sorted(x["dose"] for x in self.data[k])
            earliest = min(
                (y for x, y in itertools.combinations(levels, 2) if x * 2 <= y),
                default="",
            )
            self.assertEqual(r["first_pair_uM"], earliest)
            if r["original"] == MISSING:
                if r["question"] == "need more levels":
                    self.assertFalse(earliest)
                elif r["question"] == "need a blood study":
                    self.assertFalse(sources)
                elif r["question"] == "above total":
                    self.assertGreater(earliest, r["total_peak_max_uM"])
                elif r["question"] == "binding could admit two":
                    self.assertGreater(earliest, r["free_peak_max_uM"])
                    self.assertLessEqual(earliest, r["total_peak_max_uM"])
                else:
                    self.assertLessEqual(earliest, r["free_peak_max_uM"])

    def test_count_every_drug_once(self):
        expected = {
            "copd": (529, 360, 146, 42, 68, 3, 101, 100, 82, 2),
            "osteo": (329, 168, 17, 28, 39, 2, 82, 81, 64, 0),
            "alz": (193, 183, 141, 0, 24, 0, 18, 18, 18, 0),
        }[SITE]
        unresolved = [v for v in self.rows if v["original"] == MISSING]
        counts = Counter(v["question"] for v in unresolved)
        extra = [v for v in unresolved if v["question"] == "binding could admit two"]
        self.assertEqual(len(set(v["key"] for v in self.rows)), len(self.rows))
        self.assertEqual(
            (
                len(self.rows),
                len(unresolved),
                counts["need more levels"],
                counts["need a blood study"],
                counts["above total"],
                counts["some estimates already cover two"],
                len(extra),
                sum(v["best_possible"] == "gene change fell short" for v in extra),
                sum(v["two_plates_at_both"] for v in extra),
                sum(v["any_ceiling"] == "both checks possible" for v in unresolved),
            ),
            expected,
        )

    def test_actual_pairs(self):
        direct = {
            v["name"] for v in self.flags if v["active"] and v["direct"] == audit.PASS
        }
        particle = {
            v["name"] for v in self.flags if v["active"] and v["particle"] == audit.PASS
        }
        self.assertEqual(
            direct,
            {"copd": {"midostaurin"}, "osteo": {"azacitidine"}, "alz": {"pazopanib"}}[
                SITE
            ],
        )
        self.assertEqual(
            particle,
            direct | ({"cabozantinib", "tivozanib"} if SITE == "alz" else set()),
        )
        for v in self.flags:
            self.assertLessEqual(v["low_uM"] * 2, v["start_inclusive_uM"])
            self.assertGreater(v["lower_plates"], 0)
            self.assertGreater(v["higher_plates"], 0)
        if SITE == "copd":
            a, b = sorted(
                (v for v in self.flags if v["name"] == "midostaurin"),
                key=lambda v: v["d_min_inclusive"],
            )
            self.assertLess(a["d_max_exclusive"], b["d_min_inclusive"])
        if SITE == "osteo":
            self.assertEqual(
                {v["name"] for v in self.flags if v["direct"] == audit.GAP},
                {"acalabrutinib", "duvelisib"},
            )
        if SITE == "alz":
            self.assertAlmostEqual(132.9 * 0.0106 / 100, 0.0140874)
            self.assertLess(132.9 * 0.0106 / 100 / 3.33, 0.0043)

    def test_grid_uses_whole_sources(self):
        seen = Counter()
        for row in self.grid:
            k = row["key"]
            seen[k] += 1
            data = self.data[k]
            for ref in self.blood[k]:
                if not ref.active:
                    continue
                for v in ref.mix(row["d"]):
                    high = max(
                        (item for item in data if item["dose"] <= v),
                        key=lambda a: a["dose"],
                        default=None,
                    )
                    low = max(
                        (
                            item
                            for item in data
                            if high and item["dose"] * 2 <= high["dose"]
                        ),
                        key=lambda a: a["dose"],
                        default=None,
                    )
                    self.assertIn(audit.decide(high, low), row["direct"].split(" | "))
                    if row["always_pair"]:
                        self.assertIsNotNone(low)
                    if not row["some_pair"]:
                        self.assertIsNone(low)
        self.assertEqual(
            seen, Counter({k: len(GRID) for k, lst in self.blood.items() if lst})
        )

    def test_endpoints(self):
        with self.assertRaises(ValueError):
            Blood("a", "b", 0, 2, 1, 1, True)
        a = Blood("test", "1", 0, 0, 4, 4, True)
        b = Blood("test", "2", 10, 10, 10, 10, True)
        self.assertEqual(a.mix(0.5), (2, 2))
        self.assertEqual(
            [
                s[0]
                for s in possible(
                    [
                        (0, None, None, 0),
                        (4, None, None, 0),
                        (5, None, None, 0),
                        (10, None, None, 0),
                    ],
                    [a, b],
                )
            ],
            [0, 4, 10],
        )
        self.assertEqual(weight(6, 4, 4), "")
        self.assertEqual(weight(4, 4, 4), 0)
        self.assertEqual(weight(4, 0, 4), 1)
        self.assertTrue(intersects(0, 4, 4, 6))
        self.assertFalse(intersects(6, 7, 4, 6))
        self.assertEqual(detail(a, 2, 3)["d_max_exclusive"], 0.75)
        self.assertEqual(detail(a, 2, math.inf)["d_max_exclusive"], "")

    def test_calibration(self):
        x, obs = media.evidence()
        self.assertEqual((len(x), len(obs), sum(map(len, obs.values()))), (62, 13, 88))
        self.assertEqual(media.correct(0.25, 0), 1)
        self.assertEqual(media.correct(0.25, 1), 0.25)
        with self.assertRaises(ValueError):
            media.correct(0, 0)
        for r in x:
            peers = [v for v in x if v["key"] != r["key"]]
            self.assertEqual(media.held_out(x, r), media.held_out(peers, r))
        details, summary = media.benchmark()
        self.assertEqual(
            [round(v["typical_factor"], 2) for v in summary],
            [1.94, 5.54, 1.76, 1.62, 1.87, 3.90, 1.63, 1.55, 1.94, 4.25, 1.51, 1.62],
        )
        self.assertEqual([v["below_blood"] for v in summary[::4]], [5, 14, 6])


if __name__ == "__main__":
    unittest.main()
