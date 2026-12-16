"""Cross-check plate provenance, growth, window selection and archived comparisons."""

import unittest
from collections import Counter
from math import nextafter

from evidence import CELL, dataset, grow, matches, optional, read
from pairs import both, covers, group, select
from selection import e, ordered


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src, cls.calib, cls.cut = dataset()
        cls.d = e.index(read("drugs.csv.gz"))
        cls.lev = read("summaries.csv.gz")
        cls.old = read("earlier.csv")
        cls.main = e.index(r for r in read("blood.csv") if r["basis"] == "main")
        cls.counts = read("counts.csv")[0]

    def test_controls(self):
        a = read("controls.csv.gz")
        self.assertEqual(a, e.rows("individual_wells/solvent_wells.csv.gz"))
        for v in e.rows("individual_wells/cutoffs.csv"):
            if v["solvents"]:
                self.assertEqual(int(v["solvents"]), len(a))
                self.assertEqual(
                    sum(float(r[v["view"]]) > float(v["cutoff"]) for r in a),
                    int(v["solvent_hits"]),
                )

    def test_original_calibration_and_plates(self):
        a = e.index(
            r
            for r in read("levels.csv.gz")
            if r["key"] in self.calib and float(r["pert_dose"]) == 10
        )
        self.assertEqual(a.keys(), self.calib.keys())
        for k, row in self.calib.items():
            for f in (
                "direct",
                "separate",
                "first",
                "first_pg",
                "later_direct",
                "later_separate",
                "adjusted_direct",
                "adjusted_separate",
                "plates",
                "wells",
                "detections",
            ):
                self.assertTrue(matches(optional(row[f]), optional(a[k][f])), (k, f))
        plates = {
            (r["key"], r["rna_plate"]): r
            for r in read("plates.csv.gz")
            if r["key"] in self.calib and float(r["pert_dose"]) == 10
        }
        for old in e.rows("individual_wells/plates.csv.gz"):
            if old["key"] not in self.calib:
                continue
            other = plates.pop((old["key"], old["rna_plate"]))
            for f in [
                "controls",
                "detections",
                "wells",
                "direct",
                "separate",
                "adjusted_direct",
                "adjusted_separate",
            ]:
                self.assertTrue(
                    matches(optional(old[f]), optional(other[f])), (old["key"], f)
                )
        self.assertFalse(plates)

    def test_identity_holds(self):
        include = {(r["key"], float(r["dose"])) for r in self.lev}
        all_levels = read("levels.csv.gz")
        same = {
            (r["key"], float(r["pert_dose"])) for r in all_levels if r["held"] == "0"
        }
        self.assertEqual(same, include)
        self.assertEqual(len(include), len(self.lev))
        self.assertFalse(
            any(self.d[r["key"]]["main_peak"] and r["held"] == "1" for r in all_levels)
        )
        self.assertFalse(
            set(self.d) & set(e.index(e.rows("plasma_review/current.csv")))
        )

    def test_labels(self):
        a = e.index(read("materials.csv.gz"), ("pert_id",))
        for row in read("labels.csv"):
            drug = a[row["pert_id"]]
            key = drug["key"]
            self.assertEqual(row["label"], drug["name"])
            self.assertEqual(row["archive_parent"], drug["parent"])
            self.assertEqual(
                row["archive_parent"] == row["reference_parent"],
                row["allowed"] == "archive structure matches",
            )
            self.assertFalse(self.d[key]["main_peak"])

    def test_growth(self):
        empty = {"lines": "79", "panel": "", "A549": ""}
        valid = {"lines": "100", "panel": "0.80", "A549": "0.80"}
        warn = dict(valid, panel="0.7999")
        lung = dict(valid, A549="0.2")

        def match(levels):
            return grow("k", 1, {"k": levels})

        self.assertEqual(match({2: warn, 0.5: valid}), (0.5, "clear"))
        self.assertEqual(match({0.4999: warn}), (None, "unknown"))
        self.assertEqual(match({0.5: empty}), (0.5, "unknown"))
        self.assertEqual(
            match({1: lung}), (1, "warning" if CELL == "copd" else "clear")
        )
        self.assertEqual(group({"growth": "unknown"}, {"growth": "clear"}), "unknown")
        self.assertEqual(group({"growth": "warning"}, {"growth": "unknown"}), "warning")
        with self.assertRaises(ValueError):
            match({1: dict(valid, lines="98")})

    def test_boundaries_and_missing(self):
        u = {"high_uM": 2.0, "until_uM": 3.0}
        self.assertTrue(covers(u, 2.0))
        self.assertFalse(covers(u, 3.0))
        self.assertTrue(covers(u, nextafter(3, 0)))
        self.assertFalse(covers(u, nextafter(2, 0)))
        self.assertEqual(select([0.1, 0.6, 1.1, 1.2, 2], 1.1), (1.1, 0.1))
        self.assertEqual(select([0.1, 0.6, 1.1, 1.2, 2], 1.2), (1.2, 0.6))
        self.assertEqual(select([1, 1.01], 1.01), (1.01, None))
        self.assertIsNone(both({"y": False}, {"y": None}, "y"))

    def test_main_pairs(self):
        pairs = [r for r in read("windows.csv.gz") if r["at_main"] == "1"]
        self.assertEqual(len(pairs), len(self.main))
        self.assertEqual(
            set(self.main), {k for k, r in self.d.items() if r["main_low"]}
        )
        self.assertTrue(
            all(
                r["average"] == "0" and r["pg_average"] == "0" and r["repeat"] != "1"
                for r in read("blood.csv")
            )
        )
        self.assertFalse(any(r["average"] == "1" for r in read("ranges.csv")))
        self.assertFalse(
            any(
                r["repeat"]
                for k, r in self.main.items()
                if self.d[k]["pair_added"] == "1"
            )
        )
        for r in pairs:
            self.assertEqual(r["low_uM"], self.main[r["key"]]["low_uM"])
            self.assertLessEqual(2 * float(r["low_uM"]), float(r["high_uM"]))
            self.assertLessEqual(float(r["high_uM"]), float(r["main_peak"]))

    def test_prior_pairs(self):
        self.assertEqual(len(self.old), {"copd": 5, "osteo": 9, "alz": 2}[CELL])
        for r in self.old:
            self.assertGreaterEqual(min(int(r["high_plates"]), int(r["low_plates"])), 2)
            self.assertEqual(
                (r["repeat"], r["pg_repeat"], r["adjusted"], r["growth"]),
                ("0", "0", "0", "clear"),
            )
        self.assertEqual(
            {r["name"] for r in self.old if r["average"] == "1"},
            {"laduviglusib"} if CELL == "alz" else set(),
        )

    def test_population(self):
        self.assertEqual(
            tuple(
                int(self.counts[k])
                for k in [
                    "added_levels",
                    "added_repeated",
                    "in_range",
                    "both_repeated",
                    "any_repeat",
                    "any_repeat_clear",
                ]
            ),
            {
                "copd": (2199, 128, 72, 35, 4, 0),
                "osteo": (1466, 0, 55, 32, 7, 0),
                "alz": (6, 1, 1, 1, 0, 0),
            }[CELL],
        )
        self.assertEqual(set(self.src), set(self.d))
        self.assertEqual(
            Counter(r["key"] for r in self.lev),
            Counter({k: int(r["levels"]) for k, r in self.d.items()}),
        )

    def test_fixed_lists(self):
        ranks, picks = ordered(True)
        h = e.index(read("historical.csv"), ("id",))
        self.assertEqual(set(ranks), set(h))
        self.assertFalse(set(ranks) & set(self.calib))
        self.assertEqual(len(picks), 33)
        self.assertTrue(all(r["overlap"] == "0" for r in h.values()))
        for r in read("methods.csv"):
            ids = picks[r["method"]]
            self.assertEqual(len(set(ids)), 10)
            self.assertEqual(
                sum(int(r[k]) for k in ("first_and_rest", "unknown", "miss")), 10
            )
            self.assertEqual(
                int(r["first_and_rest"]), sum(h[k]["outcome"] == "pass" for k in ids)
            )
        diff = read("differences.csv")
        self.assertEqual(len(diff), 64)
        for r in diff:
            self.assertLessEqual(int(r["low"]), int(r["high"]))
            self.assertGreaterEqual(
                float(r["holm_observed"]), float(r["swap_p_observed"])
            )


if __name__ == "__main__":
    unittest.main()
