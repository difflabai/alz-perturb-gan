"""Check clinical decisions, measurement plans, and exact cross-project matches."""

import unittest
from collections import Counter, defaultdict
from itertools import combinations
from xml.etree import ElementTree

from compare_levels import HERE, OPEN, ROOT, STUDY, audit, grid, read_inputs
from figures import build

COUNTS = {
    "copd": (529, 363, 146, 41, 82, 225, 8),
    "osteo": (329, 171, 17, 23, 44, 10, 2),
    "alz": (193, 183, 141, 34, 68, 50, 10),
}


def rows(name):
    return audit.read(HERE / f"{name}.csv")


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.data, cls.roster = read_inputs()
        cls.n, cls.unknown, cls.none, cls.plans, cls.levels, cls.times, cls.media = (
            COUNTS[STUDY]
        )

    def test_no_upgrade_or_imputation(self):
        current = rows("current")
        self.assertEqual(len(current), self.n)
        self.assertEqual({r["key"] for r in current}, self.old.keys())
        follow = {r["key"]: r["missing_gene_levels"] for r in rows("measurements")}
        for r in current:
            k = r["key"]
            for field in self.old[k]:
                if field in {"reason", "growth_for_follow_up"}:
                    continue
                self.assertEqual(r[field], self.old[k][field])
            self.assertEqual(r["additional_gene_levels"], follow.get(k, ""))
            self.assertEqual(r["growth_for_follow_up"], str(int(k in follow)))
        for name in ("measurements", "current"):
            web = "decisions" if name == "current" else name
            self.assertEqual(
                (ROOT / "exposure_gaps" / f"{name}.csv").read_bytes(),
                (ROOT.parents[1] / f"docs/{web}.csv").read_bytes(),
            )

    def test_missing_at_every_estimate(self):
        known = {r["key"] for r in self.old.values() if r["result"] == OPEN}
        review = rows("review")
        self.assertEqual(len(review), self.unknown)
        self.assertEqual({r["key"] for r in review}, known)
        self.assertEqual(sum(int(r["needs_new_levels"]) for r in review), self.none)
        for r in review:
            measured = [v["dose"] for v in self.data[r["key"]]]
            self.assertEqual(
                r["needs_new_levels"] == "1", max(measured) < 2 * min(measured)
            )
            if not r["high_peak"]:
                self.assertEqual(r["could_clear_both"], "0")

    def test_options_and_boundaries(self):
        anchors = grid()
        for opt in rows("choices"):
            k = opt["key"]
            m = self.old[k]
            self.assertEqual(m["result"], OPEN)
            tests = set(map(float, opt["requested"].split("|")))
            self.assertEqual(len(tests), int(opt["missing"]))
            measured = {r["dose"]: r for r in self.data[k]}
            all_levels = set(measured) | tests
            expected = (float(opt["high"]), float(opt["low"]))
            growth = {float(r["anchor"]): r for r in anchors[k]}
            for dose in tests:
                self.assertTrue(all(max(dose / d, d / dose) > 1.1 for d in measured))
                self.assertIn(dose, expected)
                a = growth[dose]
                self.assertGreaterEqual(int(a["lines"]), 100)
                self.assertGreaterEqual(float(a["panel"]), 0.8)
                if STUDY == "copd":
                    self.assertGreaterEqual(float(a["A549"]), 0.8)
                self.assertLessEqual(
                    max(dose, float(a["high"])), min(10, float(opt["peak_low"]))
                )
            for dose in set(expected) - tests:
                self.assertEqual(measured[dose]["outcome"], "pass")
                self.assertEqual(measured[dose]["growth"], "clear")

            def stable(lo, hi, all_levels=all_levels, expected=expected):
                for ceiling in [lo, hi, *(d for d in all_levels if lo < d < hi)]:
                    high = max((d for d in all_levels if d <= ceiling), default=0)
                    low = max((d for d in all_levels if d <= high / 2), default=0)
                    if (high, low) != expected:
                        return False
                return True

            self.assertTrue(stable(float(opt["peak_low"]), float(opt["peak_high"])))
            self.assertEqual(
                stable(float(opt["check_low"]), float(opt["check_high"])),
                opt["same_pair_all"] == "1",
            )

    def test_assignments(self):
        assignment = rows("measurements")
        self.assertEqual(len(assignment), self.plans)
        self.assertEqual(
            sum(int(r["missing_gene_levels"]) for r in assignment), self.levels
        )
        for r in assignment:
            k = r["key"]
            self.assertEqual(r["inchikey"], self.roster[k]["inchikey"])
            planned = {float(v) for v in r["selected_missing_uM"].split("|")}
            self.assertNotEqual(r["high_growth_uM"], r["low_growth_uM"])
            self.assertGreaterEqual(
                float(r["high_gene_uM"]), 2 * float(r["low_gene_uM"])
            )
            for side in ("high", "low"):
                d = float(r[f"{side}_gene_uM"])
                self.assertEqual(d in planned, r[f"{side}_gene_status"] == "needed")
                self.assertEqual(
                    d in {a["dose"] for a in self.data[k]}, d not in planned
                )
                a = float(r[f"{side}_growth_uM"])
                self.assertLessEqual(max(a / d, d / a), 2)
                self.assertGreaterEqual(float(r[f"{side}_growth_ratio"]), 0.8)

    def test_all_menu_sizes(self):
        choices = rows("all_choices")
        self.assertEqual(len(choices), 424)
        self.assertEqual(
            [dict(v) for v in choices if v["study"] == STUDY], rows("choices")
        )
        primary = [r for r in choices if r["choice"] == "1"]
        self.assertEqual(len(primary), 98)
        self.assertEqual(
            Counter(Counter(r["key"] for r in primary).values()), {1: 39, 2: 16, 3: 9}
        )
        pairs = [r for r in choices if r["missing"] == "2"]
        levels = {d for r in pairs for d in r["requested"].split("|")}
        self.assertEqual(len(levels), 7)
        for version, loss in (("original", 0), ("alternate", 1)):
            saved = {
                (r["size"], r["levels"]): int(r["covered"])
                for r in rows("grid")
                if r["check"] == version
            }
            self.assertEqual(len(saved), 120)
            for n, best in enumerate((92, 94, 95, 96, 96, 96), 2):
                counts = []
                for group in combinations(sorted(levels, key=float), n):
                    ids = {
                        (r["study"], r["key"])
                        for r in pairs
                        if set(r["requested"].split("|")).issubset(group)
                        and (not loss or r["same_pair_all"] == "1")
                    }
                    counts.append(len(ids))
                    self.assertEqual(len(ids), saved[str(n), "|".join(group)])
                self.assertEqual(max(counts), best - loss)
        mixed = [
            r for r in rows("selected") if r["check"] == "original" and r["size"] == "5"
        ]
        mixed.extend(r for r in primary if r["missing"] == "1")
        self.assertEqual(sum(int(r["missing"]) for r in mixed), 194)
        self.assertEqual(
            len({(r["key"], v) for r in mixed for v in r["requested"].split("|")}), 126
        )

    def test_comparable_common_levels(self):
        shared = defaultdict(list)
        for r in rows("shared"):
            if not r["high"]:
                continue
            names = r["studies"].split("+")
            shared[r["studies"]].append(r)
            high, low = float(r["high"]), float(r["low"])
            self.assertGreaterEqual(high, 2 * low)
            self.assertLessEqual(high, float(r["lowest_peak"]))
            for name in names:
                self.assertEqual(r[name + "_result"], r[name + "_pg_result"])
                self.assertIn(r[name + "_result"], {audit.WARN, audit.RNA})
            if STUDY in names:
                self.assertEqual(r["inchikey"], self.roster[r["key"]]["inchikey"])
                measures = {v["dose"]: float(v["score"]) for v in self.data[r["key"]]}
                self.assertEqual(float(r[STUDY + "_high"]), measures[high])
                self.assertEqual(float(r[STUDY + "_low"]), measures[low])
        self.assertEqual(
            {k: len(v) for k, v in shared.items()},
            {"copd+osteo": 77, "copd+alz": 7, "osteo+alz": 7, "copd+osteo+alz": 7},
        )
        self.assertEqual(
            Counter(r["copd_result"] for r in shared["copd+osteo+alz"]),
            {audit.WARN: 1, audit.RNA: 6},
        )

    def test_other_sources_remain_separate(self):
        later = [r for r in rows("other_times") if r["status"] == OPEN]
        self.assertEqual(len({r["key"] for r in later}), self.times)
        self.assertFalse(any(r["partner"] or float(r["hours"]) == 24 for r in later))
        outside = [r for r in rows("other_media") if r["result"] == OPEN]
        self.assertEqual(len({r["key"] for r in outside}), self.media)
        possible = [r for r in outside if r["comparable"] == "1"]
        self.assertTrue(
            all(
                r["name"] == "glyburide" and r["outcome"] == audit.RNA for r in possible
            )
        )
        for r in rows("sensitivity"):
            for x in ("100", "75", "50", "25", "10"):
                self.assertNotEqual(r["available_" + x], audit.PASS)

    def test_single_level_evidence(self):
        names = {
            r["name"] for r in rows("measurements") if r["missing_gene_levels"] == "1"
        }
        if STUDY != "osteo":
            self.assertFalse(names)
            return
        self.assertEqual(names, {"bortezomib", "secnidazole"})
        trace = rows("trace")
        self.assertEqual(len(trace), 22)
        allowed = {r["name"]: r for r in trace if r["eligible"] == "True"}
        self.assertEqual(allowed.keys(), names)
        self.assertGreater(float(allowed["bortezomib"]["external"]), 0.05)
        self.assertLess(float(allowed["secnidazole"]["external"]), 0.05)
        self.assertEqual([allowed[k]["nsample"] for k in sorted(names)], ["3", "1"])
        excluded = [
            r for r in trace if r["eligible"] == "False" and r["in_range"] == "True"
        ]
        self.assertEqual(len(excluded), 15)
        self.assertTrue(
            all(float(r["direct"]) < 0.07634 and r["qc_pass"] == "0" for r in excluded)
        )

    def test_figures(self):
        for name, svg in build():
            self.assertEqual((HERE / name).read_text(), svg)
            tree = ElementTree.fromstring(svg)
            self.assertTrue(tree.findtext("{*}title"))
            self.assertTrue(tree.findtext("{*}desc"))
        web = ROOT.parents[1] / "docs"
        chart = "bone.svg" if STUDY == "osteo" else "coverage.svg"
        self.assertIn(f'src="{chart}"', (web / "index.html").read_text())
        self.assertEqual(
            (web / chart).read_bytes(),
            (
                (HERE if STUDY == "osteo" else ROOT / "exposure_gaps") / chart
            ).read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()
