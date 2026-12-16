"""Checks of identity, count denominators, missingness and each planning decision."""

import contextlib
import io
import sys
import unittest
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panels as p


class GrowthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current, cls.bank = p.load()
        cls.expected = {
            "copd": (
                529,
                194,
                42,
                3,
                3,
                14,
                8,
                ["ibrutinib", "sunitinib", "everolimus"],
                "nitazoxanide",
            ),
            "osteo": (
                329,
                115,
                23,
                3,
                1,
                3,
                1,
                ["bortezomib", "sunitinib", "ibrutinib"],
                "vemurafenib",
            ),
            "alz": (
                193,
                65,
                34,
                4,
                6,
                9,
                2,
                ["sunitinib", "everolimus", "mitoxantrone", "mycophenolate mofetil"],
                "amoxapine",
            ),
        }[p.SITE]

    def test_frozen(self):
        with contextlib.redirect_stdout(io.StringIO()):
            p.run(True)

    def test_coverage(self):
        counts, external, old, flags, two, n, half, names, excluded = self.expected
        rows = p.unique(p.read("coverage.csv"))
        self.assertEqual(set(self.current), set(rows))
        self.assertEqual(len(rows), counts)
        self.assertEqual(sum(bool(v["screens"]) for v in rows.values()), external)
        prior = [r for r in rows.values() if r["current_plan"]]
        self.assertEqual(len(prior), old)
        marked = [r["name"] for r in prior if r["warnings_near_plan"]]
        self.assertCountEqual(marked, names)
        self.assertEqual(len(marked), flags)
        self.assertEqual(
            sum(
                r["current_plan"] == "both levels covered"
                and not r["warnings_near_plan"]
                for r in prior
            ),
            two,
        )
        self.assertEqual(
            {r["name"] for r in p.read("warnings.csv") if r["kind"] == "planned"},
            set(names),
        )
        self.assertEqual(
            [r["name"] for r in rows.values() if r["other_study_or_parent_review"]],
            [excluded],
        )
        new = p.unique(p.read("proposed.csv"))
        self.assertEqual(len(new), n)
        self.assertEqual(sum(int(v["halved"]) for v in new.values()), half)
        self.assertEqual(set(new), {k for k, r in rows.items() if r["new_panel"]})
        self.assertFalse(new.keys() & {r["key"] for r in prior})

    def test_noninterchangeable(self):
        r = {
            "screen": "legacy",
            "dose": 1,
            "n_ptc": 30,
            "n_net": 30,
            "ptc": 95,
            "net": 72,
            "lung_ptc": None,
            "lung_net": 83,
        }
        self.assertEqual(p.state(r), p.WARNING)
        self.assertEqual(p.state(dict(r, net=80)), p.KEPT)
        self.assertEqual(p.state(dict(r, net=80), lung=True), p.MISSING_LEVEL)
        self.assertEqual(p.state(dict(r, n_net=29)), p.MISSING_LEVEL)
        self.assertEqual(p.outcome(None, 78), p.WARNING)
        self.assertEqual(p.outcome(80, None), p.MISSING_LEVEL)
        self.assertIsNone(p.closest([r], 0.499))
        self.assertEqual(p.closest([dict(r, dose=4), r], 2), r)
        self.assertEqual(
            p.state(dict(r, screen="CTRP", n_ptc=100, bone_ptc=66), bone=True),
            p.WARNING,
        )
        raw = {s: [] for s in (*p.SCREENS, p.PRISM, p.OLD)}
        raw["legacy"] = [dict(r, net=98, lung_ptc=92)]
        report = p.match({"high_uM": 2, "low_uM": 0.5}, raw)[0]
        self.assertTrue(report["one_reading_reused"])
        self.assertFalse(report["two_distinct"])
        self.assertEqual(report["check"], p.MISSING_LEVEL)
        raw["legacy"] = [r]
        report = p.match({"high_uM": 1, "low_uM": 0.1}, raw)[0]
        self.assertEqual(report["check"], p.WARNING)

    def test_no_reuse_or_imputation(self):
        gene = p.resolve.profiles()
        for panel in p.read("proposed.csv"):
            key = panel["key"]
            self.assertEqual(self.current[key]["result"], p.MISSING)
            self.assertFalse(panel["conflicts"] or panel["parent_review"])
            self.assertEqual(panel["study_check"], "1")
            a, b = (float(panel[k + "_uM"]) for k in ("high", "low"))
            self.assertGreaterEqual(a, 2 * b)
            self.assertLessEqual(a, min(10, float(panel["peak_low"])))
            for point in (a, b):
                self.assertFalse(p.conflicts(self.bank[key], point))
                (v,) = [
                    r for r in self.bank[key][panel["screen"]] if r["dose"] == point
                ]
                self.assertEqual(p.observed(v), p.KEPT)
            for ref in p.read("media_limits/sources.csv"):
                if ref["key"] == key:
                    lo, hi = float(ref["free_min_uM"]), float(ref["free_max_uM"])
                    self.assertLessEqual(a, lo)
                    self.assertTrue(p.allowed((a, b), gene[key], lo, hi))
        self.assertFalse(p.allowed((0.1, 0.01), [{"dose": 0.02}], 0.2, 0.2))
        self.assertFalse(p.allowed((0.1, 0.01), [{"dose": 0.11}], 0.1, 0.2))

    def test_repeats_and_benchmark(self):
        comparisons = p.read("match.csv")
        for item in p.read("benchmark.csv"):
            if item["distance"] != "within twofold" or item["field"] != "ptc":
                continue
            actual = [v for v in comparisons if v["screen"] == item["screen"]]
            self.assertEqual(len(actual), int(item["observations"]))
            self.assertEqual(
                sum(
                    int(item[x])
                    for x in ("only_prism", "only_other", "neither", "both_warn")
                ),
                len(actual),
            )
            self.assertGreater(int(item["only_other"]), 0)
            if item["screen"] == p.OLD:
                self.assertTrue(all(float(v["fold"]) == 1 for v in actual))
                self.assertLess(
                    float(item["agreement"]), float(item["always_no_warning"])
                )
            else:
                self.assertGreater(
                    float(item["agreement"]), float(item["always_no_warning"])
                )
        self.assertTrue(all(r["excluded_extremes_change"] == "0" for r in comparisons))

    @unittest.skipUnless(p.BONE, "Bone study only")
    def test_azacitidine(self):
        rows = p.read("same_lines.csv")
        self.assertEqual(len(p.unique(rows, "normalized")), 31)
        self.assertEqual(len(p.unique(rows, "row_name")), 31)
        for field, below, value in [
            ("MTS010", 8, 99.33),
            ("HTS002", 29, 31.38),
            ("M_PTC", 31, 31.21),
        ]:
            points = [float(x[field]) for x in rows]
            self.assertEqual(sum(x < 80 for x in points), below)
            self.assertAlmostEqual(median(points), value, places=2)
        group = [r for r in p.read("aza_ctrp.csv") if float(r["dose"]) == 8.3]
        self.assertEqual(len(group), 669)
        self.assertAlmostEqual(median(float(x["pct"]) for x in group), 102.8)
        (val,) = [float(x["pct"]) for x in group if x["ccl_name"] == "THP1"]
        self.assertAlmostEqual(val, 66.23)
        selected = [
            r
            for r in p.read("pairs.csv")
            if r["name"] == "azacitidine"
            and r["kind"] == "original"
            and r["gene_and_growth"] == "both clear"
        ]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["any_warning_nearby"], "CTRP|earlier PRISM|legacy")
        self.assertEqual(
            self.current[selected[0]["key"]]["result"], "Depends on the study"
        )


if __name__ == "__main__":
    unittest.main()
