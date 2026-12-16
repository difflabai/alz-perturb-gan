"""Independent checks on denominators, missing outcomes and changed comparisons."""

import re
import unittest
from collections import Counter

from scipy.stats import ttest_ind_from_stats

from effects import interval
from links import render
from mapping import HERE, IDS, ROOT, STUDY, check_sources, read

DATA = {
    "copd": (529, 383, 327, 129, 107, 13, 106, 12, 0, 0, 33, 6, 2, 77),
    "osteo": (329, 18, 17, 3, 3, 3, 3, 3, 0, 0, 35, 4, 2, 31),
    "alz": (193, 114, 111, 29, 28, 14, 27, 13, 6, 5, 1, 0, 1, 44),
}


def csv(name):
    return read(HERE / (name + ".csv"))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        check_sources()
        cls.allrows = csv("protocols")
        cls.selected = [r for r in cls.allrows if r["included"] == "1"]
        cls.panel = {r["key"]: r for r in read(ROOT / "common_levels/current.csv")}
        cls.expected = DATA[STUDY]

    def test_distinct_trials(self):
        p = self.allrows
        q = self.selected
        self.assertEqual(len(p), len({(r["trial"], r["key"]) for r in p}))
        self.assertEqual(
            q, [r for r in p if r["result_posted"] == r["parallel_randomized"] == "1"]
        )
        self.assertEqual(
            (
                len(self.panel),
                len(p),
                len({r["trial"] for r in p}),
                len(q),
                len({r["trial"] for r in q}),
                len({r["key"] for r in q}),
            ),
            self.expected[:6],
        )
        self.assertEqual(
            {r["key"] for r in q}, {r["key"] for r in csv("matched") if r["trials"]}
        )

    def test_original_classification(self):
        for r in self.allrows:
            old = self.panel[r["key"]]
            self.assertEqual(
                (old["name"], old["result"], old["gap"], old["additional_gene_levels"]),
                (r["name"], r["lab"], r["gap"], r["new_levels"]),
            )
        missing = [r for r in self.selected if r["lab"] == "Too little data"]
        follow = [r for r in self.selected if r["new_levels"]]
        self.assertEqual(
            (
                len({r["trial"] for r in missing}),
                len({r["key"] for r in missing}),
                len({r["trial"] for r in follow}),
                len({r["key"] for r in follow}),
            ),
            self.expected[6:10],
        )
        self.assertTrue({r["trial"] for r in follow} <= set(IDS[STUDY]))

    def test_complete_source_inventory(self):
        sources = {r["trial"]: int(r["outcomes"]) for r in csv("sources")}
        self.assertEqual(set(sources), set(IDS[STUDY]))
        self.assertEqual(sources, Counter(r["trial"] for r in csv("outcomes")))
        self.assertEqual(
            set(sources) - {r["trial"] for r in self.selected},
            {"NCT01286077"} if STUDY == "osteo" else set(),
        )
        for r in csv("serious"):
            self.assertTrue(0 <= int(r["serious"]) <= int(r["at_risk"]))

    def test_uncertainty(self):
        with self.assertRaises(ValueError):
            interval(1, 0, 0, 10, 10)
        for r, raw in zip(csv("effects"), csv("values"), strict=True):
            self.assertEqual((r["trial"], r["measure"]), (raw["trial"], raw["measure"]))
            if r["method"] in ("combined", "raw", "visit", "baseline"):
                self.assertFalse(r["effect"] or r["lower95"] or r["upper95"])
            if r["method"] == "welch":
                a, b = map(float, [raw["active_value"], raw["control_value"]])
                x, y = map(float, [raw["active_spread"], raw["control_spread"]])
                m, n = map(int, [r["active_n"], r["control_n"]])
                self.assertAlmostEqual(float(r["effect"]), a - b)
                for lim in ("lower95", "upper95"):
                    p = ttest_ind_from_stats(
                        a - float(r[lim]), x, m, b, y, n, equal_var=False
                    ).pvalue
                    self.assertAlmostEqual(p, 0.05, places=6)

    def test_peaks(self):
        rows = csv("alternatives")
        self.assertEqual(len(rows), len({r["key"] for r in rows}))
        self.assertEqual(
            Counter(r["pair_at"] for r in rows),
            Counter(
                dict(
                    zip(
                        ["both", "first", "second", "neither"],
                        self.expected[10:],
                        strict=True,
                    )
                )
            ),
        )
        for r in rows:
            for i, src in enumerate(("primary", "alternative"), 1):
                high, low = r[f"high_{i}"], r[f"low_{i}"]
                if high:
                    self.assertLessEqual(float(high), float(r[src]))
                if low:
                    self.assertLessEqual(2 * float(low), float(high))
                self.assertEqual(
                    r[f"outcome_{i}"],
                    "RNA miss" if low else "one level" if high else "no level",
                )
                self.assertEqual(r[f"pg_{i}"], r[f"outcome_{i}"])
            self.assertEqual(r["outcome_between"], r["pg_between"])
        if STUDY != "alz":
            self.assertEqual({r["result"] for r in csv("pomalidomide")}, {"RNA miss"})

    def test_site(self):
        docs = ROOT.parents[1] / "docs"
        html = (docs / "index.html").read_text()
        self.assertEqual(
            (docs / "decisions.csv").read_bytes(),
            (ROOT / "exposure_gaps/current.csv").read_bytes(),
        )
        for file, download in (("protocols", "trials"), ("alternatives", "estimates")):
            self.assertEqual(
                (docs / (download + ".csv")).read_bytes(),
                (HERE / (file + ".csv")).read_bytes(),
            )
        # The expanded registry search has its own guide and covers all earlier trials.
        newer = read(ROOT / "direct_trials/medicines.csv")
        new_ids = {r["key"].lower() for r in newer}
        old_ids = {r["key"].lower() for r in self.selected}
        self.assertEqual(len(old_ids), self.expected[5])
        self.assertTrue(old_ids <= new_ids)
        self.assertEqual(html.count('data-trial="1"'), len(new_ids))
        guide = re.findall(r"direct_trials/GUIDE.md#(chembl\d+)", html)
        self.assertEqual(len(guide), len(set(guide)))
        self.assertEqual(set(guide), new_ids)
        self.assertEqual(html.count('data-changes="1"'), sum(self.expected[11:13]))
        index = render()
        self.assertEqual(index, (HERE / "LINKS.md").read_text())
        anchors = re.findall(r"clinical_overlap/LINKS.md#(chembl\d+)", html)
        self.assertEqual(len(anchors), len(set(anchors)))
        published = set(
            re.findall(r"^## (chembl\d+)$", index.lower(), flags=re.MULTILINE)
        )
        self.assertEqual(set(anchors) | old_ids, published)
        self.assertTrue(set(anchors) <= published)
        for r in self.selected:
            self.assertIn(r["registry"] + "?tab=results", index)

    def test_unreported_changes(self):
        rows = csv("within_person")
        daily = [r for r in rows if r["measure"].startswith("Daily")]
        self.assertTrue(
            all(float(r["lower95"]) < 0 < float(r["upper95"]) for r in daily)
        )
        self.assertAlmostEqual(
            min(float(r["minimum_margin_at_assumption"]) for r in daily),
            1.06037,
            places=5,
        )
        self.assertAlmostEqual(float(daily[0]["difference"]), 0.886364, places=6)
        thinking = {
            float(r["assumed_correlation"]): float(r["upper95"])
            for r in rows
            if r["measure"].startswith("ADAS")
        }
        self.assertTrue(thinking[0.9] > 0 > thinking[1])
        self.assertEqual(
            {r["trial"] for r in csv("outcomes")}
            - {r["trial"] for r in csv("effects")},
            {"NCT02947893", "NCT04464564"},
        )


if __name__ == "__main__":
    unittest.main()
