"""Check the shared chart, table and README contract without an inference run."""

import csv
import json
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import explorer
import figures
from build import Anchors, study
from charts import bars, read

ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    def test_all_chart_views_use_the_same_rows(self):
        site = (ROOT / "docs/index.html").read_text()
        for name, chart in (
            ("search", figures.candidates()),
            ("methods", figures.methods()),
        ):
            with self.subTest(name=name):
                self.assertTrue((ROOT / "research/treatment" / chart.source).is_file())
                self.assertIn("research/treatment/" + chart.source, site)
                self.assertIn(chart.table(), site)
                svg = (ROOT / "docs" / f"{name}.svg").read_text()
                self.assertEqual(svg, chart.svg())
                image = ET.fromstring(svg)
                self.assertEqual(image.findtext("{*}title"), chart.title)
                description = image.findtext("{*}desc")
                table = ET.fromstring(chart.table())
                cells = [
                    tuple(c.text for c in row) for row in table.findall("tbody/tr")
                ]
                self.assertEqual(cells, chart.rows)
                for row in cells:
                    for cell in row:
                        self.assertIn(cell, description)

    def test_old_bookmarks_do_not_intercept_report_links(self):
        if study.LEGACY_REPORT:
            report, legacy = Anchors(), Anchors()
            report.feed((ROOT / "docs/index.html").read_text())
            legacy.feed((ROOT / "docs" / study.LEGACY_REPORT).read_text())
            self.assertEqual(report.ids & legacy.ids, set())

    def test_lead_and_secondary_charts(self):
        root = (ROOT / "README.md").read_text()
        study = (ROOT / "RESEARCH.md").read_text()
        treatments = (ROOT / "research/treatment/README.md").read_text()
        site = (ROOT / "docs/index.html").read_text()
        names = ("search.svg", "methods.svg")
        for name in names:
            self.assertEqual(site.count(f'src="{name}"'), 1)
            for doc in (root, study):
                self.assertEqual(doc.count(f"](docs/{name})"), 1)
        ordered = sorted(names, key=lambda name: site.index(f'src="{name}"'))
        for doc in (root, study):
            self.assertLess(doc.index(ordered[0]), doc.index(ordered[1]))
        self.assertIn(f"](../../docs/{ordered[1]})", treatments)

    def test_signed_bars_start_at_zero_and_never_clip(self):
        def plot(value):
            return bars(
                "Test",
                "Units",
                "test.csv",
                ("Item", "Score"),
                [("Item", value, str(value), True)],
                minimum=-2,
                maximum=2,
            )

        def bar(value):
            return ET.fromstring(plot(value).svg()).findall("{*}rect")[2]

        left, right = bar(-1), bar(1)
        self.assertEqual(left.get("width"), right.get("width"))
        self.assertAlmostEqual(
            float(left.get("x")) + float(left.get("width")), float(right.get("x"))
        )
        for value in (-3, 3, float("nan")):
            with self.assertRaises(ValueError):
                plot(value)


class MedicineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT / "research/treatment/repurpose"
        cls.lists = ROOT / "research/rounds/2026-12-15-products/picks.json"
        cls.picks = json.loads(cls.lists.read_text())
        cls.frozen = json.loads((cls.folder / "freeze.json").read_text())
        cls.summary = figures.study()
        cls.rows = explorer.listed()

    def test_product_selection_and_separation(self):
        ids = {r["key"] for r in self.rows}
        self.assertEqual(len(ids), self.summary["listed"])
        self.assertEqual({r["key"] for r in read("repurpose/products.csv")}, ids)
        pool = read("repurpose/universe.csv")
        self.assertEqual({r["key"] for r in pool if r["role"] == "listed"}, ids)
        targets = {r["family"] for r in pool if r["role"] in {"listed", "history"}}
        train = {r["family"] for r in pool if r["role"] == "fit"}
        self.assertTrue(train)
        self.assertTrue(train.isdisjoint(targets))
        self.assertEqual({r["key"] for r in read("repurpose/views.csv.gz")}, ids)

    def test_other_cells_replay(self):
        subprocess.run(
            [sys.executable, "-B", str(self.folder / "other_cells.py"), "--check"],
            check=True,
        )
        rows = read("repurpose/other_cells.csv")
        self.assertEqual(
            len(rows), {"copd": 2, "osteo": 4, "alz": 7}[self.summary["study"]]
        )
        both = {
            r["name"] for r in rows if r["target_call"] == r["earlier_call"] == "pass"
        }
        self.assertEqual(
            both,
            {"azacitidine", "decitabine"}
            if self.summary["study"] == "osteo"
            else set(),
        )

    def test_locked_predictions_and_all_selections(self):
        self.assertEqual(
            sha256(self.lists.read_bytes()).hexdigest(), self.frozen["picks_sha256"]
        )
        for path, digest in self.frozen["hashes"].items():
            self.assertEqual(
                sha256((self.folder / path).read_bytes()).hexdigest(), digest, path
            )
        ranks = [r for r in read("repurpose/rankings.csv") if r["role"] == "listed"]
        perf = {r["method"]: r for r in read("repurpose/performance.csv")}
        hits = {
            r["key"] for r in self.rows if float(r["target"]) > self.frozen["cutoff"]
        }
        self.assertEqual(len(hits), self.summary["passes"])
        self.assertEqual(set(self.picks), set(perf))
        for name, ids in self.picks.items():
            order = sorted(ranks, key=lambda r: (-float(r[name]), r["key"]))
            self.assertEqual(len(ids), 10, name)
            self.assertEqual([r["key"] for r in order[:10]], ids, name)
            self.assertEqual(int(perf[name]["hits"]), len(hits.intersection(ids)), name)

    def test_browser_csv_and_sort_orders(self):
        site = (ROOT / "docs/index.html").read_text()
        with (ROOT / "docs/medicines.csv").open(newline="") as f:
            downloads = list(csv.DictReader(f))
        self.assertEqual(len(downloads), len(self.rows))
        for r, export in zip(self.rows, downloads):
            self.assertEqual(export, {name: r[name] for name in export})
            self.assertIn(explorer.row(r), site)
            self.assertEqual(
                r["target_call"] == "pass", float(r["target"]) > self.frozen["cutoff"]
            )
            if not r["lower"]:
                self.assertEqual(r["two_doses"], "unknown")
        for field, label in explorer.RANKS.items():
            self.assertIn(label, site)
            ordered = sorted(downloads, key=lambda r: int(r[field]))
            self.assertEqual(
                [int(r[field]) for r in ordered], list(range(1, len(ordered) + 1))
            )
            self.assertEqual(
                [r["key"] for r in ordered[:10]], self.picks[explorer.METHOD[field]]
            )

    def test_in_range_and_replicate_counts(self):
        expr = read("repurpose/in_range.csv")
        self.assertTrue(all(float(r["pert_dose"]) <= float(r["unbound"]) for r in expr))
        counts = {r["key"] for r in expr if r["supported"] == "True"}
        self.assertEqual(
            counts,
            {
                r["key"]
                for r in expr
                if r["outcome"] == "pass" and r["growth"] == "clear"
            },
        )
        nearby = read("repurpose/nearby.csv")
        for f in (1.05, 1.10, 1.20):
            rows = [r for r in nearby if float(r["factor"]) == f]
            self.assertEqual({r["key"] for r in rows}, counts)
            for r in rows:
                self.assertEqual(
                    r["consistent"] == "True",
                    int(r["series"]) >= 2 and r["n"] == r["passing"],
                )
        matched = sum(
            r["supported"] == "True" and r["generated_supported"] == "True"
            for r in expr
        )
        self.assertEqual(
            (len(expr), len(counts), matched),
            {"copd": (582, 8, 8), "osteo": (428, 2, 2), "alz": (25, 3, 2)}[
                self.summary["study"]
            ],
        )

    def test_headline_has_a_measured_denominator(self):
        views = read("repurpose/views.csv.gz")
        if self.summary["study"] == "copd":
            entries = read("repurpose/mechanisms.csv")
            sets = [
                {
                    r["key"]
                    for r in entries
                    if r["gene"] == g and r["actionType"] == "INHIBITOR"
                }
                for g in ["MAP2K1", "MAP2K2"]
            ]
            self.assertEqual(*sets)
            group = sets[0]
            measured = {r["key"] for r in self.rows if r["lower"]}
            passed = {r["key"] for r in self.rows if r["two_doses"] == "pass"}
            self.assertEqual((len(group & measured), len(group & passed)), (5, 3))
            self.assertEqual((len(measured - group), len(passed - group)), (236, 1))
            self.assertTrue(
                all(
                    r["growth_10"] == "warning"
                    for r in self.rows
                    if r["key"] in group | passed
                )
            )
        elif self.summary["study"] == "osteo":
            series = read("repurpose/series.csv.gz")
            for drug, first in (("decitabine", 0.37), ("azacitidine", 3.33)):
                levels = [
                    float(r["pert_dose"])
                    for r in series
                    if r["series"] == "LJP008"
                    and r["name"] == drug
                    and float(r["rna"]) > self.frozen["cutoff"]
                ]
                self.assertAlmostEqual(min(levels), first)
        else:
            both = [r for r in views if r["joint"] and r["target_call"] == "pass"]
            self.assertEqual(sum(bool(r["joint"]) for r in views), 109)
            self.assertEqual(len(both), 8)
            self.assertTrue(all(float(r["ab42"]) > 0.8 for r in both))
            self.assertEqual(
                [r["name"] for r in views if r["joint"] == "True"], ["trifluoperazine"]
            )


if __name__ == "__main__":
    unittest.main()
