"""Check the shared chart, table and README contract without an inference run."""

import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import figures
from build import Anchors, study
from charts import bars

ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    def test_all_chart_views_use_the_same_rows(self):
        site = (ROOT / "docs/index.html").read_text()
        for name, chart in (
            ("candidates", figures.candidates()),
            ("people", figures.people()),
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
        names = ("candidates.svg", "people.svg")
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


if __name__ == "__main__":
    unittest.main()
