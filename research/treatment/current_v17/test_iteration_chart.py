"""Check that each display row covers exactly the original 20 slots."""

import csv
import gzip
import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import iteration_chart as chart


class ChartTests(unittest.TestCase):
    def test_counts(self):
        title, rows = chart.read_values()
        root = ET.fromstring(chart.render())
        rects = root.findall(".//{*}rect")
        self.assertEqual(len(rects), 1 + 3 + 20 * len(rows))
        for i, (_, p, u, _) in enumerate(rows):
            colors = [r.get("fill") for r in rects[4 + 20 * i : 24 + 20 * i]]
            self.assertEqual(
                [colors.count(r.get("fill")) for r in rects[1:4]], [p, u, 20 - p - u]
            )
        self.assertIn(title, chart.render())
        self.assertIn(f"kept {rows[1][-1]} of the first 20", chart.render())
        self.assertEqual(chart.DEST.read_text(), chart.render())

    def test_incomplete_outcomes(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            (folder / "decision.json").write_text(json.dumps({"advance": False}))
            with gzip.open(chart.HERE / "iteration/orders.csv.gz", "rt") as file:
                rows = list(csv.DictReader(file))
            for row in rows:
                if row["rule"] == "ParticleGAN" and row["subset"] == "Full":
                    row["failed"] = "21"
            with gzip.open(folder / "orders.csv.gz", "wt") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "outcome totals"):
                chart.read_values(folder)


if __name__ == "__main__":
    unittest.main()
