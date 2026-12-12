import json
import os
import unittest
from pathlib import Path

from picasso import TITLES, comparison, extract, index, reorder, risk


class TestPicasso(unittest.TestCase):
    def test_direction_and_missing_covariance(self):
        d = comparison(
            {"value": "-0.05", "spread": "0.118"},
            {"value": "0.19", "spread": "0.114"},
            -1,
        )
        self.assertAlmostEqual(d["benefit"], 0.24)
        self.assertLess(d["wide_lo"], d["independent_lo"])
        self.assertGreater(d["rounding_inclusive_hi"], d["wide_hi"])
        self.assertAlmostEqual(d["min_se"], 0.004)
        self.assertAlmostEqual(d["max_se"], 0.232)

    def test_tie_is_not_positive(self):
        a = {"value": "1.5", "spread": ".5"}
        d = comparison(a, a, 1)
        self.assertIsNone(d["rho_must_exceed_for_positive_lower_bound"])
        self.assertEqual(d["benefit"], 0.0)

    def test_bound_with_rounding(self):
        d = comparison(
            {"value": "9.9", "spread": "1.67"}, {"value": "9.7", "spread": "1.63"}, 1
        )
        self.assertAlmostEqual(d["rounding_inclusive_hi"], 6.78748078883)
        self.assertGreater(d["rho_must_exceed_for_positive_lower_bound"], 0.998)

    def test_zero_reversible(self):
        d, e = risk(5, 85, 0, 86), risk(0, 86, 5, 85)
        self.assertAlmostEqual(d["lo"], -e["hi"])
        self.assertAlmostEqual(d["hi"], -e["lo"])
        self.assertGreater(d["lo"], 0)
        with self.assertRaises(ValueError):
            risk(8, 7, 0, 1)

    def test_identity(self):
        ids = index([{"id": j, "title": n} for j, n in enumerate(TITLES)])
        rows = [{"groupId": i} for i in (2, 1, 0)]
        self.assertEqual(reorder(ids, rows), rows[::-1])
        with self.assertRaises(ValueError):
            reorder(ids, [rows[1], rows[1], rows[2]])
        with self.assertRaises(ValueError):
            index([{"id": k, "title": TITLES[2]} for k in range(3)])

    def test_full_when_available(self):
        p = Path(os.environ.get("DATA", ".")) / "plasticity/NCT03817684.json"
        if not p.is_file():
            self.skipTest("Registry file not staged")
        doc = json.loads(p.read_bytes())
        frames = extract(doc)
        self.assertEqual(len(frames["scores"]), 12)
        self.assertEqual(len(frames["risks"]), 24)
        self.assertEqual(frames["scores"][0]["mg_twice_daily"], "25")
        r = doc["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"][2]
        r["groups"].reverse()
        self.assertEqual(extract(doc), frames)
        r["denoms"][0]["counts"][1]["value"] = "85"
        with self.assertRaises(ValueError):
            extract(doc)
