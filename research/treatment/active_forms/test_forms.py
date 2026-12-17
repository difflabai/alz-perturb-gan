"""Regressions for identity, source, range boundaries, reuse, replication and lists."""

import math
import unittest
from xml.etree import ElementTree as ET

import display
from consequences import compare, count
from forms import read
from measure import amount, assessment, menu, pair, products, scale


class Forms(unittest.TestCase):
    def test_scale(self):
        for unit, val in [
            ("nM", 1000),
            ("uM", 1),
            ("ng/mL", 250),
            ("pg/mL", 250000),
            ("ug/L", 250),
            ("ug/mL", 0.25),
            ("mg/L", 0.25),
        ]:
            self.assertEqual(amount({"unit": unit, "mass": 250}, val), 1)
        with self.assertRaises(ValueError):
            amount({"unit": "uM"}, math.inf)
        with self.assertRaises(ValueError):
            amount({"unit": "uM"}, -1)
        s = {x["code"]: scale(x) for x in read("sources.csv")}
        self.assertAlmostEqual(s["MP1"]["free_max"], 2.29443, places=5)
        self.assertEqual(s["VP0"]["total_min"], "")
        self.assertEqual(s["CN1"]["usable"], 0)
        self.assertEqual(s["ES1"]["free_min"], "")
        self.assertEqual(s["CL1"]["usable"], 0)

    def test_boundaries(self):
        doses = [0.1, 0.2, 0.3, 1]
        self.assertEqual(pair(doses, 0.099), ("", ""))
        self.assertEqual(pair(doses, 0.1), (0.1, ""))
        self.assertEqual(pair(doses, 0.2), (0.2, 0.1))
        self.assertEqual(
            menu(doses, 0.21, 1), [(0.21, (0.2, 0.1)), (0.3, (0.3, 0.1)), (1, (1, 0.3))]
        )
        self.assertEqual(len(menu(doses, 1, 1)), 1)

    def test_compound(self):
        panel = {
            r["key"]: r["inchikey"] for r in read("../cell_functions/identities.csv.gz")
        }
        meds, entries = products()
        keys = {(r["key"], r["lab_key"]) for r in entries}
        for x in read("links.csv"):
            k = x["key"]
            if x["match"] == "exact":
                self.assertEqual(panel[x["lab_key"]], x["structure"])
                self.assertNotEqual(x["structure"], panel[k])
                self.assertIn((k, x["lab_key"]), keys)
            elif x["match"] == "connectivity only":
                self.assertEqual(x["lab_key"], "")
                self.assertTrue(x["alternatives"])
                for q in x["alternatives"].split("|"):
                    self.assertNotEqual(panel[q], x["structure"])
                    self.assertEqual(panel[q][:14], x["structure"][:14])
        self.assertEqual(set(meds), set(display.MED))
        self.assertEqual(len({r["code"] for r in entries}), len(entries))

    def test_plate_logic(self):
        a = {
            "plates": 1,
            "hit": 0,
            "pg_hit": 0,
            "growth": "clear",
            "threshold": 0.1,
            "pg_threshold": 0.1,
            "direct": 0,
            "particle": 0,
            "min_direct": 0,
            "max_direct": 0,
            "min_pg": 0,
            "max_pg": 0,
        }
        q = {1: a, 2: dict(a, plates=2, growth="unknown")}
        self.assertEqual(assessment(q, (2, 1))["repeat"], "")
        q[1]["plates"] = 2
        self.assertEqual(assessment(q, (2, 1))["repeat"], "miss")
        self.assertEqual(assessment(q, (2, 1))["growth"], "unknown")
        for r in q.values():
            r.update(hit=1, direct=0.2, max_direct=0.21, min_direct=0.1)
        self.assertEqual(assessment(q, (2, 1))["repeat"], "split")
        for r in q.values():
            r.update(min_direct=0.1001)
        self.assertEqual(assessment(q, (2, 1))["repeat"], "signal")

    def test_no_reuse(self):
        meds, _lists, _own, rows = count()
        self.assertEqual(len(rows), len(meds))
        self.assertEqual(len({r["key"] for r in rows}), len(meds))
        for r in rows:
            self.assertEqual(r["result"], meds[r["key"]]["result"])
            self.assertLessEqual(r["two_plates"], r["two_views"])
            self.assertLessEqual(r["two_views"], r["profile_groups"])
            self.assertLessEqual(r["two_views"], r["plates_groups"])
            if r["two_views"]:
                self.assertTrue(r["all_miss"])
        self.assertEqual(
            sum(t["gene"] == "1" or t["particle"] == "1" for t in read("windows.csv")),
            0,
        )

    def test_sensitivity(self):
        meds, lists, _, rows = count()
        summaries = compare(meds, lists, rows)
        self.assertEqual(len(summaries), 1584)
        for a, b, c in zip(
            summaries[:528], summaries[528:1056], summaries[1056:], strict=True
        ):
            self.assertLessEqual(a["unknown"], b["unknown"])
            self.assertLessEqual(b["unknown"], c["unknown"])
            self.assertEqual(a["could_differ"], c["could_differ"])
        for label in [
            "ParticleGAN",
            "Measured substitute",
            "ParticleGAN repeat",
            "Measured substitute repeat",
        ]:
            self.assertFalse(lists[label] & display.TWO)
        self.assertIn(display.STORY["subject"], ET.fromstring(display.svg())[0].text)


if __name__ == "__main__":
    unittest.main()
