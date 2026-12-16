"""Check measurements, bounds, exclusions and the public lookup."""

import json
import unittest
import xml.etree.ElementTree as ET

import display
from assess import (
    IN,
    LABEL,
    NO,
    PAIR,
    UNK,
    YES,
    any_low,
    assessment,
    health,
    limits_of_comparison,
    merge,
    nearby,
)
from catalogue import BASE, read


def sample(level, y, flag="0"):
    return {"level_uM": str(level), "percent": str(y), "excluded": flag}


class GrowthTest(unittest.TestCase):
    def test_exclusion(self):
        self.assertEqual(health(sample(0.5, 76, "1")), UNK)
        self.assertEqual(health(sample(0.5, 20, "")), UNK)
        self.assertEqual(health(sample(0.5, 20, ""), True), YES)
        self.assertEqual(health(sample(0.5, 80)), NO)
        self.assertEqual(health(None), UNK)

    def test_nearest(self):
        self.assertIsNone(nearby([sample(0.4, 12)], 0.51))
        a, b = sample(0.4, 12), sample(0.8, 20)
        self.assertIs(nearby([a, b], 0.5), a)

    def test_dont_skip(self):
        s = [sample(0.1, 10), sample(0.3, 70, "1"), sample(1, 5)]
        self.assertEqual(any_low(s, pair=True), UNK)
        s[1]["excluded"] = "0"
        self.assertEqual(any_low(s, pair=True), YES)
        self.assertEqual(any_low(s, limit=0.2, pair=True), UNK)

    def test_two_distinct_levels(self):
        self.assertEqual(any_low([sample(1, 10), sample(1.9, 10)], pair=True), UNK)
        self.assertEqual(any_low([sample(1, 10), sample(2, 79)], pair=True), YES)

    def test_scope(self):
        seq = [sample(1, 93), sample(2, 24), sample(4, 40)]
        self.assertEqual(any_low(seq, 2, pair=True), NO)
        self.assertEqual(any_low(seq, 4, pair=True), YES)
        self.assertEqual(any_low(seq, None, pair=True), UNK)

    def test_unknown(self):
        self.assertEqual(merge([YES, NO]), UNK)
        self.assertEqual(merge([YES, UNK]), UNK)
        self.assertEqual(merge([]), UNK)
        self.assertEqual(merge([NO, NO]), NO)

    def test_bound(self):
        self.assertEqual(limits_of_comparison(["a", "b"], ["a", "c"], {"b": 1}), (0, 1))
        self.assertEqual(limits_of_comparison(["b", "a"], ["a", "b"], {}), (0, 0))

    def test_units(self):
        row = {
            "key": "k",
            "endpoint": "IC20",
            "material": "k",
            "parent": "k",
            "units": "ug ml-1",
            "value": "3",
            "level_uM": "",
            "parent_mass": 500,
            "relation": ">",
            "hold": "0",
        }
        x = assessment(row, {"k": (1, 5, "reviewed")})
        self.assertEqual(x["comparison_uM"], 6)
        self.assertEqual(x["exposure_check"], "above estimates")
        row["material"] = "other"
        self.assertIsNone(assessment(row, {})["comparison_uM"])

    def test_source(self):
        series = read("series.csv.gz")
        self.assertEqual(len(series), 5071)
        self.assertEqual(len({r["sid"] for r in series}), 461)
        self.assertEqual(len(read("submissions.csv")), 461)
        sub = read("substance_checks.csv")
        self.assertEqual(sum(r[PAIR] == YES for r in sub), 130)
        self.assertEqual({r[LABEL] for r in sub}, {NO})
        self.assertEqual(len([r for r in sub if r["archive"] == "missing"]), 189)

    def test_controls(self):
        seq = [r for r in read("series.csv.gz") if r["sid"] == "124950705"]
        self.assertGreater(float(seq[0]["percent"]), 100)
        self.assertLess(float(seq[-1]["percent"]), 0)
        self.assertEqual(any_low(seq, 0.054689, True), YES)
        self.assertEqual(display.MEDS["CHEMBL576982"][IN], NO)

    def test_no_transfer(self):
        rows = read("submissions.csv")
        bad = [r for r in rows if r["archive"] == "different structure"]
        self.assertTrue(bad)
        self.assertFalse(any(r["value"] for r in bad))

    def test_rankings(self):
        ranks = json.loads((BASE / "frozen.json").read_text())["pools"]["exact"]
        self.assertEqual(len(ranks["lists"]), 33)
        for ks in ranks["lists"].values():
            self.assertEqual(len(ks), 10)
            self.assertTrue(set(ks) <= set(ranks["pool"]))
            self.assertEqual(len(set(ks)), 10)
        for r in read("methods.csv"):
            self.assertEqual(
                sum(int(r[k]) for k in ("warnings", "no_warning", "unknown")), 10
            )

    def test_graph(self):
        ET.fromstring(display.svg())
        c = display.C
        self.assertEqual(c["present"] + c["extra"], c["matched"])
        self.assertEqual(c["flags"], len(display.FLAG))
        self.assertEqual(c["new"], len(display.NEW))
        self.assertEqual(c["assessed"] + c["unresolved"], len(display.MEDS))
        self.assertTrue(display.FLAG <= set(display.MEDS))
        self.assertTrue(display.EXTRA <= set(display.MEDS))
        self.assertTrue(all(display.note(k) for k in display.MEDS))
        self.assertEqual(display.note("none"), "")

    def test_compare(self):
        x = read("growth.csv")
        for r in x:
            if r["matched"]:
                a = float(r["prism_anchor"])
                b = float(r["matched"])
                self.assertLessEqual(max(a / b, b / a), float(r["max_ratio"]))
            if r["within"] == "1":
                self.assertLessEqual(
                    max(float(r[x]) for x in ("prism_anchor", "actual_max", "matched")),
                    float(r["low_peak"]),
                )
