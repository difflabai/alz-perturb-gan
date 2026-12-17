"""Regression checks on exposure, overlap and duplicate evidence."""

import itertools
import math
import unittest
from types import SimpleNamespace

import display as page
from compare import assess, denominator, evaluate, prev, reviewed, unique
from screen import ITEM, convert, idx, reported, unit_name
from thresholds import group, index, read


class Checks(unittest.TestCase):
    def test_units(self):
        self.assertEqual(reported("1,500.0"), 1500)
        for s in ["0,55", "<5", "2,6", "--", "NA", "15%", "5 mg", "inf", "1,2,3"]:
            self.assertIsNone(reported(s))
        for u in ["ng/mL/mg", "ng/mL/kg", "ng*hr/mL", "mg", "nmol/h", "%"]:
            self.assertEqual(unit_name(u), "")
        for u, v in [
            ("pg/mL", 2000000),
            ("ng/mL", 2000),
            ("ug/L", 2000),
            ("ug/mL", 2),
            ("mg/L", 2),
            ("nm", 10000),
        ]:
            self.assertAlmostEqual(convert(v, unit_name(u), 200), 10)
        with self.assertRaises(ValueError):
            convert(1, "", 200)

    def test_visit(self):
        row = {
            "trial": "NCT01808326",
            "arm": "OG001",
            "period": "Cmax, n=6,4",
            "block_n": "",
            "total_n": "7",
        }
        self.assertEqual(denominator(row), (4, "label"))
        with self.assertRaises(ValueError):
            denominator({**row, "block_n": "2"})
        with self.assertRaises(ValueError):
            denominator({**row, "total_n": "1"})

    def test_intervals(self):
        fake = lambda a: SimpleNamespace(
            dose=a,
            score=a,
            pg_score=a,
            direct=a != 3,
            particle=a != 3,
            agree=a != 3,
            growth="clear",
            plates=2,
        )
        d = {k: fake(k) for k in [1, 1.5, 2, 3, 4]}
        self.assertEqual(assess(d, 0, 1.99), "none")
        self.assertEqual(assess(d, 1.5, 1.99), "one")
        self.assertEqual(assess(d, 1.99, 2), "depends")
        self.assertEqual(assess(d, 2, 2), "pair")
        self.assertEqual(
            [(x["low"], x["high"], x["agree"]) for x in evaluate(d, 2, 4)],
            [(1, 2, prev.POSSIBLE), (1.5, 3, prev.FAIL), (2, 4, prev.POSSIBLE)],
        )
        for a, b in [(1, 0), (1, math.nan), (0, math.inf), (-1, 2)]:
            with self.assertRaises(ValueError):
                assess(d, a, b)
        with self.assertRaises(ValueError):
            unique([{"k": 0}] * 2, lambda v: v["k"])

    def test_counts(self):
        x = reviewed()
        self.assertEqual(len(x), len(unique(x, lambda r: idx(r, ITEM))))
        x = [r for r in x if r["use"] == "group"]
        self.assertTrue(all(r["n"] >= 2 for r in x))
        self.assertTrue(
            all(0 <= r["free_min"] <= r["free_max"] <= r["total"] for r in x)
        )
        r = read("medicines.csv")
        d = read("lists.csv.gz")
        self.assertEqual(len(d), 528)
        self.assertEqual(
            {frozenset((q["left"], q["right"])) for q in d},
            {frozenset(q) for q in itertools.combinations(prev.lists(), 2)},
        )
        self.assertEqual(sum(int(q["resolved"] == "True") for q in d), 0)
        self.assertEqual(
            [
                len(r),
                len(read("targets.csv")),
                len(group(x)),
                len(x),
                len({q["trial"] for q in x}),
                sum(int(q["pairs"]) for q in r),
                len(page.PAIR),
                len(page.NEW),
                len(page.KEEP),
                sum(q["previous"] == "True" for q in r),
                sum(int(q["removed"]) > 0 for q in d),
            ],
            page.STORY["counts"],
        )
        self.assertEqual(sum(int(q["any_either"]) for q in r), 0)
        self.assertTrue(all(q["individual"] == q["individual_miss"] for q in r))

    def test_concrete_examples(self):
        meds = index(read("medicines.csv"), "name")
        if prev.STUDY == "copd":
            c = meds["chlorambucil"]
            self.assertEqual(
                [
                    c[k]
                    for k in [
                        "pairs",
                        "groups",
                        "lower95_groups",
                        "lower95_pair",
                        "half",
                    ]
                ],
                ["1", "5", "5", "0", "0"],
            )
            [a] = [
                v
                for v in reviewed()
                if v["name"] == "chlorambucil" and v["reported"] == "884.046"
            ]
            self.assertAlmostEqual(a["lower95"], 679.823 * 0.01 / 304.22)
            self.assertEqual(a["n"], 4)
            self.assertEqual(meds["melphalan"]["large_repeated_half"], "2")
        elif prev.STUDY == "osteo":
            self.assertEqual(meds["palbociclib"]["new"], "False")
            self.assertEqual(meds["palbociclib"]["pairs"], "12")
            self.assertEqual(meds["tizanidine"]["repeated"], "0")
            self.assertEqual(meds["acalabrutinib"]["large_repeated_half"], "1")
        else:
            m = meds["metformin"]
            self.assertEqual(
                [
                    m[k]
                    for k in [
                        "first",
                        "first_studies",
                        "groups",
                        "first_salt",
                        "first_half",
                        "pairs",
                    ]
                ],
                ["35", "15", "59", "19", "1", "0"],
            )
            self.assertEqual(meds["vandetanib"]["dependent"], "20")
            self.assertEqual(page.PAIR, set())


if __name__ == "__main__":
    unittest.main()
