"""Regression and boundary tests for exposure and missing-reading arithmetic."""

import itertools
import unittest
from math import nextafter

import human
import recheck as b

study = b.STUDY


def value(*x):
    return x[["copd", "osteo", "alz"].index(study)]


class Checks(unittest.TestCase):
    def test_cost(self):
        # Independent check using the former two-step definition at and just below each level.
        for counts in itertools.product(range(4), repeat=4):
            y = {v: c for v, c in zip([0.1, 0.2, 0.25, 0.6], counts) if c}
            for cap in [0, 0.19, 0.2, 0.21, 0.25, 0.49, 0.5, 0.6, 1]:
                best = 4
                for upper in [cap, 0] + [
                    z for x in y for z in (x, nextafter(x, 0)) if z <= cap
                ]:
                    a = sorted((x for x in y if x <= upper), reverse=True)
                    pair = a[:1]
                    if pair:
                        pair += [t for t in a if t <= pair[0] / 2][:1]
                    best = min(best, 4 - sum(min(2, y[v]) for v in pair))
                self.assertEqual(best, b.required(y, cap)[0])
        self.assertIsNone(b.required({1: 1}, None))
        self.assertRaises(ValueError, b.required, {}, -1)

    def test_units(self):
        for v, unit in [
            (1, "uM"),
            (1000, "nM"),
            (400, "ng/mL"),
            (400000, "pg/mL"),
            (0.4, "ug/mL"),
            (400, "ug/L"),
        ]:
            self.assertAlmostEqual(human.scale(v, unit, 400), 1)
        self.assertRaises(ValueError, human.scale, 0, "uM", None)
        self.assertRaises(ValueError, human.scale, 1, "ng/mL", 0)
        self.assertRaises(KeyError, human.scale, 1, "mg/mL", 400)
        self.assertEqual(b.triple(".4,.1,.6"), (0.4, 0.1, 0.6))
        self.assertEqual(b.triple(".1"), (0.1, 0.1, 0.1))
        for invalid in ["nan", "-.1", "0,.1,.2", ".2,.1,2", ".1,.1"]:
            self.assertRaises(ValueError, b.triple, invalid)
        w = {
            "key": "X",
            "kind": "upper only",
            "fraction": "",
            "statistic": "quantification limit",
        }
        self.assertLess(human.comparisons(w, 0.6, {})[0][2], 0.6)
        w.update(kind="study fraction", fraction=".1")
        self.assertRaises(ValueError, human.comparisons, w, 0.6, {})

    def test_evidence(self):
        groups = b.local("groups.csv")
        self.assertEqual(len(groups), value(37, 42, 4))
        self.assertTrue(
            all(row[v + "_passes"] == b.NONE for row in groups for v in b.r.VIEWS)
        )
        for name, n, expected in [
            ("ambrisentan", 4, 1),
            ("suvorexant", 4, 0),
            ("riociguat", 8, 0),
        ]:
            subset = [
                x
                for x in groups
                if x["name"] == name and x["basis"].endswith("estimate")
            ]
            if (
                study == "alz"
                or study == "osteo"
                and name == "riociguat"
                and not subset
            ):
                continue
            self.assertEqual(len(subset), n)
            self.assertEqual(sum(int(row["profile_pairs"]) for row in subset), expected)
        if study != "alz":
            stress = b.local("sensitivity.csv")
            at = [
                e
                for e in stress
                if e["basis"] == "reference estimate" and e["view"] == "profile"
            ]
            for row in at:
                if row["code"] == "TI1" and row["scale"] == "1.0":
                    self.assertEqual(
                        row["pair_possible"] == "True", row["mass"] == "reported mass"
                    )
                if row["code"] == "AM4":
                    self.assertAlmostEqual(
                        float(row["source_value_needed"]), 0.02849 * 378.428 / 0.012
                    )
                    self.assertEqual(row["source_units"], "ng/mL")
                    self.assertEqual(
                        row["pair_possible"] == "True", row["scale"] == "1.0"
                    )
        if study == "osteo":
            pod = next(x for x in groups if x["code"] == "PO1")
            self.assertEqual(
                (pod["profile_pairs"], pod["wells_pairs"], pod["plate_min"]),
                ("0", "1", "1"),
            )
        self.assertTrue(
            all(
                row["direct"] != b.r.POSSIBLE and row["particle"] != b.r.POSSIBLE
                for row in b.local("group_pairs.csv")
            )
        )

    def test_coverage(self):
        drugs = b.local("drugs.csv")
        links = [x for x in drugs if int(x["usable"])]
        self.assertEqual(len(drugs), b.ARCHIVE[study])
        self.assertEqual(len(links), value(247, 157, 93))
        self.assertTrue(all(int(x["exact"]) for x in links))
        for v in b.r.VIEWS:
            for ref in ("earlier", "other"):
                for code in ("direct", "particle", "agree"):
                    self.assertTrue(
                        all(x[f"{v}_{ref}_{code}_passes"] == b.NONE for x in links)
                    )
            self.assertEqual(
                sum(x[v + "_changed"] == "True" for x in links),
                value(34, 29, 1) if v == "profile" else value(42, 32, 1),
            )
        gaps = b.local("gaps.csv")
        self.assertEqual(len(gaps), value(85, 39, 28))
        self.assertEqual(
            sum(int(x["floor_readings"]) for x in gaps), value(140, 37, 76)
        )
        self.assertTrue(
            all(
                x[v + "_" + code + "_passes"] in (b.NONE, b.UNLINKED)
                for x in gaps
                for v in b.r.VIEWS
                for code in b.CODES
            )
        )
        self.assertEqual(sum(bool(x["comparison"]) for x in gaps), value(0, 3, 4))
        self.assertTrue(
            all(
                not row["comparison"]
                or not int(row["wells_pairs"])
                or row["name"] in ["adenosine", "podofilox"]
                for row in gaps
            )
        )
        self.assertTrue(
            all(
                not x["minimum_readings"]
                or x["floor_readings"] == x["minimum_readings"]
                for x in gaps
            )
        )

    def test_plans(self):
        plans = b.local("plans.csv")
        self.assertEqual(sum(v["status"] == "Kept" for v in plans), value(5, 2, 9))
        changed = [x for x in plans if x["status"] == "Other levels"]
        self.assertEqual([x["name"] for x in changed], value([], [], ["lidocaine"]))
        if changed:
            p = changed[0]
            self.assertLess(float(p["alternative_need"]), float(p["lowest"]))
            self.assertLess(float(p["previous_high"]), float(p["lowest"]))
            self.assertGreater(float(p["previous_need"]), float(p["lowest"]))


if __name__ == "__main__":
    unittest.main()
