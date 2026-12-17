"""Guard denominators, target populations and independent units in the audit."""

import unittest
import xml.etree.ElementTree as ET

import compare
import display
from archive import ROOT, load, read, unique


class Comparisons(unittest.TestCase):
    def test_inputs(self):
        compare.run(True)
        display.verify()
        root = ET.fromstring(display.svg())
        self.assertEqual(root.get("viewBox"), "0 0 428 284")
        meds = unique(read("medicines.csv"), "key")
        plans = {
            r["key"] for r in read("../active_parent/plans.csv") if r["kept"] == "True"
        }
        self.assertEqual(plans, {k for k, v in meds.items() if int(v["kept_plans"])})
        self.assertFalse({k for k in plans if int(meds[k]["reviewed"])})
        self.assertFalse(
            {
                k
                for k, m in meds.items()
                if int(m["first_reviewed"]) and m["lab"] == "Too little data"
            }
        )
        old = unique(read("../parent_levels/current.csv"), "key")
        self.assertEqual(
            {k: v["lab"] for k, v in meds.items()},
            {k: v["result"] for k, v in old.items()},
        )

    def test_units(self):
        t = unique(read("trials.csv"))
        v = read("values.csv")
        group_ids = {(x["trial"], x["index"], x["category"], x["group"]) for x in v}
        self.assertEqual(len(v), len(group_ids))
        for x in t.values():
            if x["target"] == "1":
                self.assertEqual(x["coverage"], "Reviewed")
                self.assertTrue(x["treatments"] and x["eligibility"] and x["limits"])
                self.assertTrue(
                    any(s["trial"] == x["trial"] for s in read("serious.csv"))
                )
        for n, r in load().items():
            self.assertEqual(
                r["results"][t[n]["index"]]["title"].split(), t[n]["outcome"].split()
            )
        for r in read("serious.csv"):
            if r["serious_n"] and r["people_with_serious_event"]:
                self.assertLessEqual(
                    int(r["people_with_serious_event"]), int(r["serious_n"])
                )

        def measurements(n, idx, category):
            return [
                (x["value"], x["reported_n"])
                for x in v
                if x["trial"] == n
                and x["index"] == str(idx)
                and x["category"] == category
            ]

        if "NCT00563381" in t:
            self.assertEqual(
                measurements("NCT00563381", 5, "0.0"),
                [("262", "3707"), ("336", "3669")],
            )
            self.assertEqual(
                measurements("NCT01613326", 2, "1.0"),
                [("1.990", "290"), ("2.178", "285")],
            )
            self.assertEqual(t["NCT00674817"]["target"], "1")
            self.assertEqual(t["NCT00254566"]["target"], "0")
            self.assertEqual(t["NCT01691482"]["comparison"], "Sequence")
            self.assertEqual(
                sum(
                    x["target"] == "1" and x["model"] == "CROSSOVER" for x in t.values()
                ),
                11,
            )
        if "NCT02355821" in t:
            self.assertEqual(
                [p[1] for p in measurements("NCT00431444", 0, "2.0")], ["48", "47"]
            )
            self.assertEqual(
                measurements("NCT02355821", 3, "1.0"), [("-0.6", "57"), ("-1.2", "57")]
            )
            self.assertEqual(t["NCT00679939"]["target"], "0")
            self.assertEqual(t["NCT04157088"]["coverage"], "Excluded")
        if "NCT01451749" in t:
            self.assertEqual(t["NCT01451749"]["people"], "Memory impairment")
            self.assertEqual(
                measurements("NCT01451749", 2, "0.0"),
                [("0.96", "215"), ("1.18", "107")],
            )
            self.assertEqual(
                measurements("NCT01362686", 0, "0.0"),
                [("26", "67"), ("35", "66"), ("37", "63")],
            )
            self.assertEqual(t["NCT02407704"]["coverage"], "Excluded")
        if (ROOT / "binary.csv").is_file():
            for x in read("binary.csv"):
                self.assertEqual(t[x["trial"]]["model"], "PARALLEL")

    def test_intervals(self):
        self.assertEqual(
            compare.newcombe(262, 3707, 336, 3669), [-2.0901, -3.3407, -0.8446]
        )
        self.assertEqual(
            compare.newcombe(336, 3669, 262, 3707), [2.0901, 0.8446, 3.3407]
        )
        a, b, c = compare.newcombe(0, 57, 0, 57)
        self.assertEqual(a, 0)
        self.assertTrue(b < 0 < c)
        with self.assertRaises(ValueError):
            compare.newcombe(42, 40, 0, 15)
        self.assertFalse(compare.numeric("NA"))
        self.assertFalse(compare.numeric("NaN"))
        self.assertTrue(compare.numeric("0"))
        q = {"category": "0.0", "group": "A", "value": "1"}
        self.assertFalse(compare.shared([q, q]))
        self.assertFalse(compare.shared([q, {**q, "category": "1.0", "group": "B"}]))
        self.assertTrue(compare.shared([q, {**q, "group": "B"}]))
