"""Integration regression tests for reviewed arm mappings and alternative interpretations."""

import unittest

import pandas as pd

from adjudicate import HERE, analysis, arms, get, specs, summary


class TrialAudit(unittest.TestCase):
    def setUp(self):
        self.source = {
            "classes": [
                {
                    "categories": [
                        {
                            "measurements": [
                                {"groupId": "OG001", "value": "3"},
                                {"groupId": "OG000", "value": "2"},
                            ]
                        }
                    ]
                }
            ],
            "denoms": [
                {
                    "counts": [
                        {"groupId": "OG000", "value": "80"},
                        {"groupId": "OG001", "value": "81"},
                    ]
                }
            ],
            "analyses": [
                {
                    "groupIds": ["OG000", "OG001"],
                    "paramValue": "1",
                    "ciPctValue": "90",
                    "ciLowerLimit": "0.1",
                    "ciUpperLimit": "1.9",
                    "pValue": "0.066",
                }
            ],
        }

    def test_arms(self):
        z = summary(self.source, "N", "10", "3/2")
        self.assertEqual((z["active_n"], z["placebo_n"]), (81, 80))
        self.assertRaises(ValueError, summary, self.source, "N", "01", "3/2")
        self.assertRaises(ValueError, get, [{"x": 1}, {"x": 1}], "x", 1)
        self.assertEqual(arms("EG", "12"), ["EG001", "EG002"])

    def test_interval(self):
        z = analysis(self.source, "N", "10", "0", {}, None)
        self.assertEqual(z["lower95"], "")
        self.assertIn("90%", z["not_tested_as_95_or_p"])
        self.assertRaises(ValueError, analysis, self.source, "N", "20", "0", {}, None)
        self.assertRaises(
            ValueError, analysis, self.source, "N", "10", "paper", {}, None
        )
        self.source["analyses"][0]["pValueComment"] = "1-sided"
        self.assertRaises(ValueError, analysis, self.source, "N", "10", "0", {}, None)

    def test_plan(self):
        plan = specs()
        self.assertEqual(len(plan), 50)
        self.assertEqual(plan["NCT00606684"][:2], ("50", "4"))
        x = pd.read_csv(HERE / "papers.csv")
        self.assertEqual(set(x.trial), {n for n, p in plan.items() if p[1] == "paper"})
        self.assertEqual(len(x), 7)

    def test_special_results(self):
        d = pd.read_csv(HERE / "adjudicated.csv", keep_default_na=False).set_index(
            "trial"
        )
        if "NCT00430300" in d.index:
            b = d.loc["NCT00430300"]
            self.assertEqual(b.p, "")
            self.assertEqual(b.interval_type, "credible")
            self.assertIn("0.0009", b.not_tested_as_95_or_p)
            self.assertEqual(b.active_n, 29)
            self.assertEqual(d.loc["NCT04039113", "p"], "0.2085")
            self.assertEqual(d.loc["NCT02105948", "active_safety_n"], 417)
        elif "NCT00679627" in d.index:
            self.assertEqual(d.loc["NCT01428453", "first_coding"], "fail")
            self.assertEqual(d.loc["NCT01428453", "outcome"], "pass")
            self.assertEqual(d.loc["NCT00930059", "outcome"], "unknown")
            self.assertEqual(d.loc["NCT03828747", "active_n"], 102)
            self.assertEqual(d.loc["NCT00762411", "active_serious"], 92)
        else:
            self.assertEqual(d.loc["NCT03512262", "lower95"], "")
            self.assertEqual(d.loc["NCT01575834", "active_serious"], 344)
