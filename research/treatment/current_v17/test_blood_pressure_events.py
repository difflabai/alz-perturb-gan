"""Ensure a registry match, a recorded zero and a blank term stay distinct."""

import copy
import unittest

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_events as b
require_local(b)
a = b.a


class Comparison(unittest.TestCase):
    def test_screen(self):
        self.assertEqual(
            a.names(
                {"interventions": ["candesartan cilexetil", "amlodipine"]},
                [{"title": "candesartan"}],
            ),
            ["amlodipine", "candesartan cilexetil"],
        )
        self.assertEqual(
            a.names({}, [{"title": "notlosartan and chlorthalidone"}]),
            ["chlorthalidone"],
        )
        q = a.frozen()
        self.assertEqual(q.trial.nunique(), 5)
        self.assertEqual(len(q), 6)
        self.assertEqual(set(q["second"]), {"hydrochlorothiazide", "placebo"})
        self.assertEqual(q["first"].eq("candesartan cilexetil").sum(), 2)
        self.assertEqual(q["first"].eq("telmisartan").sum(), 2)
        g = b.read(b.P / "review.csv")
        self.assertEqual(len(g), 12 if b.D == "osteo" else 19)
        self.assertEqual(g[g.primary].kept.sum(), 0)

    def test_specificity(self):
        self.assertEqual(b.terms("  " + b.EXACT.upper() + " "), "exact")
        self.assertEqual(b.terms("subcutaneous emphysema"), "")
        self.assertEqual(b.terms("emphysematous pyelonephritis"), "")
        for term in {
            "copd": ["emphysema", "COPD with exacerbation", "Chronic bronchitis"],
            "osteo": [
                "Femoral neck fracture",
                "Fracture of hip",
                "Pelvic fracture",
                "spinal compression fracture",
                "fall",
            ],
            "alz": ["Memory impairment", "Dementia Alzheimer's type", "Amnesia"],
        }[b.D]:
            self.assertEqual(b.terms(term), "related")

    def test_measurement(self):
        x = {
            "first": "x",
            "second": "y",
            "category": "exact",
            "first_events": 2,
            "first_n": 1000,
            "second_events": 5,
            "second_n": 1000,
        }
        u = b.measure("x", x)
        self.assertAlmostEqual(u["difference"], -3)
        self.assertTrue(u["low"] < 0 < u["high"])
        self.assertEqual(u["point"], "x")
        self.assertEqual(
            b.measure("x", {**x, "first_events": 0, "second_events": 0})["point"], "tie"
        )
        self.assertEqual(b.measure("x", {**x, "second_events": ""})["point"], "unknown")
        self.assertEqual(
            b.measure("x", {**x, "first_events": 0, "first_n": 0})["point"], "unknown"
        )
        for f in [
            {"first_events": 1001},
            {"first_events": 0.4},
            {"first_events": -1},
            {"category": "absent"},
        ]:
            with self.assertRaises(ValueError):
                b.measure("x", dict(x, **f))

    def test_trial(self):
        g = a.frozen().query("trial=='NCT00153062'")
        groups = [
            {"id": row[k + "_id"], "title": row[k + "_arm"]}
            for row in g.to_dict("records")
            for k in ("first", "second")
        ]

        def case():
            return {
                "protocolSection": {
                    "identificationModule": {"nctId": "NCT00153062"},
                    "statusModule": {
                        "lastUpdatePostDateStruct": {"date": g.updated.iloc[0]}
                    },
                },
                "resultsSection": {
                    "adverseEventsModule": {
                        "eventGroups": copy.deepcopy(groups),
                        "seriousEvents": [
                            {
                                "term": b.EXACT,
                                "stats": [
                                    {
                                        "groupId": v["id"],
                                        "numAffected": i,
                                        "numEvents": i + 70,
                                        "numAtRisk": 100,
                                    }
                                    for i, v in enumerate(groups)
                                ],
                            }
                        ],
                    }
                },
            }

        rows = list(b.one(case(), g))
        hits = [r for r in rows if r["category"] == "exact"]
        self.assertEqual([r["first_events"] for r in hits], [0, 2])
        self.assertEqual([r["second_events"] for r in hits], [1, 3])
        blanks = [r for r in rows if r["category"] == "absent"]
        self.assertEqual(len(blanks), 2)
        self.assertFalse(any(x["first_events"] for x in blanks))
        for field in ("trial", "updated", "first_id", "second_arm"):
            with self.assertRaises(ValueError):
                list(b.one(case(), g.assign(**{field: "bad"})))
        bad = case()
        stat = bad["resultsSection"]["adverseEventsModule"]["seriousEvents"][0]["stats"]
        stat.append(stat[0])
        with self.assertRaises(ValueError):
            list(b.one(bad, g))

    @unittest.skipUnless(b.LOCK.exists(), "All calls required")
    def test_locked(self):
        b.run(True)
        x = b.read(b.P / "events.csv")
        self.assertEqual(len(x[x.kind == "overall"]), 12)
        self.assertTrue(x.loc[x["second"].eq("placebo"), "model"].eq("unscored").all())
        self.assertTrue(x.loc[x.category == "absent", "difference"].eq("").all())


if __name__ == "__main__":
    unittest.main()
