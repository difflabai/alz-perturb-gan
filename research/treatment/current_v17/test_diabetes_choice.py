"""Stress the comparison rules on constructed examples before assessing the reserved rows."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import diabetes_eval as g
require_local(g, g.s, g.e, g.r)
r, e, s = g.r, g.e, g.s
i = r.i


def observations(first, second, key="t", prior=False, a=1, b=2):
    return {
        "trial": key,
        "term": g.FOCUS,
        "status": "complete",
        "a": a,
        "n": 100,
        "b": b,
        "m": 100,
        "previous": prior,
        "first": first,
        "second": second,
        "informative": bool(a or b),
    }


def arm():
    return SimpleNamespace(
        first_id="EG000+EG001",
        second_id="EG002",
        size=45,
        trial="T",
        previous=False,
        first=i.SGLT[0],
        second=i.DPP[0],
        groups=3,
        updated="2026-12-15",
        first_arm="F | G",
        second_arm="H",
    )


def module():
    return {
        "eventGroups": [
            {
                "id": "EG00" + str(k),
                "title": title,
                "seriousNumAffected": 2,
                "seriousNumAtRisk": 15,
            }
            for k, title in enumerate("FGH")
        ],
        "seriousEvents": [
            {
                "term": g.FOCUS,
                "stats": [
                    {"groupId": "EG00" + str(k), "numAffected": n, "numAtRisk": 15}
                    for k, n in enumerate([1, 2, 2])
                ],
            }
        ],
    }


def choices():
    ix = i.panel()
    values = np.array([1.0, -1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 0.0])
    methods = {(k, m): values for k in (*r.r.ARMS, *r.r.REF) for m in r.r.DECODERS}
    return r.output(ix, methods, r.a.frozen())[1]


class Direct(unittest.TestCase):
    def test_small_screen(self):
        self.assertEqual(len(r.a.frozen()), 11)
        self.assertEqual(r.a.frozen().previous.sum(), 5)
        self.assertEqual(len(r.PAIRS), 15)
        self.assertEqual(
            len(set(zip(r.a.frozen()["first"], r.a.frozen()["second"]))), 7
        )
        self.assertIn(i.PRIMARY, r.PAIRS)
        self.assertEqual(len(i.panel()), 8)

    def test_blank_picks(self):
        self.assertTrue(
            all(x["preferred"] == "tie" for x in r.preferences(np.zeros(8)))
        )
        with self.assertRaises(ValueError):
            list(r.preferences([0.0] * 6))
        with self.assertRaises(ValueError):
            list(r.preferences([np.nan] * 8))

    def test_equal_weight(self):
        values = [0.6, 0.6, 0.6, 0.6, 0.6, 0.7, 0.7, 0.7]
        c = list(r.preferences(values))
        self.assertEqual(len(c), 16)
        self.assertEqual(sum(v["primary"] for v in c), 1)
        self.assertEqual(c[-1]["preferred"], r.CLASS[1])
        self.assertAlmostEqual(c[-1]["margin"], -0.1)
        self.assertEqual(len(choices()), 320)

    def test_counts(self):
        x, cells = e.extract(arm(), module(), g.FOCUS)
        self.assertEqual((x["a"], x["n"], x["b"], x["m"]), (3, 30, 2, 15))
        self.assertEqual(len(cells), 3)
        with self.assertRaises(ValueError):
            r.a.ids("0+0", 3)
        with self.assertRaises(ValueError):
            r.a.ids("4", 3)
        a = arm()
        a.second_id = "EG001"
        with self.assertRaises(ValueError):
            e.extract(a, module(), g.FOCUS)

    def test_missing(self):
        x, _ = e.extract(arm(), module(), "unreported")
        self.assertEqual(x["status"], "absent")
        self.assertFalse(x["informative"])
        self.assertIsNone(x["a"])
        v = module()
        v["seriousEvents"][0]["stats"].pop()
        x, _ = e.extract(arm(), v, g.FOCUS)
        self.assertEqual(x["status"], "incomplete")
        self.assertIsNone(x["m"])
        x, _ = e.extract(arm(), module(), e.ae.DEATHS)
        self.assertEqual(x["status"], "absent")

    def test_zeroes(self):
        v = module()
        for z in v["seriousEvents"][0]["stats"]:
            z["numAffected"] = 0
        x, _ = e.extract(arm(), v, g.FOCUS)
        self.assertEqual(x["status"], "complete")
        self.assertFalse(x["informative"])
        x = g.combine(pd.DataFrame([x]), "all", *r.CLASS)
        self.assertEqual(x["preferred"], "unknown")

    def test_uniform(self):
        x = pd.DataFrame([observations(*r.PAIRS[0], a=2, b=2)])
        self.assertEqual(g.combine(x, "all", *r.CLASS)["preferred"], "tie")
        with self.assertRaises(ValueError):
            g.combine(pd.concat([x, x]), "all", *r.CLASS)

    def test_denominator(self):
        v = module()
        v["seriousEvents"][0]["stats"][0]["numAtRisk"] = 16
        with self.assertRaises(ValueError):
            e.extract(arm(), v, g.FOCUS)
        v = module()
        v["seriousEvents"] *= 2
        with self.assertRaises(ValueError):
            e.extract(arm(), v, g.FOCUS)
        a = arm()
        a.size = 44
        with self.assertRaises(ValueError):
            e.extract(a, module(), g.FOCUS)

    def test_registry(self):
        v = module()
        v["seriousEvents"][0]["term"] = "  " + g.FOCUS.upper().replace(" ", "   ")
        data = {
            "protocolSection": {
                "identificationModule": {"nctId": "T"},
                "statusModule": {"lastUpdatePostDateStruct": {"date": arm().updated}},
            },
            "resultsSection": {"adverseEventsModule": v},
        }
        v = e.registry(arm(), data)
        self.assertTrue(e.extract(arm(), v, g.FOCUS)[0]["informative"])
        data["resultsSection"]["adverseEventsModule"]["eventGroups"].reverse()
        data["resultsSection"]["adverseEventsModule"]["eventGroups"][1]["title"] = (
            "Different"
        )
        with self.assertRaises(ValueError):
            e.registry(arm(), data)

    def test_one_vote(self):
        x = pd.DataFrame(
            [
                observations(*r.PAIRS[k], key=str(j))
                for j, k in enumerate([0, 0, 1, 1, 2])
            ]
        )
        data, main, p, win = g.results(x, choices())
        self.assertEqual(main["informative"], 5)
        self.assertFalse(win)
        self.assertFalse(p)
        self.assertEqual(len(data[1]), 5)
        self.assertEqual(data[-1].usable.max(), 3)
        self.assertEqual(data[-1].correct.max(), 3)
        self.assertEqual(data[-1].usable.min(), 2)
        self.assertEqual(data[-1].omitted.nunique(), 6)

    def test_gate(self):
        x = pd.DataFrame(
            [observations(*r.PAIRS[0], key=str(k), a=1, b=13) for k in range(3)]
        )
        _, main, p, _ = g.results(x, choices())
        self.assertTrue(p)
        self.assertFalse(g.trial_pass(main, []))
        x["previous"] = True
        self.assertFalse(g.results(x, choices())[2])
        self.assertFalse(g.results(x.iloc[:2], choices())[2])

    def test_holm(self):
        rows = [
            {
                "disease": d,
                "term": g.M[d],
                "trial_p": 0.015,
                "survey_p": 0.01,
                "trial_pass": True,
                "survey_pass": True,
                "trial_direction": -1,
                "survey_direction": -1,
            }
            for d in g.CROSS
        ]
        rows[-1].update(survey_direction=1)
        rows[1].update(trial_p=1.0, trial_pass=False)
        x = g.family(rows)
        self.assertEqual(x.advance.tolist(), [True, False, False])
        self.assertAlmostEqual(x.trial_holm.iloc[0], 0.045)
        with self.assertRaises(ValueError):
            g.family(rows[:-1])


class Cohort(unittest.TestCase):
    def test_names(self):
        self.assertEqual(s.identify("metformin-sitagliptin"), "sitagliptin")
        self.assertEqual(s.identify("empagliflozin-metformin"), "empagliflozin")
        self.assertEqual(s.identify("empagliflozin-linagliptin"), "other")
        self.assertEqual(s.identify("metformin-alogliptin"), "other")
        self.assertEqual(s.identify("metformin"), "")
        with self.assertRaises(ValueError):
            s.identify("sitagliptin unknown")

    def test_shared(self):
        q = pd.DataFrame(
            {
                "year": [2013, 2013, 2014, 2014, 2015],
                "first": [1, 0, 1, 0, 0],
                "EMPHDXY1": 1,
                "CHBRON1": 1,
                "fracture": 0,
                "COGLIM1": 2,
                "COGLIM3": 1,
                "after_admitted": 1,
                "after_fracture": 1,
                "ALL5RDS": 1,
                "uses_combo": [True, False, False, False, False],
            }
        )
        self.assertEqual(len(s.shared(q, "main")), 4)
        self.assertEqual(len(s.shared(q, "single")), 2)

    def test_combination(self):
        data = [
            (1, "sitagliptin", 2015),
            (1, "metformin-sitagliptin", 2014),
            (2, "alogliptin", 2013),
            (2, "empagliflozin", 2014),
            (3, "linagliptin", 2015),
            (3, "canagliflozin", 2015),
            (4, "empagliflozin-metformin", 2015),
            (5, "metformin", 2013),
            (6, "canagliflozin", 2015),
            (6, "insulin glargine", 2013),
        ]
        first = pd.DataFrame(data, columns=["DUPERSID", "drug", "RXBEGYRX"]).assign(
            PURCHRD=1, PANEL=20, PCIMPFLG=1
        )
        second = first.iloc[[0, 3, 6]].copy().assign(PURCHRD=2)
        v = pd.DataFrame(
            {
                "DUPERSID": range(1, 7),
                "PANEL": 20,
                "age": 70,
                "year": 2015,
                "diabetes": [1, 1, 1, 1, 1, 1],
            }
        )
        q = s.roster(v, pd.concat([first, second])).set_index(
            "DUPERSID", verify_integrity=True
        )
        self.assertEqual(list(q.index), [1, 4, 6])
        self.assertTrue(
            q.loc[1, "prior"] and q.loc[1, "sustained"] and q.loc[1, "repeat2"]
        )
        self.assertEqual(q.loc[1, "orders"], 2)
        self.assertTrue(q.loc[4, "new_report"])
        self.assertTrue(q.loc[4, "uses_combo"] and q.loc[4, "uses_metformin"])
        self.assertFalse(q.loc[6, "repeat2"])
        self.assertTrue(q.loc[6, "uses_insulin"])
        self.assertFalse({"uses_sglt", "uses_dpp"} & set(q))


class Replay(unittest.TestCase):
    @unittest.skipUnless(g.SUMMARY.exists(), "Waiting for ranked trial and survey data")
    def test_outputs(self):
        g.run(True)
        self.assertEqual(len(e.frozen()), 99)
        self.assertEqual(len(s.frozen()["survey"]), 2)
        self.assertEqual(len(r.frozen()["scores"]), 144)


if __name__ == "__main__":
    unittest.main()
