"""Synthetic surveys, disclosure checks and direction of benefit."""

import unittest
from unittest.mock import patch

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_meps as h
require_local(h)


class Groups(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(h.check_coverage(), 38 if h.D == "alz" else 55)
        selected = h.groups()
        self.assertTrue({"ace", "arb", "calcium"}.isdisjoint(set(selected.group)))
        self.assertEqual(len(h.PAIRS), 15)
        self.assertIn(h.PRIMARY, h.PAIRS)

    def test_exclusive(self):
        specs = [
            (1, "losartan"),
            (2, "losartan"),
            (2, "losartan"),
            (3, "amlodipine"),
            (3, "valsartan"),
            (4, "lisinopril-hydrochlorothiazide"),
            (5, "chlorthalidone"),
            (5, "metolazone"),
            (6, "lisinopril"),
            (6, "olmesartan"),
            (7, "lisinopril"),
            (8, "valsartan"),
            (8, "atorvastatin"),
            (9, "amlodipine"),
            (9, "indapamide"),
            (10, "amlodipine"),
            (10, "diltiazem"),
            (11, "chlorthalidone"),
            (12, "valsartan"),
            (12, "lisinopril / hydrochlorothiazide"),
            (13, "atenolol"),
            (14, "hydrochlorothiazide"),
            (14, "atenolol"),
        ]
        t = pd.DataFrame({"DUPERSID": range(1, 15)}).assign(
            PANEL=13,
            age=68,
            year=2008,
            SEX=2,
            bone=1,
            HIBPDXY1=1,
            CHOLDXY1=1,
            diabetes=1,
            ARTHDXY1=1,
        )
        t.loc[t.DUPERSID == 7, "HIBPDXY1"] = 2
        q = pd.DataFrame(specs, columns=["DUPERSID", "drug"]).assign(
            PANEL=13, RXBEGYRX=2008, PURCHRD=1, PCIMPFLG=1
        )
        follow = pd.DataFrame([dict(q.iloc[0], drug="amlodipine", PURCHRD=2)])
        v = h.roster(t, pd.concat([q, follow], ignore_index=True)).set_index("DUPERSID")
        self.assertEqual(set(v.index), {1, 2, 8, 11, 14})
        self.assertEqual(v.loc[8, "med_count"], 2)
        self.assertEqual(v.loc[8, "uses_statin"], 1)
        self.assertEqual(v.loc[14, "uses_beta"], 1)
        self.assertEqual(v.loc[2, "orders"], 2)
        self.assertTrue(v.loc[2, "sustained"])
        self.assertFalse(v.loc[1, "sustained"])
        self.assertTrue(
            {"uses_ace", "uses_arb", "uses_bp", "uses_calcium"}.isdisjoint(v)
        )
        a = h.pair(v, *h.PRIMARY)
        self.assertEqual(a["first"].sum(), 1 if h.D == "osteo" else 0)

    def test_flag(self):
        v = {"first": "a", "second": "b", "decision": "comparable", "difference": -0.5}
        self.assertEqual(h.observed(v), "a")
        self.assertEqual(h.observed(dict(v, difference=0.5)), "b")
        self.assertEqual(h.observed(dict(v, difference=0)), "tie")
        self.assertEqual(h.observed(dict(v, decision="few outcomes")), "unknown")

    def test_small(self):
        self.assertEqual(h.fx.safe(9), "<10")
        self.assertEqual(h.fx.safe(10), "10")
        data = pd.DataFrame(
            {"DUPERSID": range(210), "PANEL": 15, "first": [0, 1] * 105}
        )
        y = pd.Series([1] * 17 + [0] * 193)
        mask = pd.Series(True, index=data.index)
        info = {"first": "a", "second": "b", "kind": "common"}
        with patch.object(h.fx, "endpoint", return_value=(mask, y)):
            out = h.estimate(data, None, info, "main")
        self.assertEqual(out["decision"], "few outcomes")
        self.assertFalse(
            {"difference", "first_events", "second_events", "p", "first_pct"} & set(out)
        )
        with patch.object(h.fx, "endpoint", return_value=(mask[:180], y[:180])):
            out = h.estimate(data.iloc[:180], None, info, "main")
        self.assertEqual(out["decision"], "few users")

    def test_decision(self):
        main = [
            {
                "first": a,
                "second": b,
                "decision": "few people",
                "first_start": "95",
                "second_start": "<10",
            }
            for a, b in h.PAIRS
        ]
        key = {"first": main[0]["first"], "second": main[0]["second"]}
        main[0].update(
            decision="comparable",
            p=0.002,
            first_start="200",
            second_start="113",
            low=-1,
            high=-0.2,
            difference=-0.5,
        )
        r = dict(**key, decision="comparable", difference=-0.5)
        detail = [dict(**r, check=mode) for mode in h.ALL[1:]]
        w = [r] * 4
        gone = [dict(**key, stable=True)]
        out = h.assess(main, detail, w, gone)
        self.assertEqual(out[0]["supported"], key["first"])
        self.assertEqual(out[0]["users"], key["first"])
        self.assertAlmostEqual(out[0]["holm"], 0.030)
        for row in out[1:]:
            self.assertEqual(row["holm"], "")
            self.assertEqual(row["supported"], "unknown")
        gone[0]["stable"] = False
        self.assertEqual(h.assess(main, detail, w, gone)[0]["supported"], "unknown")
        gone[0]["stable"] = True
        detail[0]["difference"] = 1
        self.assertEqual(h.assess(main, detail, w, gone)[0]["supported"], "unknown")
        detail[0]["decision"] = "few people"
        self.assertEqual(h.assess(main, detail, w, gone)[0]["unavailable"], 1)
        detail[0].update(decision="comparable", difference=-0.8)
        main[0]["p"] = 0.01
        self.assertEqual(h.assess(main, detail, w, gone)[0]["supported"], "unknown")
        with self.assertRaises(ValueError):
            h.assess(main, detail[:-1], w, gone)
        with self.assertRaises(ValueError):
            h.assess(main[:-1], detail, w, gone)

    def test_omit(self):
        v = pd.DataFrame({"year": [2008, 2009, 2010] * 5})
        with patch.object(
            h.fx,
            "estimate",
            side_effect=[
                {"decision": "comparable", "difference": 0.6},
                {"decision": "comparable", "difference": -0.8},
                {"decision": "few outcomes"},
            ],
        ):
            r = h.leave_out(v, None, {}, 1, [2008, 2009, 2010])
        self.assertEqual(
            r,
            {
                "panels": 3,
                "supported": 2,
                "low": -0.8,
                "high": 0.6,
                "flipped": 1,
                "stable": False,
            },
        )


if __name__ == "__main__":
    unittest.main()
