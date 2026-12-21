"""Contrasts with different doses, missing periods or several uses of the same comparison."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import additional_pairs as pairs
    from additional_pairs import data, ev, prep, rank
    from metabolic_math import Trial


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.r = SimpleNamespace(
            trial="different",
            a="1+2",
            b="0",
            series="sglt",
            previous=False,
            left="canagliflozin",
            right="placebo",
            enrolled=90,
        )
        self.e = {
            "eventGroups": [
                {"id": "EG000", "title": "Placebo"},
                {"id": "EG001", "title": "Canagliflozin 100"},
                {"id": "EG002", "title": "Canagliflozin 300"},
            ],
            "seriousEvents": [
                {
                    "term": "Hip Fracture",
                    "stats": [
                        {
                            "groupId": "EG00" + str(i),
                            "numAffected": n,
                            "numAtRisk": m,
                            "numEvents": n * 2,
                        }
                        for i, (n, m) in enumerate([(5, 40), (1, 20), (1, 30)])
                    ],
                }
            ],
        }

    def measure(self):
        return data.fractions(self.r, self.e, "Hip fracture")[0]

    def test_no_reuse(self):
        z = self.measure()
        self.assertEqual((z["a"], z["n"], z["b"], z["m"]), (2, 50, 5, 40))
        self.r.b = "0+1"
        with self.assertRaises(ValueError):
            self.measure()

    def test_multiple_controls(self):
        self.r.a = "1"
        self.r.b = "0+2"
        self.assertEqual(self.measure()["m"], 70)
        self.r.enrolled = 89
        with self.assertRaises(ValueError):
            self.measure()

    def test_term_does_not_absorb_other_reports(self):
        self.e["seriousEvents"][0]["term"] = "Left hip fracture"
        self.assertEqual(self.measure()["status"], "absent")

    def test_dose_missing(self):
        self.e["seriousEvents"][0]["stats"].pop()
        z = self.measure()
        self.assertIsNone(z["a"])
        self.assertEqual(z["status"], "incomplete")
        self.assertEqual(z["m"], 40)

    def test_invalid_denominator(self):
        self.e["seriousEvents"][0]["stats"][0].update(numAffected=41)
        with self.assertRaises(ValueError):
            self.measure()
        self.e["seriousEvents"][0]["stats"][0].update(numAffected=0, numAtRisk=0)
        self.assertEqual(self.measure()["status"], "incomplete")

    def test_duplicate_inputs(self):
        for x in ["1+1", "1++2", "+1", "2.0", ""]:
            with self.assertRaises(ValueError):
                prep.ids(x)
        self.e["seriousEvents"] *= 2
        with self.assertRaises(ValueError):
            self.measure()

    def test_unsuitable_arms(self):
        prep.identify(self.e, self.r)
        self.e["eventGroups"][1]["title"] = "Placebo matching canagliflozin"
        with self.assertRaises(ValueError):
            prep.identify(self.e, self.r)
        with self.assertRaises(ValueError):
            prep.match(
                "canagliflozin", "Semaglutide + Canagliflozin Placebo", "NCT03136484"
            )
        with self.assertRaises(ValueError):
            prep.match(
                "placebo", "Placebo/Sitagliptin: Baseline to week 52", "NCT01106690"
            )
        with self.assertRaises(ValueError):
            prep.match("ertugliflozin", "Ertugliflozin 5 mg (Substudy)", "NCT01986881")

    def test_no_duplicate_strata(self):
        v = pd.DataFrame([self.measure()])
        with self.assertRaises(ValueError):
            ev.stats(pd.concat([v, v]))
        with self.assertRaises(ValueError):
            ev.stats(pd.concat([v, v.assign(trial="other", against="x")]))
        self.assertEqual(ev.stats(v)["informative"], 1)
        self.assertEqual(ev.stats(v.iloc[:0])["informative"], 0)

    def test_tie(self):
        t = SimpleNamespace(
            **self.measure(), preferred="tie", left=self.r.left, right=self.r.right
        )
        self.assertIsNone(pairs.orient(t))
        t.preferred = self.r.right
        self.assertEqual(pairs.orient(t), Trial(5, 40, 2, 50))
        t.status = "incomplete"
        self.assertIsNone(pairs.orient(t))

    def test_select(self):
        t, _s, _ = prep.frozen()
        self.assertTrue(t.trial.is_unique)
        self.assertEqual(len(t), 71)
        self.assertEqual(len(ev.sides(t.rename(columns={"right": "against"}))), 55)
        self.assertFalse(set(t.trial) & set(prep.earlier.arms().trial))
        self.assertEqual(len(t[t.series.eq("pair")]), 13)

    def test_orientation(self):
        t = Trial(0, 100, 20, 100)
        self.assertEqual(pairs.grade(t), "pass")
        self.assertEqual(pairs.grade(pairs.reverse(t)), "fail")
        self.assertEqual(pairs.grade(Trial(0, 20, 1, 20)), "unknown")
        self.assertEqual(pairs.grade(None), "unknown")

    def test_merge(self):
        x = pd.DataFrame({"parent": ["CHEMBL2048484", "b"], "v": [0.2, 0.4]})
        y = pd.DataFrame({"parent": ["CHEMBL2048484", "a"], "v": [0.2, 0.1]})
        self.assertEqual(len(rank.merge(x, y)), 3)
        with self.assertRaises(ValueError):
            rank.merge(x, x)
        with self.assertRaises(AssertionError):
            rank.merge(x, y.assign(v=y.v + 0.00001))

    def test_no_shared_advantage(self):
        a = pd.DataFrame(
            [
                {
                    "trial": "t" + str(i),
                    "method": m,
                    "label": m,
                    "key": "key" + str(i),
                    "pair_name": "a/b",
                    "preferred": "a",
                    "left": "a",
                    "right": "b",
                    "drug": "a",
                    "against": "b",
                    "status": "complete",
                    "outcome": "unknown",
                    "a": 1,
                    "n": 20,
                    "b": 2,
                    "m": 20,
                }
                for i in range(13)
                for m in (rank.MAIN, "other")
            ]
        )
        v, r = pairs.assess(a)
        self.assertTrue(v.common.eq(13).all())
        self.assertTrue(v.gain_min.eq(0).all())
        self.assertTrue(v.gain_max.eq(0).all())
        self.assertEqual(r[r.removed == "all repeated pairs"].informative.sum(), 0)
        self.assertFalse(v.advance.any())

    def test_family(self):
        from iteration_scope import local_imports

        with local_imports():
            import additional_family as f
        grid = pd.DataFrame(
            [
                {
                    "project": d,
                    "method": m,
                    "p": 0.005,
                    "informative": 1,
                    "budget": 13,
                    "clear": 1,
                    "wrong": 2,
                    "unknown": 10,
                }
                for d in f.ENV
                for m in rank.METHODS
            ]
        )
        grid.loc[1:, ["p", "informative"]] = [np.nan, 0]
        self.assertAlmostEqual(f.validate(grid).holm.iloc[0], 0.435)
        self.assertTrue(f.validate(grid).holm.iloc[1:].eq(1).all())
        with self.assertRaises(ValueError):
            f.validate(grid.iloc[1:])
        with self.assertRaises(ValueError):
            f.validate(grid.assign(budget=12))
        with self.assertRaises(ValueError):
            f.validate(grid.assign(method=rank.MAIN))
        with self.assertRaises(ValueError):
            f.validate(grid.assign(p=0.2))


if __name__ == "__main__":
    unittest.main()
