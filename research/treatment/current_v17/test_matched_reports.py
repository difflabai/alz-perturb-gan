"""Regression checks for trial assignment, bounds and conditional comparisons."""

import itertools
import math
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import matched_reports_eval as m
require_local(m)
c = m.c
T = m.stat.Trial


def table(vals, denom=10):
    return pd.DataFrame(
        [
            {
                "term": str(i),
                "affected": z,
                "denom": denom,
                "status": "complete" if z is not None else "absent",
            }
            for i, z in enumerate(vals)
        ]
    )


def r(left, right, n=100):
    return SimpleNamespace(
        first="x",
        second="y",
        a_lower=left[0],
        a_upper=left[1],
        a_n=n,
        b_lower=right[0],
        b_upper=right[1],
        b_n=n,
        status="complete",
    )


class Math(unittest.TestCase):
    def test_no_double_count(self):
        self.assertEqual(
            c.bounds(table([4, 2, None])),
            {"terms": 2, "status": "complete", "lower": 4, "upper": 6, "n": 10},
        )
        self.assertEqual(c.bounds(table([9, 3]))["upper"], 10)
        self.assertEqual(c.bounds(table([0, 0]))["upper"], 0)

    def test_missing(self):
        g = table([None, None])
        self.assertEqual(c.bounds(g)["status"], "absent")
        g.loc[0, "status"] = "partial"
        self.assertEqual(c.bounds(g)["status"], "partial")
        self.assertIsNone(c.bounds(g)["lower"])

    def test_integrity(self):
        g = table([1, 2])
        g.loc[1, "denom"] = 7
        with self.assertRaises(ValueError):
            c.bounds(g)
        with self.assertRaises(ValueError):
            c.bounds(table([14]))
        with self.assertRaises(ValueError):
            c.bounds(table([1, 1]).assign(term="duplicated"))
        with self.assertRaises(ValueError):
            m.trial(r([2, 1], [1, 3]), 1)

    def test_uncertainty(self):
        self.assertEqual(m.describe(r((2, 4), (3, 6)))["winner"], "")
        self.assertEqual(m.describe(r((2, 4), (4, 6)))["winner"], "")
        self.assertEqual(m.describe(r((2, 3), (4, 6)))["winner"], "x")
        self.assertEqual(m.describe(r((4, 6), (2, 3)))["winner"], "y")
        self.assertFalse(m.describe(r((0, 0), (0, 0)))["evidence"])
        self.assertEqual(m.describe(r((1, 2), (20, 25)))["clear"], "x")

    def test_conditional(self):
        x, y = T(3, 9, 6, 11), T(6, 12, 4, 8)
        q = m.difference(x, y)
        back = m.difference(y, x)
        self.assertAlmostEqual(q["estimate"] * back["estimate"], 1)
        self.assertAlmostEqual(q["low"] * back["high"], 1)
        self.assertAlmostEqual(q["high"] * back["low"], 1)
        self.assertAlmostEqual(q["p"], back["p"])

    def test_enumeration(self):
        # Independently enumerate every allocation to the two active arms.
        x, y = T(3, 9, 6, 11), T(6, 12, 4, 8)
        weights = []
        for i, j in itertools.product(range(10), range(13)):
            if i + j == 9 and 0 <= 9 - i <= 11 and 0 <= 10 - j <= 8:
                weights.append(
                    (
                        i,
                        math.comb(9, i)
                        * math.comb(11, 9 - i)
                        * math.comb(12, j)
                        * math.comb(8, 10 - j),
                    )
                )

        def prob(test):
            return sum(n for k, n in weights if test(k)) / sum(n for k, n in weights)

        expected = min(1, 2 * min(prob(lambda i: i <= 3), prob(lambda i: i >= 3)))
        self.assertAlmostEqual(m.difference(x, y)["p"], expected)
        b = m.difference(x, y)["estimate"]
        self.assertAlmostEqual(
            sum((k - 3) * n * b**k for k, n in weights)
            / sum(n * b**k for k, n in weights),
            0,
        )

    def test_sparse(self):
        self.assertTrue(np.isnan(m.difference(T(1, 50, 0, 50), T(1, 38, 0, 37))["p"]))
        self.assertEqual(m.difference(T(0, 41, 1, 39), T(3, 22, 1, 26))["low"], 0.0)
        with self.assertRaises(ValueError):
            m.difference(T(0, 50, 0, 50), T(1, 38, 0, 37))

    def test_unique(self):
        z = c.roster()
        self.assertEqual(len(z), 33)
        self.assertTrue(z.trial.is_unique)
        self.assertEqual(len(c.ALL), len(set(c.ALL)))
        self.assertEqual(set(z[z.stage.eq("placebo")].trial), set(c.PLACEBO))
        self.assertEqual(z[z.trial.eq("NCT00968812")].iloc[0].a, "EG003+EG004")
        self.assertEqual(z[z.trial.eq("NCT01794143")].iloc[0].a, "EG003")
        self.assertEqual(z[z.trial.eq("NCT01986881")].iloc[0].a, "EG000+EG001")

    def test_conflicting(self):
        a = dict(
            first="A",
            second="B",
            stage="original",
            measure="exact",
            evidence=True,
            status="complete",
            clear="",
            **{k: "A" for k in c.model.STATES},
        )
        raw = pd.DataFrame(
            [dict(trial="1", winner="A", **a), dict(trial="2", winner="B", **a)]
        )
        q = m.for_pairs(raw)
        self.assertTrue(q.conflict.iloc[0])
        self.assertEqual(q.winner.iloc[0], "")
        with self.assertRaises(ValueError):
            m.for_pairs(pd.concat([raw, raw]))

    def test_label_exclusions(self):
        self.assertNotIn("Femur fracture", c.EXTRA["osteo"])
        self.assertNotIn("Memory impairment", c.EXTRA["alz"])
        self.assertNotIn("Delirium", c.EXTRA["alz"])
        self.assertNotIn("Emphysema", c.EXTRA["copd"])
        self.assertEqual(len({x[0] for x in c.sets()}), 4)


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = c.frozen()
        cls.scores = c.model.summarize()
        cls.values, cls.status = m.study(cls.a, cls.scores)

    def test_methods(self):
        v = self.values[2]
        self.assertEqual(len(v), 30)
        self.assertEqual(len(self.scores), 13)
        for k in c.model.STATES:
            self.assertTrue(
                ((v[k] == v["first"]) | (v[k] == v.second) | (v[k] == "")).all()
            )
        old = c.model.r.frozen()["choices"]
        for z in v[v.stage.eq("original")].itertuples():
            q = old[
                (old.method == "balanced")
                & old["first"].eq(z.first)
                & old.second.eq(z.second)
            ]
            for arm in c.model.STATES:
                self.assertEqual(
                    getattr(z, arm) or "tie", q[q.arm.eq(arm)].preferred.item()
                )

    def test_prior_counts(self):
        counts = c.read(c.model.b.P / "events.csv")
        old = counts[counts.term.eq(c.FOCUS[c.D])].set_index(
            "trial", verify_integrity=True
        )
        v = self.values[3]
        for r in v[v.measure.eq("exact") & v.stage.eq("original")].itertuples():
            prior = old.loc[r.trial]
            self.assertEqual(r.status, prior.status)
            if r.status == "complete":
                self.assertEqual(
                    (r.a_lower, r.a_n, r.b_lower, r.b_n),
                    tuple(int(prior[k]) for k in ["a", "n", "b", "m"]),
                )

    def test_tec_counts(self):
        x = self.values[0].set_index(["disease", "trial"], verify_integrity=True)
        for d, (a, b) in {"copd": (13, 30), "osteo": (5, 6), "alz": (2, 1)}.items():
            r = x.loc[(d, "NCT00790205")]
            self.assertEqual((r.active, r.n, r.placebo, r.m), (a, 7266, b, 7274))
        self.assertEqual(len(self.values[1]), 6)

    def test_stability(self):
        for z in self.values[3].itertuples():
            if z.status != "complete":
                continue
            if z.clear:
                self.assertEqual(z.clear, z.winner)
            if z.a_upper < 30 and z.b_upper < 30:
                winners = {
                    T(a, int(z.a_n), b, int(z.b_n)).direction
                    for a in range(int(z.a_lower), int(z.a_upper) + 1)
                    for b in range(int(z.b_lower), int(z.b_upper) + 1)
                }
                self.assertEqual(
                    z.winner,
                    z.first if winners == {-1} else z.second if winners == {1} else "",
                )

    def test_replay(self):
        m.run(True)


if __name__ == "__main__":
    unittest.main()
