"""Independent checks for the trial match and forecast grading."""

import copy
import math
import unittest

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import matched_evidence_eval as e
require_local(e)
f, t = e.f, e.t
D = f.D


class Design(unittest.TestCase):
    def test_disjoint(self):
        a = f.inputs()
        self.assertEqual(a[a.main == "yes"].trial.nunique(), f.EXPECTED[1])
        full, query, _, _, _, _ = f.training("smooth")
        self.assertEqual(list(query), f.KEYS)
        self.assertTrue(set(full.drug).isdisjoint(f.FAMILY))
        self.assertTrue(set(full.trial).isdisjoint(a.trial))
        n = full.key.nunique()
        for arm in f.ARMS:
            u, q, m, z, _, w = f.training(arm)
            self.assertTrue(q.equals(query))
            self.assertNotIn(f.KEY, set(u.key))
            self.assertTrue(set(u.trial).isdisjoint(a.trial))
            np.testing.assert_allclose(z[: len(u)], -z[len(u) :], atol=1e-12)
            self.assertAlmostEqual(sum(w), 1)
            for k in set(u.key):
                self.assertAlmostEqual(sum(w[m.key == k]), 1 / u.key.nunique())
            if arm == "half":
                self.assertEqual(u.key.nunique(), (n + 1) // 2)
                self.assertTrue(set(u.key) < set(full.key))
            elif arm == "single":
                self.assertGreater(u.key.nunique(), n)
            else:
                self.assertTrue(u.equals(full))
        with self.assertRaises(ValueError):
            f.training("overlap")

    def test_sources(self):
        records = t.compute(True)
        a = records["observed"]
        for row in a:
            self.assertAlmostEqual(
                row["effect"], e.scale(row["target"], row["placebo"])
            )
        self.assertEqual([r["id"] for r in a], f.inputs().id.tolist())
        main = [r["effect"] for r in a if r["main"] == "yes"]
        np.testing.assert_allclose(
            main,
            {
                "copd": [2.81, 4.92],
                "osteo": [
                    100 * (28 / 574 - 9 / 553),
                    100 * (220 / 2853 - 63 / 2822),
                    100 * (29 / 327 - 10 / 330),
                ],
                "alz": [-0.5, 2.5, 0.5],
            }[D],
        )
        if D == "copd":
            self.assertEqual(
                [r["extra"] for r in records["response"]], [10.5, 10.1, 13.2, 3.5]
            )
            self.assertEqual(a[1]["n"], 288)
            self.assertEqual(a[1]["low"], "")
            self.assertTrue(all(r["worst"] < 0 < r["best"] for r in records["missing"]))
            self.assertEqual(sum(r["effect"] == "" for r in records["events"]), 2)
        elif D == "osteo":
            self.assertTrue(all(r["low"] > 0 for r in a))
            self.assertEqual(sum(r["worst"] > 0 for r in a), 1)
            self.assertAlmostEqual(e.scale(math.log(2), 0.2), 100 * (0.2 - 1 / 9))
            self.assertAlmostEqual(e.scale(0, 0.4), 0)
            self.assertAlmostEqual(e.scale(1e6, 0.2), 20)
            self.assertAlmostEqual(e.scale(-1e6, 0.2), -80)
            with self.assertRaises(ValueError):
                e.scale(1, 0)
        else:
            self.assertTrue(all(r["low"] < 0 < r["high"] for r in a[:3]))
            self.assertAlmostEqual(a[-1]["low"], 1.01281, places=5)
            us = records["events"][0]
            self.assertAlmostEqual(us["effect"], 100 * (49 / 212 - 16 / 213))
            self.assertEqual(us["event"], "treatment stopped for an adverse event")

    def test_adverse_counts(self):
        a = t.delta(1, 10, 3, 11)
        b = t.delta(3, 11, 1, 10)
        self.assertAlmostEqual(a["effect"], -b["effect"])
        self.assertAlmostEqual(a["low"], -b["high"])
        self.assertLess(a["low"], a["effect"])
        self.assertGreater(a["high"], a["effect"])
        self.assertAlmostEqual(t.wilson(0, 10)[1], 0.2775328, places=6)
        with self.assertRaises(ValueError):
            t.delta(1, 0, 0, 1)
        with self.assertRaises(ValueError):
            t.delta(2, 1, 1, 1)
        with self.assertRaises(ValueError):
            t.bounds(2, 2, 1, 3, 1, 3)
        x = t.bounds(2, 3, 0, 2, 4, 4)
        self.assertEqual(x, {"worst": 0.0, "best": 75.0, "both_none": 50.0})

    def test_order(self):
        r = e.ordering(
            [{"actual": i, "estimate": j} for i, j in ((1, 0), (2, 0), (3, 1))]
        )
        self.assertEqual((r["pairs"], r["ties"], r["correct"]), (3, 1, 2))
        self.assertAlmostEqual(r["agreement"], 2.5 / 3)


class Comparisons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = f.locked()
        cls.obs = t.observations()

    def test_grading(self):
        with self.assertRaises(ValueError):
            list(e.grade(self.obs, self.data.iloc[::-1]))
        bad = self.data.copy()
        bad.iloc[0, bad.columns.get_loc("x")] += 1
        with self.assertRaises(AssertionError):
            list(e.grade(self.obs, bad))
        bad = self.data.copy()
        bad[e.PRIMARY] += 0.001
        with self.assertRaises(AssertionError):
            list(e.grade(self.obs, bad))
        bad = self.data.drop(columns=[e.PRIMARY + "_22", e.PRIMARY])
        self.assertNotIn(e.PRIMARY, e.forecast_names(bad))
        self.assertTrue(
            all(r["method"] != e.PRIMARY + "_22" for r in e.grade(self.obs, bad))
        )

    def test_extra_groups(self):
        a = list(e.grade(self.obs, self.data))
        clean = list(e.results(a))
        changed = copy.deepcopy(a)
        for r in changed:
            if r["main"] == "no":
                r.update(estimate=-1000, actual=1000, error=2000)
        self.assertEqual(clean, list(e.results(changed)))
        with self.assertRaises(ValueError):
            list(e.results([*a, a[0]]))
        for r in clean:
            self.assertEqual(r["trials"], f.EXPECTED[1] - bool(r["omit"]))
            if r["method"] == "zero" and not r["omit"]:
                self.assertAlmostEqual(
                    r["mae"],
                    np.mean([abs(x["effect"]) for x in self.obs if x["main"] == "yes"]),
                )

    def test_decision(self):
        a = list(e.grade(self.obs, self.data))
        for r in a:
            r["error"] = 1 if r["method"].startswith(e.PRIMARY) else 2

        def passes(rows):
            return e.verdict(list(e.decide(list(e.results(rows)))))["qualifies"]

        self.assertTrue(passes(a))
        self.assertFalse(passes([r for r in a if r["method"] != e.BROKEN]))
        for name in (e.BROKEN, "local", e.PRIMARY + "_251"):
            bad = copy.deepcopy(a)
            for r in bad:
                if r["method"] == name:
                    r["error"] = 2 if name.endswith("_251") else 1
            self.assertFalse(passes(bad))
        for r in a:
            if r["method"] == "local" and r["id"] != self.obs[0]["id"]:
                r["error"] = 1
        self.assertFalse(passes(a))

    def test_evaluation(self):
        inspected = e.evaluate(True)
        if D == "alz":
            self.assertEqual(len(inspected["replay"]), 54)
            for r in inspected["replay"]:
                self.assertTrue(r["identical_draws"])
                self.assertAlmostEqual(r["difference"], 0, places=12)
        self.assertEqual(len(inspected["comparisons"]), 1 + f.EXPECTED[1])

    def test_replay(self):
        f.setup()
        f.freeze(f.MODEL, True)


if __name__ == "__main__":
    unittest.main()
