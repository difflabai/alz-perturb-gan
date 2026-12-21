"""Stress-test trial matching, grade direction, exposure windows and uncertainty."""

import math
import unittest

import numpy as np

from iteration_scope import local_imports

with local_imports():
    import comparators_eval as ev
    from comparators_eval import D, P, r
    from comparators_eval import clinical as c
    from comparators_rank import read


class TestComparisons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = c.frozen()
        cls.h = read(P / "harms.csv")
        cls.m = read(P / "protocols.csv")
        cls.choice = c.choices().set_index("trial")
        cls.pop = read(P / "population.csv")
        cls.summary = read(P / "summary.csv")
        cls.grade = read(P / "pair_grades.csv")

    def test_arms_and_source(self):
        t = self.t
        for b in (self.h, self.m, self.pop):
            self.assertEqual(list(t.trial), list(b.trial))
            self.assertTrue(b.trial.is_unique)
        self.assertTrue(t.measure.equals(self.m.measure))
        for trial in t.itertuples():
            a = self.choice.loc[trial.trial]
            self.assertEqual(
                trial.drug, self.m.set_index("trial").loc[trial.trial, "left"]
            )
            self.assertEqual(bool(trial.test_source == "report"), bool(a.source))
            self.assertEqual(bool(trial.test_source == "registry"), bool(a.analysis))
            if trial.winner in ("left", "right"):
                self.assertEqual(trial.direction, trial.winner)
                self.assertTrue(bool(trial.test_source))
            self.assertEqual(trial.outcome == "pass", trial.winner == "left")
            self.assertEqual(trial.outcome == "unknown", trial.winner == "unknown")
        self.assertTrue(t[t.selected].parent.is_unique)
        self.assertEqual(
            set(t.loc[t.selected, "parent"]),
            set(t.loc[t.design.isin(r.ADDED), "parent"]),
        )
        self.assertTrue(t[t.selected].design.isin(r.ADDED).all())

    def test_test_scale(self):
        def vote(f, raw, kind, e, p, lo=np.nan, hi=np.nan, level=95, sign=1):
            return c.decision(
                f,
                raw,
                {
                    "kind": kind,
                    "estimate": e,
                    "p": p,
                    "lower": lo,
                    "upper": hi,
                    "level": level,
                },
                sign,
            )

        self.assertEqual(vote(-1, -2, "ratio", 0.81, "", 0.66, 0.91)["winner"], "left")
        self.assertEqual(
            vote(-1, 2, "ratio", 0.81, "", 0.66, 0.91, sign=-1)["winner"], "right"
        )
        self.assertEqual(vote(1, 8, "ratio", 1.4, "<0.01")["difference"], 8)
        self.assertEqual(
            vote(-1, -1, "difference", -0.8, "", -0.93, -0.68, 90)["winner"], "unknown"
        )
        self.assertEqual(vote(1, 8, "difference", 6, "", 3, 10)["winner"], "left")
        self.assertEqual(vote(1, 8, "difference", 6, "0.6", 3, 10)["winner"], "unknown")
        self.assertEqual(vote(1, 2, "difference", 2, "0.05")["winner"], "neither")
        self.assertEqual(vote(-1, 2, "difference", 2, ">0.05")["outcome"], "fail")
        self.assertEqual(vote(1, 8, "difference", np.nan, "")["direction"], "left")
        with self.assertRaises(ValueError):
            vote(-1, 6, "ratio", 0.5, "0.001")

    def test_same_opportunity(self):
        ev.run(check=True)
        _, _, a, _, coverage = r.frozen()
        self.assertEqual(
            set(self.grade.trial), set(self.m[self.m.design.eq("head")].trial)
        )
        for g in self.grade.itertuples():
            for var, key in ((g.direction, g.sign_credit), (g.winner, g.winner_credit)):
                if var not in ("left", "right") or g.prediction == "unavailable":
                    self.assertEqual(key, "")
                else:
                    self.assertEqual(
                        float(key),
                        0.5 if g.prediction == "tie" else float(g.prediction == var),
                    )
        for x in coverage.itertuples():
            z = self.summary[self.summary.panel.eq(x.panel)]
            self.assertEqual(
                len(z), 0 if x.k == 0 else len(r.TITLES[x.panel.split("-")[1]])
            )
            if x.k == 0:
                continue
            self.assertTrue(z.n.eq(x.n).all())
            self.assertTrue((z.hits + z.miss + z.unresolved).eq(x.k).all())
            self.assertTrue((z.positive + z.negative + z.unknown).eq(x.n).all())
            for m in z.itertuples():
                q = a[a.panel.eq(x.panel) & a.method.eq(m.method) & a.picked]
                y = self.t[self.t.trial.isin(q.trial)]
                self.assertEqual(int(y.outcome.eq("pass").sum()), m.hits)
                self.assertEqual(int(y.outcome.eq("unknown").sum()), m.unresolved)
                self.assertEqual(int(y.safety_review.ne("").sum()), m.safety_flags)

    def test_arm_reversal_and_blanks(self):
        self.assertTrue(math.isnan(ev.credit("neither", "tie")))
        self.assertTrue(math.isnan(ev.credit("left", "unavailable")))
        delta = np.array([1, -1, 0])
        self.assertEqual(
            ev.ec.bounds(delta, np.array([1, 0, 0]), np.array([False, True, True])),
            (0, 1),
        )

    @unittest.skipUnless(D == "copd", "COPD")
    def test_lung_responder_row(self):
        t = self.t.set_index("trial")
        trial = t.loc["NCT02465567"]
        self.assertEqual((int(trial.active_n), int(trial.control_n)), (2119, 2096))
        self.assertEqual(
            (float(trial.active_value), float(trial.control_value)), (1068, 893)
        )
        self.assertAlmostEqual(
            float(trial.difference), 100 * (1068 / 2119 - 893 / 2096)
        )
        self.assertEqual(float(t.loc["NCT02497001", "difference"]), 6.06)
        self.assertEqual(t.loc["NCT00441701", "winner"], "unknown")
        self.assertEqual(
            int(self.pop.set_index("trial").loc["NCT00441701", "started_a"]), 0
        )
        self.assertEqual(t.loc["NCT03359473", "winner"], "unknown")
        self.assertEqual(t.loc["NCT03034915", "winner"], "left")

    @unittest.skipUnless(D == "osteo", "Osteoporosis")
    def test_vertebral_scans(self):
        t = self.t.set_index("trial")
        self.assertTrue(self.summary.empty)
        self.assertEqual(
            (t.loc["NCT00051558", "active_n"], t.loc["NCT00051558", "control_n"]),
            ("173", "169"),
        )
        self.assertEqual(t.loc["NCT00541658", "winner"], "unknown")
        self.assertEqual(t.loc["NCT01631214", "winner"], "right")
        self.assertAlmostEqual(
            float(t.loc["NCT01709110", "difference"]), 100 * (64 / 533 - 28 / 516)
        )
        self.assertEqual(t.loc["NCT05395091", "direction"], "unknown")

    @unittest.skipUnless(D == "alz", "Alzheimer's")
    def test_dose_and_stopped_groups(self):
        t = self.t.set_index("trial")
        for trial in ("NCT00911807", "NCT00818662", "NCT01931566", "NCT02569398"):
            self.assertEqual(t.loc[trial, "winner"], "unknown")
            self.assertEqual(t.loc[trial, "direction"], "unknown")
        p = t.loc["NCT00506415"]
        self.assertEqual(
            (p.winner, float(p.estimate), float(p.difference)), ("right", 2.2, -2.2)
        )
        self.assertEqual(t.loc["NCT00948766", "winner"], "left")
        self.assertTrue((t.loc[["NCT00506415", "NCT00948766"], "larger"] == "no").all())
        self.assertEqual(
            int(self.pop.set_index("trial").loc["NCT00506415", "started_a"]), 286
        )
        g = t.loc["NCT01224106"]
        self.assertAlmostEqual(float(g.difference), -1.3)
        self.assertEqual((g.kind, g.winner), ("standardized", "neither"))
        a = t[t.drug.eq("aducanumab")]
        self.assertEqual(len(a), 2)
        self.assertEqual(a.selected.sum(), 1)
        self.assertTrue(a.active.str.contains("Low Dose").all())
        self.assertTrue(a.winner.eq("neither").all())
        self.assertTrue(a.larger.eq("no").all())
        self.assertEqual(t.loc["NCT01852110", "larger"], "no")
