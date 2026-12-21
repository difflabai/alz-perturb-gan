"""Keep treatment effects, molecule representations, trial participants and time units distinct."""

import unittest

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import vitamin_eval as ve
    from vitamin_eval import MAIN, ROUND, E, M, P, rank, trial
require_local(ve, trial, rank)


class TestFollowup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.people, cls.effects, cls.visits, cls.info = trial.checked()
        cls.scores, cls.c, cls.forms = rank.frozen()

    def test_identity_and_repeats(self):
        x = rank.inf.panel.frozen()
        self.assertEqual((len(x), x.inchikey.nunique(), len(set(x.key))), (52, 17, 52))
        for k, t in x.groupby(["label", "molecule", "nm"]):
            self.assertEqual(len(t), 1 if k[1] == M else 8)
            self.assertEqual(t.inchikey.nunique(), len(t))
        q = rank.read(P / "diagnostics.csv")
        self.assertEqual((q.prompt_hash.nunique(), len(q)), (212, 212))
        self.assertEqual(len(q[q.key == "blank"]), 4)
        self.assertEqual(len(q[q.key == "CHEMBL807_1000_named"]), 4)
        self.assertEqual(set(x.form[x.molecule == E].str[0]), {"R", "S"})

    def test_aggregation(self):
        v = self.forms
        for q in self.c[self.c.method.eq(MAIN)].itertuples():
            a = v[
                (v.method == q.method) & (v.setting == q.setting) & (v.label == q.label)
            ].set_index("form", verify_integrity=True)
            if q.group == "2R":
                a = a[a.index.str.startswith("R")]
            elif q.group == "RRR":
                a = a.loc[["RRR"]]
            self.assertEqual(q.n, len(a))
            self.assertAlmostEqual(q.vitamin, a.vitamin.mean())
            self.assertAlmostEqual(q.gap, (a.vitamin - a.memantine).mean())
            self.assertEqual(q.votes, int((a.vitamin > a.memantine).sum()))
            self.assertEqual(q.choice, rank.winner(q.gap))
        self.assertEqual(rank.winner(0), "tie")
        for table in [self.scores.iloc[1:], self.scores.assign(key="repeated")]:
            with self.assertRaises(ValueError):
                rank.compare(table)

    def test_gates(self):
        q = next(self.effects.itertuples())
        self.assertEqual(
            (q.measure, q.left, q.right), ("ADCS-ADL", "vitamin", "placebo")
        )
        self.assertTrue(ve.criteria(q._replace(estimate=2)))
        for override in [{"estimate": 1.99}, {"lower": 0}, {"p": 0.05}]:
            self.assertFalse(ve.criteria(q._replace(**override)))
        for override in [
            {"adjusted": False},
            {"right": "memantine"},
            {"measure": "care hours"},
            {"ci_sides": "unspecified"},
        ]:
            with self.assertRaises(ValueError):
                ve.criteria(q._replace(**override))
        with self.assertRaises(ValueError):
            ve.targets(self.effects.iloc[1:])

    def test_trial_effects(self):
        a = self.people.set_index("arm")
        self.assertEqual(
            [
                int(a[k].sum())
                for k in ["assigned", "male", "primary", "completed", "deaths"]
            ],
            [613, 594, 561, 357, 128],
        )
        self.assertTrue(self.info["placebo_entry_outside_interval"])
        p = self.effects[self.effects.measure.eq("ADCS-ADL")]
        self.assertEqual(len(p), 6)
        for t in p.itertuples():
            self.assertLess(
                abs(t.estimate - a.at[t.left, "change"] + a.at[t.right, "change"]),
                0.015,
            )
            self.assertEqual(
                [t.left_n, t.right_n],
                [a.at[t.left, "primary"], a.at[t.right, "primary"]],
            )
        effect = p[p.right == "placebo"].set_index("left").estimate
        self.assertAlmostEqual(
            effect.both - effect.vitamin - effect.memantine, self.info["interaction"]
        )
        self.assertEqual(list(self.visits.month), list(range(6, 49, 6)))
        self.assertTrue((self.visits.vitamin > self.visits.placebo).all())
        self.assertEqual(self.info["dependence_p"], 0.69)

    def test_active_comparison(self):
        t = self.effects
        v = t[(t.left == "vitamin") & (t.right == "memantine")].set_index(
            "measure", verify_integrity=True
        )
        d = v[["estimate", "lower", "upper", "p"]].astype(float)
        np.testing.assert_allclose(d.loc["ADCS-ADL"], [1.18, -1.04, 3.39, 0.60])
        np.testing.assert_allclose(d.loc["care hours"], [-2.17, -3.71, -0.63, 0.03])
        self.assertTrue(v.adjusted.all())
        self.assertAlmostEqual(self.info["exposure"]["memantine_ng_ml"], 62.71)
        self.assertEqual(self.info["exposure"]["n"], 21)

    def test_headline(self):
        truth, g = ve.grade(self.effects, self.c)
        self.assertEqual(len(truth), 2)
        self.assertEqual(truth.outcome.tolist(), ["pass", "fail"])
        self.assertEqual(len(g), 1 + len(rank.NAMES))
        self.assertEqual(set(g.method), set(rank.NAMES.values()) | {rank.PRIOR})
        self.assertEqual(g.loc[g.method == rank.NAMES[MAIN], "hits"].item(), 1)
        for name, t in [
            ("outcomes.csv", truth),
            ("grade.csv", g),
            ("sensitivity.csv", ve.controls(self.c)),
        ]:
            rank.publish((ROUND if name == "outcomes.csv" else P) / name, t, True)
        rank.publish(ve.RESULT, ve.receipt(), True)
