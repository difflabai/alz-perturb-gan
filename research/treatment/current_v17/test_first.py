"""Exercise first-reading inference and verify all held selections against original keys."""

import json
import unittest

import numpy as np
import pandas as pd

import first_eval as e
from first_eval import PG, D, P, f, s


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.a, cls.z, cls.top = f.frozen()
        cls.x = e.panel(cls.t, cls.a)
        cls.u = s.table(P / "summary.csv")
        cls.q = cls.z[(~cls.z.reverse) & cls.z.fraction.eq(1)].reset_index(drop=True)
        cls.view = s.table(P / "selected.csv.gz")

    def test_splits_and_targets(self):
        u = self.x
        x, k = e.endpoints(u, False)
        y, _ = e.endpoints(u, True)
        np.testing.assert_array_equal(x.anchor, y.hit)
        np.testing.assert_array_equal(x.hit, y.anchor)
        np.testing.assert_array_equal(x.late, y.early)
        self.assertEqual(int(x.both.sum()), {"copd": 8, "alz": 13, "osteo": 2}[D])
        self.assertEqual(int(x.hit.sum()), {"copd": 8, "alz": 38, "osteo": 10}[D])
        self.assertTrue(x.groupby("family").fold.nunique().eq(1).all())
        self.assertEqual(set(x.fold), set(range(4)))
        np.testing.assert_array_equal(x.hit, x.new | x.both)
        self.assertTrue(x[k].dtypes.eq(bool).all())
        self.assertFalse((x.new & x.both).any())
        s.save(P / "observations.csv.gz", x, True)
        outcomes = s.table(f.ROUND / "outcomes.csv")
        np.testing.assert_array_equal(outcomes.id, f.identifier(self.t))
        np.testing.assert_array_equal(outcomes.outcome.eq("pass"), x.hit)
        labels = json.loads((f.ROUND / "picks.json").read_text())
        self.assertEqual(set(labels), set(f.rules(self.q)))
        for a in labels.values():
            self.assertEqual((len(a), len(set(a))), (20, 20))

    def test_hidden_target_has_no_influence(self):
        study = f.w.study(self.t)
        tr, te = study.split(0, 0.5)

        def design(data):
            first, _, other, log, late, truth = f.r.views(data, False)
            return f.design(study, (first, other, log), tr, te, late[tr], truth[tr])

        before = design(self.a)
        alt = self.a.copy()
        for c in f.r.DESIGN[D]:
            alt.loc[te, c + "2"] = np.linspace(-99, 99, len(te))
        after = design(alt)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(set(self.t.family.iloc[tr]) & set(self.t.family.iloc[te]))
        with self.assertRaises(ValueError):
            r = f.r.views(self.a)
            f.raw(study, (r[0], r[2], r[3]), tr, tr[:2], r[4][tr], r[5][tr])

    def test_cutoffs(self):
        if D == "alz":
            a = pd.DataFrame(
                {
                    "tau1": [-2.0, -3.0, -3.0],
                    "viability1": [1.0, -1.0, -1.01],
                    "tau2": [-3.0] * 3,
                    "viability2": [2.0] * 3,
                }
            )
            expected = [False, True, False]
        elif D == "copd":
            a = pd.DataFrame({"growth1": [1.96, 1.97], "growth2": [1.96] * 2})
            expected = [False, True]
        else:
            a = pd.DataFrame({"activity1": [0.7, 0.699], "activity2": [0.7] * 2})
            expected = [False, True]
        _, y, _, _, _, _ = f.r.views(a)
        np.testing.assert_array_equal(y, expected)
        b = np.arange(6)[:, None]
        np.testing.assert_array_equal(
            f.logistic(b, np.zeros(len(b), bool), b), np.zeros(len(b))
        )
        np.testing.assert_array_equal(
            f.logistic(b, np.ones(len(b), bool), b), np.ones(len(b))
        )

    def test_training_record_and_drops(self):
        z = s.table(P / "training.csv")
        trained = z[(z.method == PG) & z.completed]
        self.assertEqual(len(trained), 62 if D == "copd" else 64)
        self.assertTrue((trained.pairs > 0).all())
        self.assertTrue(
            (trained.accepted == (trained.proposed > trained.initial)).all()
        )
        self.assertTrue(trained.groupby("run").seed.nunique().eq(2).all())
        self.assertEqual(
            set(z.loc[~z.completed, "run"]), {"0-25-3-All"} if D == "copd" else set()
        )
        weights = s.table(P / "weights.csv")
        np.testing.assert_allclose(weights[f.FEATURES].sum(1), 1)
        self.assertFalse((weights[f.FEATURES] < 0).any().any())
        for key, cols in f.ARMS.items():
            if not cols:
                continue
            v = weights[weights.rule.str.startswith(key + " / ")]
            self.assertEqual(len(v), 4 * len(f.SEARCH))
            self.assertFalse((v[cols] != 0).any().any())
        for col in [m for m in self.q if m.split(" / ")[-1] == PG]:
            np.testing.assert_allclose(
                self.q[col],
                0.5 * (self.q[col + " 22"] + self.q[col + " 251"]),
                rtol=1e-10,
                atol=1e-14,
            )

    def test_budget_and_held_hash(self):
        for (_, _, _), g in self.view.groupby(["reverse", "fraction", "opposite"]):
            self.assertTrue(g.groupby(["fold", "rule"]).size().eq(5).all())
            self.assertTrue(g.groupby("rule").key.nunique().eq(20).all())
        for opposite in [False, True] if D == "copd" else [False]:
            methods = self.u[
                (~self.u.reverse) & self.u.fraction.eq(1) & self.u.opposite.eq(opposite)
            ].set_index("rule")
            chosen = self.view[
                (~self.view.reverse)
                & self.view.fraction.eq(1)
                & self.view.opposite.eq(opposite)
            ]
            for name, picks in chosen.groupby("rule"):
                self.assertEqual(picks.hit.sum(), methods.at[name, "hits"])
                self.assertEqual(picks.both.sum(), methods.at[name, "both"])
                idx = (
                    self.q.sort_values(
                        ["fold", name, "key"], ascending=[True, opposite, True]
                    )
                    .groupby("fold")
                    .head(5)
                )
                np.testing.assert_array_equal(idx.key, picks.key)
        self.assertEqual(set(self.u.hits_draws), {e.B})
        self.assertTrue((self.u.correct_draws >= 0.98 * e.B).all())
        self.assertTrue(self.u.hits.between(0, 20).all())

    def test_second_source_and_absent_results(self):
        x, _ = e.endpoints(self.x, False)
        if D == "osteo":
            self.assertEqual(int(x.alp.isna().sum()), 5)
            self.assertEqual(int(x.formation_warning.isna().sum()), 5)
            self.assertEqual(int(x.low_alp.sum()), 3)
            self.assertFalse(x[x.low_alp].hit.any())
            return
        z, b = e.later(x, self.q, f.rules(self.q))
        s.save(P / "followup.csv", z, True)
        s.save(P / "followup_picks.csv.gz", b, True)
        col = "repurchase" if D == "copd" else "confirmation_repeat_positive"
        self.assertTrue(z.n.eq(x[col].count()).all())
        self.assertTrue(z.positive.eq(x[col].sum()).all())
        self.assertFalse(b[col].isna().any())
        self.assertEqual(
            b.groupby("rule").key.nunique().min(), 3 if D == "copd" else 10
        )
        if D == "copd":
            self.assertEqual(x.larger.count(), 4)
            self.assertEqual(x.larger.sum(), 2)
            self.assertTrue(x.larger[x.repurchase.isna()].isna().all())
        else:
            self.assertEqual(x.confirmation_repeat_positive.count(), 80)
            self.assertEqual(x.confirmation_repeat_positive.sum(), 25)
            self.assertEqual(x.damage.count(), 119)
            self.assertEqual(
                int((x.confirmation_repeat_positive.eq(True) & x.both).sum()), 6
            )


if __name__ == "__main__":
    unittest.main()
