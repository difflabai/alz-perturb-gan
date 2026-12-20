"""Check the family split, both target coordinates and locked holds for the paired example."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import paired_eval as e
import paired_fit as f


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = f.frozen()

    def test_train_only(self):
        # The fitted transform and both predictions must ignore every guard and test label.
        gen = np.random.default_rng(2)
        n = 96
        index = np.arange(n)
        fam = np.repeat(index[::2] // 2, 2)
        x = gen.normal(size=(n, 16))
        k = x @ x.T
        a = f.m.Study(
            fam,
            fam % 4,
            fam,
            x,
            {j: k for j in (1, 4, 5, 9, 11, 13, 15)},
            np.ones((n, 4)),
        )
        a.validate()
        y = gen.normal(size=(n, 2))
        tr, g, te, pool = f.masks(a, 1, 1.0)
        q = np.r_[g, te]
        data = f.build(a, tr, q, y[tr])
        noise = y.copy()
        noise[q] = gen.normal(size=(len(q), 2)) * 1e6
        for left, right in zip(data, f.build(a, tr, q, noise[tr]), strict=True):
            np.testing.assert_array_equal(left, right)
        captured = []

        def intercept(_example, k, frac, name, seed, batch, refit, check):
            captured.append([v.copy() for v in batch])
            raise StopIteration("enough")

        table = pd.DataFrame({"key": index, "family": fam})
        for labels in [y, noise]:
            with patch.object(f, "train", intercept), self.assertRaises(StopIteration):
                f.run_one(table, a, None, labels, 1, 1.0, None, False, False)
        self.assertEqual(len(captured), 2)
        for i in (0, 1, 2, 4):
            np.testing.assert_array_equal(captured[0][i], captured[1][i])
        self.assertFalse(np.array_equal(captured[0][3], captured[1][3]))
        first, second = f.input_matrix(data, f.BARE)
        np.testing.assert_array_equal(first[:, -2:], 0)
        np.testing.assert_array_equal(second, f.rank(y[tr], y[tr]))
        np.testing.assert_allclose(second.mean(0), 0, atol=1e-14)
        # Verify that fitting both centered columns gives a separate ridge per column.
        inputs, scores = f.input_matrix(data, f.MAIN)
        for j in range(2):
            np.testing.assert_allclose(
                inputs[:, 16 + j],
                f.m.linear(inputs[: len(tr), :16], scores[:, j], inputs[:, :16]),
                atol=1e-12,
            )
        for name, omit in f.HIDE.items():
            mat, _ = f.input_matrix(f.build(a, tr, q, y[tr], omit), name)
            self.assertEqual(mat.shape[1], 18 - len(omit))
        self.assertEqual(len(tr) + len(g), len(pool))
        with self.assertRaises(ValueError):
            f.build(a, tr, np.r_[te, tr[0]], y[tr])

    def test_real_partitions(self):
        p = f.s.table(f.ROOT / "samples.csv.gz")
        for (_, frac), v in p.groupby(["fold", "fraction"]):
            self.assertEqual(set(v.key), set(self.t.key))
            self.assertTrue(v.key.is_unique)
            self.assertTrue(v.groupby("family").role.nunique().eq(1).all())
            self.assertTrue({"test", "guard", "fit"} <= set(v.role))
            self.assertEqual(v.role.eq("test").sum() > 0, True)

    def test_rank(self):
        p = np.array([[1, 2], [1, 3], [1, 3], [2, 5]], float)
        r = f.rank(p, np.array([[1.0, 3.0], [3.0, 1.0]]))
        np.testing.assert_array_equal(r, [[-0.25, 0], [1, -1]])
        with self.assertRaises(ValueError):
            f.rank(p, p[:, :1])
        with self.assertRaises(ValueError):
            f.rank(p, p * np.nan)
        q = np.array([[-0.3, -0.7], [0.2, 0.5]])
        with patch.object(f, "D", "alz"):
            np.testing.assert_array_equal(f.activity(q), q[:, 0])
            np.testing.assert_allclose(f.extra(q, [0, -0.4]), [-0.3, -0.9])
        for d in ("copd", "osteo"):
            with patch.object(f, "D", d):
                np.testing.assert_allclose(f.activity(q), [-0.7, 0.2])

    def test_unedited_example(self):
        self.assertEqual(f.pg.VERSION, "0.19.0")
        self.assertEqual(f.pg.STEPS, (100, 400))
        self.assertEqual(f.pg.SEEDS, (22, 251))
        with self.assertRaises(ValueError):
            f.pg.original(f.ROOT / "synthetic.json")
        f.paired_check.gate(json.loads((f.ROOT / "synthetic.json").read_text()))
        train = f.s.table(f.ROOT / "training.csv")
        self.assertEqual(len(train), 176)
        self.assertTrue(
            train.groupby(["fold", "fraction", "method", "seed"])
            .steps.agg(list)
            .map(lambda a: a == [100, 400])
            .all()
        )
        self.assertTrue(
            train.loc[train.method != f.SQUARE, "dense"]
            .astype(int)
            .eq(train.loc[train.method != f.SQUARE, "steps"])
            .all()
        )
        self.assertEqual(train[train.method.eq(f.SQUARE)].shape[0], 48)
        self.assertEqual(len(list((f.ROOT / "runs").glob("*.json.gz"))), 88)

    def test_locked_lists(self):
        for name, folder, _ in f.studies():
            scores = f.s.table(f.ROOT / (name + ".csv.gz"))
            p, picks = f.board(self.t, scores)
            self.assertEqual(json.loads((folder / "picks.json").read_text()), picks)
            self.assertTrue(p.groupby(["rule", "fraction", "fold"]).size().eq(5).all())
            for a in picks.values():
                self.assertEqual(len(set(a)), 20)
            outcome = f.s.table(folder / "outcomes.csv").set_index("id").outcome
            summary = f.s.table(f.ROOT / (name + "_summary.csv"))
            target = summary.loc[summary.fraction.eq(1)].set_index("rule")
            for rule, ids in picks.items():
                self.assertEqual(
                    int(outcome.loc[ids].eq("pass").sum()), target.at[rule, "hits"]
                )
            self.assertEqual(
                e.judge(summary),
                json.loads((f.ROOT / (name + "_decision.json")).read_text()),
            )
            with self.assertRaises(ValueError):
                e.align(self.t, scores.iloc[:5])


if __name__ == "__main__":
    unittest.main()
