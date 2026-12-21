"""Checks of training-only directions, equal budgets, and family-held orders."""

import json
import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import directions_fit as model
    from directions_fit import GAUSS, INIT, PG, RESAMPLE, P, fit, it
with local_imports():
    import directions_rank as rank


class DirectionTests(unittest.TestCase):
    def test_reconstruction(self):
        rng = np.random.default_rng(13)
        z = rng.normal(size=(54, 16))
        w = rng.dirichlet(np.ones(16), size=24)
        system, r, c = model.axes(w, z)
        a, dec, mu = system
        self.assertEqual(r, 15)
        self.assertEqual(a.shape, (24, 4))
        self.assertAlmostEqual(np.abs(a).max(), 1)
        self.assertTrue(np.all(a[np.abs(a).argmax(axis=0), np.arange(4)] > 0))
        # Independently reconstruct the best rank-four approximation to training scores.
        x = z - z.mean(0)
        scores = (w - mu) @ x.T
        u, s, v = np.linalg.svd(scores, full_matrices=False)
        np.testing.assert_allclose(
            a @ dec @ x.T, (u[:, :4] * s[:4]) @ v[:4], atol=1e-12, rtol=0
        )
        self.assertAlmostEqual(
            c,
            1
            - np.linalg.norm(scores - a @ dec @ x.T) ** 2 / np.linalg.norm(scores) ** 2,
        )
        other, _, _ = model.axes(w, z + 5)
        np.testing.assert_allclose(a @ dec, other[0] @ other[1], atol=1e-12)
        _, keep = it.mix.starts(it.FEATURES, it.search.GROUPS, [])
        q = model.restore(np.full((24, 4), -20.0), system, keep)
        self.assertTrue(np.all(q >= 0))
        np.testing.assert_allclose(q.sum(1), 1.0, atol=1.0e-12)
        with self.assertRaises(ValueError):
            model.restore(np.zeros((24, 16)), system, keep)

    def test_small_rank(self):
        z = np.ones((6, 16))
        self.assertEqual(model.axes(np.full((24, 16), 1 / 16), z), (None, 0, 0))
        with self.assertRaises(ValueError):
            model.axes(np.ones((10, 16)), z)
        with self.assertRaises(ValueError):
            model.axes(np.ones((24, 16)), z * np.nan)

    def test_controls(self):
        x = np.eye(24, 4)
        for name in (GAUSS, RESAMPLE):
            p = model.simple(name, x, 42)
            np.testing.assert_array_equal(p, model.simple(name, x, 42))
            self.assertFalse(np.array_equal(p, model.simple(name, x, 41)))
        with self.assertRaises(ValueError):
            model.simple(PG, x, 1)

    def test_checkpoints(self):
        a = np.eye(24, 4)
        p = dict(
            **model.key_data(a, 22, False),
            steps=[{"step": 0, "raw": a.tolist()}],
            calls=0,
            pullbacks=0,
            status="completed",
        )
        np.testing.assert_array_equal(model.validate(p, a, 22, False), a)
        with self.assertRaises(ValueError):
            model.validate(p, a, 251, False)
        with self.assertRaises(ValueError):
            model.validate(p, a, 22, True)
        with self.assertRaises(ValueError):
            model.validate(dict(p, pullbacks=1), a, 22, False)

    def test_ranking_and_ties(self):
        x = np.eye(7)
        keys = pd.Series(list("ABCDEFG"))
        w = np.array([[1.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0]])
        self.assertEqual(rank.explore(x, w, keys).tolist(), [list("CABDF")])
        with self.assertRaises(ValueError):
            rank.explore(x, w, keys[::-1])
        with self.assertRaises(ValueError):
            rank.shortlist(x[:4])

    def test_budgets(self):
        z = pd.read_csv(P / "training.csv.gz")
        self.assertTrue(z.status.eq("completed").all())
        self.assertEqual(len(z), 512)
        self.assertTrue(z.draws.eq(24).all())
        self.assertEqual(set(z.method), {PG, INIT, GAUSS, RESAMPLE})
        self.assertTrue(z.loc[z.method.eq(PG), "calls"].eq(1200).all())
        self.assertTrue(z.loc[~z.method.eq(PG), "calls"].eq(0).all())
        self.assertTrue((z["rank"] >= 4).all())
        self.assertTrue(z.captured.between(0, 1).all())
        self.assertTrue((z.after >= z.before).all())
        f = z[~z.shuffled & z.fraction.eq(1) & z.method.eq(PG)]
        self.assertEqual(len(f), 32)
        self.assertTrue((f.pullbacks <= f.calls).all())
        for k in range(4):
            for job in fit.data.jobs(k):
                rank.same_noise(P / "draws", job)

    def test_real_panel(self):
        self.assertEqual(rank.receipt(), json.loads((P / "lock.json").read_text()))
        v = pd.read_csv(P / "reached.csv.gz")
        self.assertTrue(v.key.is_unique)
        self.assertFalse(v.groupby("family").fold.nunique().gt(1).any())
        self.assertEqual(v[v.chosen].groupby("fold").size().tolist(), [5] * 4)
        self.assertEqual(v.times_proposed.sum(), 4 * 192 * 5)
        u = v[v.familiar & v.result.eq("pass")]
        self.assertGreater(len(u), 0)
        self.assertEqual(u.times_proposed.sum(), 0)
        b = pd.read_csv(P / "diversity.csv")
        a = b[b.fraction.eq(1) & ~b.shuffled & b.method.eq(PG)]
        self.assertEqual(a.reached.sum(), (v.times_proposed > 0).sum())
        self.assertEqual(a.outside_start.sum(), 0)
        self.assertEqual(a.final_outside_start.sum(), 0)
        self.assertTrue(b.draws.eq(192).all())

    def test_decision(self):
        t = pd.read_csv(P / "tests.csv")
        self.assertEqual(set(t.rule), set(rank.CHECKS))
        self.assertEqual(len(t), 22)
        self.assertTrue(t.draws.eq(10000).all())
        d = json.loads((P / "decision.json").read_text())
        self.assertFalse(d["advance_to_independent_test"])
        self.assertEqual(d["hits"] + d["unknown"] + d["failed"], 20)
        self.assertFalse(t.met.all())


if __name__ == "__main__":
    unittest.main()
