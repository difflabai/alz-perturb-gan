"""Check signed queries, equal drug weight, family isolation, controls and missing runs."""

import copy
import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import molecule_eval as e
require_local(e)
f, a, p, m = e.f, e.a, e.p, e.m


class Panels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f.setup()
        cls.df = m.freeze(True, False)

    def test_panel(self):
        x = self.df
        counts = (len(x), x.key.nunique(), x.family.nunique())
        self.assertEqual(counts, m.EXPECTED[:3])
        self.assertEqual(x.groupby("family").fold.nunique().max(), 1)
        keys = x[["key", "family"]].drop_duplicates()
        self.assertEqual(m.folds(keys), m.folds(keys.iloc[::-1]))
        for fold in range(m.K):
            full, qs = m.split(x, fold)
            for half in (True, False):
                u, q = m.split(x, fold, half)
                self.assertTrue(qs.equals(q))
                self.assertNotIn("y", q)
                for k in ("trial", "key", "family"):
                    self.assertFalse(set(u[k]) & set(q[k]))
                expected = (full.key.nunique() + 1) // 2 if half else full.key.nunique()
                self.assertEqual(u.key.nunique(), expected)
                self.assertTrue(set(u.trial) <= set(full.trial))
                self.assertGreaterEqual(expected, 3)

    def test_encoding(self):
        x = self.df
        for arm in f.ARMS:
            for fold in range(m.K):
                u, q, d = f.inputs(x, arm, fold)
                column, _smooth, _half = f.ARMS[arm]
                n = len(u)
                z, w, sd = d["z"], d["w"], d["sd"]
                self.assertEqual(z.shape, (2 * n, 2 + bool(column)))
                np.testing.assert_array_equal(z[:n], -z[n:])
                np.testing.assert_allclose(w @ z**2, 1, rtol=0, atol=1e-12)
                for drug in set(u.key):
                    sel = u.key.eq(drug).to_numpy()
                    self.assertAlmostEqual(w[:n][sel].sum(), 0.5 / u.key.nunique())
                if column:
                    values = u.groupby("key")[column].first()
                    self.assertAlmostEqual(d["center"], values.mean())
                    reconstructed = (d["query"] * sd[:-1])[:, 1] + d["center"]
                    np.testing.assert_allclose(
                        reconstructed, q[column], rtol=0, atol=1e-12
                    )
                    keys = sorted(set(u.key))
                    assign = dict(
                        zip(
                            keys,
                            np.roll(values.to_numpy(), 1 if arm == "rotated" else 0),
                            strict=True,
                        )
                    )
                    np.testing.assert_allclose(
                        (z[:n] * sd)[:, 1] + d["center"],
                        u.key.map(assign),
                        rtol=0,
                        atol=1e-12,
                    )
        with self.assertRaises(ValueError):
            f.encode(u, q.assign(y=0), None)
        with self.assertRaises(ValueError):
            f.encode(u, q.assign(family=u.family.iloc[0]), "generated")
        with self.assertRaises(ValueError):
            f.encode(u, q, None, True)

    def test_leak(self):
        x = self.df
        changed = x.copy()
        changed.loc[x.fold == 0, "y"] = 1e5
        for arm in f.ARMS:
            d1, d2 = [f.inputs(v, arm, 0)[2] for v in (x, changed)]
            for k in d1:
                np.testing.assert_array_equal(d1[k], d2[k])
        b, v = (pd.DataFrame(p.baseline(t)) for t in (x, changed))
        self.assertEqual(len(b), 2 * len(x))
        pd.testing.assert_frame_equal(b[b.fold == 0], v[v.fold == 0])

    def test_control(self):
        u, q, d = f.inputs(self.df, "clinical", 0)
        u = pd.concat([u, u.assign(x=-u.x, y=-u.y)], ignore_index=True)
        z = a.simple(u, q)
        local = p.estimate(d, drugs=u.key.nunique())
        np.testing.assert_allclose(local.pred, z.local, rtol=0, atol=1e-12)
        np.testing.assert_allclose(local.line, z.origin, rtol=0, atol=1e-12)
        draw = np.random.default_rng(42).normal(size=(4096, 2))
        prior = f.old.predict(q[["trial", "key", "drug", "x"]], draw, d["sd"])
        new = p.estimate(d, draw)
        np.testing.assert_allclose(prior.pred, new.pred, rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            prior.minimum_support, new.support, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(prior.line, new.line, rtol=1e-11, atol=1e-11)

    def test_signed(self):
        u, _q, d = f.inputs(self.df, "molecule", 0)
        draw = np.random.default_rng(194).normal(size=(4096, 3))
        for z in (draw, None):
            r = p.estimate(d, z, u.key.nunique())
            w = p.estimate(dict(d, query=-d["query"]), z, u.key.nunique())
            np.testing.assert_allclose(r["pred"], -w["pred"], atol=1e-13)
            np.testing.assert_allclose(r["line"], -w["line"], atol=1e-13)
            self.assertTrue((r.support >= 1).all())
        scaled = p.estimate(d, drugs=u.key.nunique())
        n = u.key.nunique()
        A = d["z"][:, :2]
        b = d["z"][:, 2]
        root = np.sqrt(d["w"] * n)
        beta = np.linalg.lstsq(
            np.vstack((A * root[:, None], [0, np.sqrt(2)])),
            np.r_[root * b, 0],
            rcond=None,
        )[0]
        np.testing.assert_allclose(
            scaled.line, d["query"] @ beta * d["sd"][-1], rtol=1e-12, atol=1e-12
        )

    def test_complete_and_failed_jobs(self):
        # Use the real split IDs and synthetic predictions to exercise the full grading path.
        x = self.df.assign(y=1.0)
        base = pd.concat(
            [
                x[m.ID].assign(half=h, **{k: 0.0 for k in p.SIMPLE})
                for h in (True, False)
            ],
            ignore_index=True,
        )
        jobs = pd.DataFrame(f.JOBS, columns=["arm", "fold", "seed"]).assign(
            status="ok", failed_at=-1
        )
        g = (
            jobs[["arm", "fold", "seed"]]
            .merge(x[m.ID], on="fold")
            .merge(pd.DataFrame({"step": f.STEPS}), how="cross")
        )
        g = g.assign(
            pred=(g.arm == e.PRIMARY).astype(float),
            line=0.0,
            support=100.0,
            outside=False,
            x_outside=False,
            score_outside=False,
        )
        cache = {
            "baseline": base,
            "runs": jobs,
            "individual": g,
            "forecasts": p.combine(g).reset_index(drop=True),
        }
        tables = e.grade(x, cache)
        self.assertTrue(e.decision(tables["comparisons"])["qualified"])
        self.assertEqual(
            len(tables["scores"]), 2 * len(p.SIMPLE) + 6 * len(f.ARMS) * len(f.STEPS)
        )
        with self.assertRaises(ValueError):
            e.panels(x, {**cache, "individual": g.iloc[:-1]})
        with self.assertRaises(ValueError):
            e.panels(x, {**cache, "forecasts": cache["forecasts"].assign(line=1.0)})
        jobs.loc[0, ["status", "failed_at"]] = ["FloatingPointError", 3000]
        lost = (
            (g.arm == jobs.arm.iloc[0])
            & (g.fold == jobs.fold.iloc[0])
            & (g.seed == jobs.seed.iloc[0])
            & (g.step == 3000)
        )
        cut = g[~lost]
        cache.update(individual=cut, forecasts=p.combine(cut).reset_index(drop=True))
        result = e.grade(x, cache)
        self.assertFalse(e.decision(result["comparisons"])["qualified"])
        q = result["scores"]
        targets = q.loc[(q.method == e.PRIMARY) & (q.step == 3000)]
        self.assertEqual(targets.mae.isna().sum(), 2)
        self.assertTrue(targets[targets.seed == "both"].scored.item() < len(x))
        self.assertEqual(targets.mae.dropna().item(), 0.0)

    def test_draw(self):
        with torch.random.fork_rng(devices=[]):
            old = a.draw(f.model(22, 2), 22)
            new = f.sample(f.model(22, 2), 22, 2)
            np.testing.assert_array_equal(old, new)
            self.assertEqual(f.sample(f.model(22, 3), 22, 3).shape, (4096, 3))

    def test_receipt(self):
        root = (
            Path(os.environ["MOLECULE_TEST_ROOT"])
            if os.environ.get("MOLECULE_TEST_ROOT")
            else p.MODEL
        )
        if not root.exists():
            self.skipTest("Fit has not been recorded")
        opts = []
        for arm in ("clinical", "molecule"):
            for seed in a.SEEDS:
                _, _, rows, *_ = p.one(self.df, root, arm, 0, seed)
                opts.extend(rows)
        t = pd.DataFrame(opts)
        both = p.combine(t)
        self.assertEqual(len(t), 2 * len(both))
        self.assertTrue((both.seeds == 2).all())
        self.assertEqual(len(p.combine(t.iloc[1:])), len(both) - 1)
        with self.assertRaises(ValueError):
            p.combine(pd.concat([t, t.iloc[:1]]))


class Metrics(unittest.TestCase):
    def test_scoring(self):
        x = pd.DataFrame(
            {
                "key": ["a", "b", "b"],
                "trial": ["1", "2", "3"],
                "family": ["c", "d", "d"],
                "drug": ["A", "B", "B"],
                "fold": [0, 1, 1],
                "y": [1, -1, 1],
            }
        )
        good = e.error_rows(x, ("mock", 750, "both"), np.array([5.0, -1.0, 1.0]))
        _, s = e.aggregate(good)
        self.assertAlmostEqual(s.mae.item(), 2)
        self.assertAlmostEqual(s.direction.item(), 1)
        self.assertAlmostEqual(s.bias.item(), 2)
        g = e.error_rows(x, ("mock", 750, "both"), np.array([5.0, np.nan, 1.0]))
        _, s = e.aggregate(g)
        self.assertTrue(np.isnan(s.mae.item()))
        self.assertEqual(s.covered.item(), 1)
        self.assertEqual(s.scored.item(), 2)

    def test_resampling(self):
        names, w, omit = e.resampling(["a", "b", "a"])
        self.assertEqual(list(names), ["a", "b"])
        self.assertEqual(w.shape, (10000, 3))
        np.testing.assert_array_equal(w[:, 0], w[:, 2])
        np.testing.assert_allclose(w.sum(axis=1), 1)
        np.testing.assert_array_equal(omit, [[0, 1, 0], [0.5, 0, 0.5]])
        np.testing.assert_array_equal(w, e.resampling(["a", "b", "a"])[1])

    def test_decision(self):
        row = {
            "available": True,
            "overall": True,
            "each_seed": True,
            "after_removal": True,
            "upper": -0.1,
        }
        self.assertTrue(e.calibration(row))
        for k in row:
            bad = copy.copy(row)
            bad[k] = 0
            self.assertFalse(e.calibration(bad))
        t = pd.DataFrame({"control": e.REQUIRED}).assign(
            model=e.PRIMARY, passes=True, required=True, available=True
        )
        self.assertTrue(e.decision(t)["qualified"])
        t.at[0, "passes"] = False
        self.assertFalse(e.decision(t)["qualified"])
        with self.assertRaises(ValueError):
            e.decision(t.iloc[1:])

    @unittest.skipUnless(p.LOCK.exists(), "All model fits required")
    def test_scores(self):
        data, cache = p.locked()
        t = e.run(True)
        self.assertEqual(
            len(t["scores"]), 2 * len(p.SIMPLE) + 6 * len(f.ARMS) * len(f.STEPS)
        )
        self.assertEqual(len(t["by_drug"]), len(t["scores"]) * data.key.nunique())
        with self.assertRaises(ValueError):
            e.panels(data, {**cache, "individual": cache["individual"].iloc[:-1]})
        with self.assertRaises(ValueError):
            e.panels(data, {**cache, "baseline": cache["baseline"].iloc[1:]})


if __name__ == "__main__":
    unittest.main()
