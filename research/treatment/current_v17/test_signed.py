"""Check signed weights and preserve the starting examples and failed fits."""

import unittest

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import signed_fit as fit
    from signed_fit import it, sg
with local_imports():
    import iteration_control as control


class Signed(unittest.TestCase):
    def test_paths(self):
        require_local(sg, fit, control, it, fit.prev, fit.cf, fit.old)
        self.assertEqual(16, len(sg.FEATURES))
        self.assertEqual(len(fit.REF), len(set(fit.REF)))
        self.assertEqual(fit.D, fit.cf.D)

    def test_scaling(self):
        a = np.arange(-8.0, 8.0)[None, :]
        x = np.vstack([a, a * 3, np.zeros_like(a)])
        v = sg.decode(x)
        np.testing.assert_allclose(v[0], v[1])
        np.testing.assert_allclose(v[2], np.full(16, 1 / 16))
        self.assertAlmostEqual(-v[0, :8].sum(), 36 / 64)
        self.assertAlmostEqual(v[0, 9:].sum(), 28 / 64)
        np.testing.assert_array_equal(np.sign(v[0]), np.sign(a[0]))
        np.testing.assert_array_equal(sg.decode(-a), -sg.decode(a))
        for invalid in [np.zeros(16), np.zeros((10, 15)), np.ones((2, 16)) * np.nan]:
            with self.assertRaises(ValueError):
                sg.decode(invalid)

    def test_proposal_rows(self):
        a = sg.decode(np.vstack([np.eye(16), -np.eye(16)]))
        rows = sg.proposal_rows(a, 22, it.PG, 1)
        self.assertEqual(sum(r["negative"] for r in rows), 16)
        self.assertEqual(len({r["digest"] for r in rows}), 32)
        self.assertTrue(all(r["active"] == 1 for r in rows))

    def test_sign_random_control(self):
        start, keep = sg.mix.starts(sg.FEATURES, sg.search.GROUPS, [])
        pools = {a: (start[:24], None) for a in sg.METHODS}
        out = sg.simple(pools, 22, keep)
        self.assertEqual(set(out), {sg.RANDOM, sg.COV, sg.LOCAL})
        fresh = sg.mix.fresh(np.random.default_rng(22), 24, keep)
        np.testing.assert_allclose(np.abs(out[sg.RANDOM]), np.abs(sg.decode(fresh)))
        self.assertTrue((out[sg.RANDOM] < 0).any())
        for k in out:
            np.testing.assert_array_equal(out[k], sg.simple(pools, 22, keep)[k])
            np.testing.assert_allclose(
                np.abs(out[k]).sum(axis=1), 1, atol=1e-12, rtol=0
            )

    def test_reuse_and_failure(self):
        x, g, y, _, _ = control.fixture()
        train = g < 3
        calls = {}

        def failed(key, examples, seed, reuse):
            self.assertNotIn(key, calls)
            calls[key] = reuse
            return {"status": "LinAlgError"}, None

        w, _, table, rows = sg.optimize(
            x[train], g[train], np.flatnonzero(train), y[train], failed
        )
        self.assertEqual(len(calls), 14)
        self.assertEqual(sum(calls.values()), 8)
        self.assertEqual(len(table), 40)
        self.assertEqual(table.fit.sum(), 14)
        self.assertEqual(table.proposals.eq(0).sum(), 16)
        self.assertFalse(any(r["method"] in (sg.PG, sg.FIXED) for r in rows))
        for rule in [it.PG, it.FIXED, it.ROUND1]:
            np.testing.assert_array_equal(w[rule], w[it.BASE])

    def test_held_scores(self):
        t, _q, _x, _y, z, c = fit.frozen()
        v = fit.table(fit.prev.P / "scores.csv.gz")
        self.assertTrue(v[fit.old.META].equals(z[fit.old.META]))
        for col in fit.REF + [it.BASE, it.ELITE]:
            np.testing.assert_array_equal(z[fit.HISTORY.get(col, col)], v[col])
        self.assertEqual(len(z), len(t) * 3)
        self.assertTrue(c.groupby(["fraction", "fold", "rule"]).size().eq(5).all())
        self.assertTrue(
            c.groupby(["fraction", "fold", "rule"]).key.nunique().eq(5).all()
        )
