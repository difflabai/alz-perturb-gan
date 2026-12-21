"""Tests of signs, integration and the outcome-blind lists."""

import unittest

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports

with local_imports():
    import second_gene_rank as r
    from second_gene_rank import f


class Inputs(unittest.TestCase):
    def test_strata(self):
        ix = f.stratified(np.array([0.125, 0.125, 0.75]))
        np.testing.assert_array_equal(ix, [2, 2, 2, 2, 2, 2, 0, 1])
        for invalid in [[], [0], [1, np.nan], [-1, 2]]:
            with self.assertRaises(ValueError):
                f.stratified(np.array(invalid))

    def test_mass(self):
        y = np.tile([[1.0, 0], [0, 0.5]], (4, 1))
        p = np.tile([0.1, 0.8], 4)
        a, b, c = f.combine(p, y)
        np.testing.assert_allclose(a, [0.2, 0.8])
        np.testing.assert_allclose(b, [1, 0])
        np.testing.assert_allclose(c, [0, 1])
        with self.assertRaises(ValueError):
            f.combine(p, 2 * y)
        with self.assertRaises(ValueError):
            f.combine(np.zeros_like(p), y)

    def test_not_a_conditional_softmax(self):
        z = torch.zeros((2, 13), dtype=torch.float32)
        p = f.prob(z, [0, 1])
        np.testing.assert_allclose(p, np.ones((2, 2)) / 13)
        z[0, -1] = torch.nan
        with self.assertRaises(ValueError):
            f.prob(z, [0, 1])

    def test_sign_and_blank(self):
        x = np.zeros((2, 5, 3), float)
        x[0, :, 0] = 1
        x[1, :, 1] = 1
        x[1, 1:4, :] = [0, 0, 1]
        y = r.by_position(x)
        np.testing.assert_array_equal(y["balanced"], [[0, 1, -1]])
        np.testing.assert_array_equal(y["positive"] + y["negative"], y["balanced"])
        np.testing.assert_array_equal(y["odd"], y["balanced"])
        x[0, 2] = 0
        with self.assertRaises(ValueError):
            r.by_position(x)

    def test_opposes(self):
        np.testing.assert_allclose(
            r.daily.cosine(np.eye(2), np.array([0, -1.0])), [0, 1]
        )
        with self.assertRaises(ValueError):
            r.daily.cosine(np.eye(2), np.zeros(2))

    def test_order(self):
        a = pd.DataFrame(
            {
                "parent": ["z", "a"],
                "trial": ["x", "y"],
                "drug": ["Z", "A"],
                "foo": [0.2, 0.2],
            }
        )
        t, _, picks = r.rank_panel(a, "daily", {"foo": "example"}, 1)
        self.assertEqual(picks, {"example": ["a"]})
        self.assertEqual(t.trial.tolist(), ["y", "x"])
        with self.assertRaises(ValueError):
            r.rank_panel(a.assign(foo=np.nan), "daily", {"foo": "example"}, 1)

    def test_diagnostics(self):
        keys, t, m = f.frozen()
        p = f.read(f.P / "diagnostics.csv")
        self.assertEqual(int(p.repeated.sum()), 8)
        self.assertEqual(len(keys) - 1, r.NPANEL[2])
        for v in m.values():
            np.testing.assert_allclose(v[:, :4].sum(2), 1, atol=1.0e-6)
            self.assertTrue(np.isfinite(v).all())
        self.assertTrue(p.minus_wins.between(0, 8).all())
        self.assertTrue((p.joint > 0).all())
        self.assertTrue((p.joint <= p["minus"] + 1e-5).all())
        self.assertEqual(set(p.state), set(m))
        self.assertEqual(len(t), m["generated"].shape[-1])

    def test_replay(self):
        r.run(True)
        a, b = r.frozen()
        self.assertEqual(set(a.panel), set(r.TODAY))
        self.assertEqual(set(b.loc[b.primary, "method"]), {r.MAIN})
        for panel, sub in b.groupby("panel"):
            self.assertEqual(sub.primary.sum(), 1)
            picks = a[(a.panel == panel) & a.picked].groupby("method").size()
            self.assertTrue(picks.eq(sub.k.iloc[0]).all())
            self.assertEqual(len(picks), len(sub))
