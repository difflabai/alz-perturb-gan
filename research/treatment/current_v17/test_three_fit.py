"""Verify the reward, group boundaries and neural features without reading target results."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import three_fit as fit
from three_fit import m, r, search
from three_search import BASE, PG


class DesignChecks(unittest.TestCase):
    def test_early_hits_beat_global_order(self):
        y = np.arange(20) < 10
        v = np.array(
            [19, 18, 17, 16, 15, 0, 1, 2, 3, 4, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5]
        )
        other = np.arange(19, -1, -1)
        other[4], other[10] = other[10], other[4]
        g = np.zeros(len(y), dtype=int)
        pairs = m.pairs(g, np.arange(len(g)), y)
        a = np.column_stack([v, other])
        self.assertGreater(*search.quality(a, g, pairs, y, False))
        self.assertLess(*search.quality(a, g, pairs, y, True))
        self.assertEqual(5.25, search.quality(a, g, pairs, y, False)[0])

    def test_equal_order_no_pairs(self):
        ix = np.repeat(np.arange(2), 9)
        y = np.arange(18) % 3 == 0
        pairs = m.pairs(ix, ix, y)
        a = np.ones((18, 2))
        np.testing.assert_array_equal(
            search.quality(a, ix, pairs, y, False), [4.25, 4.25]
        )
        np.testing.assert_array_equal(search.quality(a, ix, pairs, y, True), [0.5, 0.5])

    def test_projection_and_exclusions(self):
        for k in search.ARMS:
            a, keep = search.mix.starts(r.FEATURES, search.GROUPS, search.ARMS[k])
            np.testing.assert_allclose(a.sum(1), 1.0)
            self.assertFalse(a[:, ~keep].any())
            s = search.mix.project(np.zeros((24, 16)), keep)
            self.assertFalse(s[:, ~keep].any())
            np.testing.assert_allclose(s.sum(1), 1.0)

    def test_constant_fit_and_replay(self):
        y = np.zeros(24, dtype=bool)
        g = np.arange(24) % 3
        x = np.ones((24, 16))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "control.json.gz"
            args = (x, x, g, np.arange(24), y, "Other assays only", {}, path)
            z, l = search.search(*args, True, False)
            w, _ = search.search(*args, False, True)
            self.assertFalse(l.completed.any())
            np.testing.assert_array_equal(z[PG], w[PG])
            np.testing.assert_array_equal(
                z[BASE], np.r_[np.full(4, 0.25), np.zeros(12)]
            )
            y[2] = True
            with self.assertRaisesRegex(ValueError, "Changed training data"):
                search.search(*args, False, True)

    def test_reject_incomplete_vectors(self):
        with self.assertRaises(ValueError):
            r.cosine(np.array([[1, np.nan]]))
        with self.assertRaises(ValueError):
            r.cosine(np.array([[0, 0]]))

    def setUp(self):
        n = 64
        self.k = np.arange(n)
        self.t = pd.DataFrame(
            {
                "key": [str(i).zfill(4) for i in self.k],
                "name": "demo",
                "family": self.k // 2,
                "fold": (self.k // 2) % 4,
                "order": self.k // 2,
            }
        )
        rand = np.random.default_rng(44)
        self.x = self.t.copy()
        for k in r.ALL:
            self.x[r.RISK[k]] = rand.normal(size=n) + r.LIMIT[k]
        self.x["low"] = rand.normal(size=n)
        self.x["high"] = rand.normal(size=n)
        self.lab = {
            k: r.cosine(rand.normal(size=(n, 6))) for k in ["chemical", "image", "rna"]
        }
        self.neural = {k: r.cosine(rand.normal(size=(n, 7))) for k in r.CELLS}
        self.v = np.ones((n, 4))

    def design(self):
        return fit.prepare(self.t, self.x, self.lab, self.v, self.neural)

    def test_exclusion(self):
        s = self.design()
        for k in range(4):
            prior = set()
            for f in fit.FRAC:
                tr, te = s.split(k, f)
                self.assertLessEqual(prior, set(tr))
                self.assertFalse(set(s.family[tr]) & set(s.family[te]))
                self.assertTrue((s.group[te] == k).all())
                prior = set(tr)
        with self.assertRaisesRegex(ValueError, "Crossed family"):
            s.predict([2], [3], np.array([0.0]), np.array([False]))

    def test_held_labels_cannot_move_features(self):
        s = self.design()
        tr, te = s.split(2, 1.0)
        y = self.x[r.RISK[r.STUDY]].to_numpy()[tr]
        target = y > r.LIMIT[r.STUDY]
        a = s.design(tr, te, y, target)
        self.x.loc[te, r.RISK[r.STUDY]] = 1.0e9
        s2 = self.design()
        b = s2.design(tr, te, y, target)
        for j, p in zip(a, b, strict=True):
            np.testing.assert_array_equal(j, p)
        self.x.loc[te, r.RISK[r.OTHER[0]]] = 1.0e9
        c = self.design().design(tr, te, y, target)
        np.testing.assert_array_equal(a[0], c[0])
        np.testing.assert_array_equal(a[1][:, 4:], c[1][:, 4:])
        self.assertFalse(np.array_equal(a[1][:, :4], c[1][:, :4]))

    def test_unknown_lab_at_zero(self):
        self.x.loc[2, "high"] = np.nan
        s = self.design()
        tr, te = s.split(1, 1.0)
        y = self.x[r.RISK[r.STUDY]].to_numpy()[tr]
        b = s.design(tr, te, y, y > r.LIMIT[r.STUDY])
        self.assertEqual(te[0], 2)
        self.assertEqual(b[1][0, 9], 0.0)
        self.assertTrue(np.isnan(b[2][0, 9]))
        self.assertTrue(np.isfinite(b[1]).all())

    def test_no_missing_scores_or_keys(self):
        t = self.t
        q = t[["key", "fold"]].assign(id=fit.first.identifier(t), demo=1.0)
        h = pd.concat([q.assign(fraction=f) for f in fit.FRAC], ignore_index=True)
        choices, ids = fit.select(h, t)
        self.assertEqual(
            ids["demo"][:5], fit.first.identifier(t[t.fold == 0]).tolist()[:5]
        )
        self.assertEqual(len(set(ids["demo"])), 20)
        self.assertTrue(choices.tied.eq(16).all())
        h.loc[0, "demo"] = np.nan
        with self.assertRaisesRegex(ValueError, "Missing score"):
            fit.select(h, t)
        with self.assertRaisesRegex(ValueError, "Changed key"):
            fit.select(h.iloc[1:], t)

    def test_shuffle_preserves_groups(self):
        g = self.t.fold.to_numpy()
        y = self.k > 27
        a, b = fit.shuffle(g, 0, self.k, y)
        np.testing.assert_array_equal(g[a], g)
        np.testing.assert_array_equal(y[a], b)
        self.assertFalse(np.array_equal(y, b))


if __name__ == "__main__":
    unittest.main()
