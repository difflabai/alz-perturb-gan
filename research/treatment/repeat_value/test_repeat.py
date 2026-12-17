"""Check plate weights, held predictions, budgets and published counts."""

import itertools
import unittest

import numpy as np
import pandas as pd

import display
from evaluate import DIRECT, FULL, PG, SIMPLE, load, losses, outcome, pair
from forecast import permuted
from roster import SLOTS, UNIT, cutoff, development, mass, read
from vary import RULES, independent, orders, rank_cdf


class TestRepeat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all, cls.methods = load()
        cls.test = cls.all[cls.all.common].reset_index(drop=True)
        cls.z = outcome(cls.test[cls.test.pert_dose.eq(10)], False).reset_index(
            drop=True
        )

    def test_design(self):
        tr = development()
        self.assertFalse(set(tr.family) & set(self.all.family))
        self.assertFalse(set(tr.inchikey) & set(self.all.inchikey))
        self.assertFalse(set(tr.key) & set(self.all.key))
        self.assertEqual(len(self.methods), 49)
        self.assertTrue(np.isfinite(self.test[SLOTS]).all().all())
        self.assertTrue(tr.groupby("family").fold.nunique().eq(1).all())
        self.assertAlmostEqual(mass(tr).sum(), tr.key.nunique())
        self.assertTrue(
            self.test.loc[self.test.controls.lt(4), "adjusted"]
            .eq(self.test.loc[self.test.controls.lt(4), "direct"])
            .all()
        )
        np.testing.assert_allclose(self.test[DIRECT], self.test.direct)

    def test_pairs(self):
        methods = [DIRECT, SIMPLE, FULL, PG + " / 22", PG + " / 251"]
        for cross in [False, True]:
            t = outcome(self.z, cross)
            actual = losses(t, methods).set_index("key")
            for k, g in t.groupby("key"):
                f = g[methods].to_numpy()
                y = g.direct.to_numpy()
                allow = ~np.eye(len(g), dtype=bool)
                if cross:
                    u = g.project.to_numpy()
                    allow &= u[None, :] != u[:, None]
                i, j = np.where(allow)
                expected = ((f[i] - y[j, None]) ** 2).mean(0)
                np.testing.assert_allclose(
                    actual.loc[k, methods].astype(float),
                    expected,
                    rtol=1e-9,
                    atol=1e-14,
                )

    def test_mass(self):
        for cross in [False, True]:
            t = outcome(self.test, cross)
            np.testing.assert_allclose(t.groupby("key").weight.sum(), 1)
            by = t.groupby(UNIT).weight.sum().reset_index()
            np.testing.assert_allclose(
                by.weight, 1 / by.groupby("key").key.transform("size")
            )
            fixed = pair(t, cross)
            self.assertTrue(fixed.rna_plate.ne(fixed.second_rna_plate).all())
            self.assertTrue(fixed.hit.eq(fixed.direct.gt(cutoff())).all())
            self.assertTrue(fixed.second_hit.eq(fixed.second_direct.gt(cutoff())).all())
            if cross:
                self.assertTrue(fixed.project.ne(fixed.second_project).all())

    def test_shuffle(self):
        x = self.test
        ix = permuted(x)
        np.testing.assert_array_equal(np.sort(ix), np.arange(len(ix)))
        np.testing.assert_array_equal(
            x[["plates", "pert_dose"]].to_numpy()[ix],
            x[["plates", "pert_dose"]].to_numpy(),
        )
        np.testing.assert_array_equal(x.key.to_numpy()[ix], x.shuffled_key)
        a, b = orders(self.z, 50)
        self.assertTrue((a != b).all())
        np.testing.assert_array_equal(
            self.z.key.to_numpy()[a], self.z.key.to_numpy()[b]
        )

    def test_exact_example(self):
        np.testing.assert_allclose(rank_cdf([0.5, 0.5, 1]), [0, 0.25, 0.75, 1])
        # Enumerate every ordered pair on three tiny drugs with a tied score.
        rows = []
        for key, v in zip("abc", [[2, 3, 0], [1, 2], [1, 0, 4]], strict=True):
            for i, a in enumerate(v):
                rows.append(
                    dict(
                        key=key,
                        hit=int(a > 0),
                        plates=len(v),
                        next_hit=(sum(b > 0 for b in v) - (a > 0)) / (len(v) - 1),
                        growth="clear",
                        **{r: a for r in RULES},
                    )
                )
        z = pd.DataFrame(rows)
        table = independent(z)
        options = [
            list(itertools.permutations(g.index, 2)) for _, g in z.groupby("key")
        ]
        for cap in [1, 2, 3]:
            total = []
            for draws in itertools.product(*options):
                picks = sorted(
                    [(i, j) for i, j in draws if z.hit[i]],
                    key=lambda ij: (-z[DIRECT][ij[0]], z.key[ij[0]]),
                )[:cap]
                total.append([len(picks), sum(z.hit[j] for i, j in picks)])
            r = table[table.method.eq(DIRECT) & table.budget.eq(cap)].iloc[0]
            np.testing.assert_allclose(np.mean(total, 0), [r.tests, r.both])

    def test_displays(self):
        p = pair(self.z, False)
        self.assertEqual(set(p.key), set(display.MED))
        self.assertEqual(set(p[p.hit.eq(1) & p.second_hit.eq(1)].key), display.AGAIN)
        for key in display.FIRST:
            self.assertIn("#repeat-value", display.note(key))
        b = read("shuffles.csv")
        s = b[b.method.eq(DIRECT) & b.policy.eq("Half")].iloc[0]
        self.assertIn(f"{round(s.retained * 100, 1):g}%", display.svg())
        self.assertLess(s.retained, 1)
        self.assertTrue((b.both <= b.tests).all())
        a = read("expected.csv")
        for _, g in a.groupby("method"):
            self.assertTrue(g.both.is_monotonic_increasing)
        self.assertTrue(a.retained.le(1 + 1e-10).all())


if __name__ == "__main__":
    unittest.main()
