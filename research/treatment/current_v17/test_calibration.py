"""Small, auditable examples for whole-block forecasts and paired performance."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import calibration_core as c
    import calibration_fit as fit


def panel():
    t = pd.DataFrame(
        {
            "id": list("abcdefghijklm"),
            "block": ["A"] * 6 + ["B"] * 7,
            "family": list("abcdefahijklm"),
        }
    )
    return t.assign(key=t.id, um=1.0, sample=t.id, name=t.id)


class Transfer(unittest.TestCase):
    def test_split(self):
        t = pd.concat(
            [panel(), panel().assign(family=lambda x: x.family + "2")],
            ignore_index=True,
        )
        for block in ("A", "B"):
            earlier = set()
            for frac in c.FRACS:
                a, b = c.split(t, block, frac)
                self.assertFalse(set(t.family.iloc[a]) & set(t.family.iloc[b]))
                self.assertFalse(set(t.block.iloc[a]) & set(t.block.iloc[b]))
                self.assertNotIn("a", set(t.family.iloc[a]))
                self.assertTrue(earlier <= set(a))
                earlier = set(a)

    def test_ridge_matches_direct_solve(self):
        rng = np.random.default_rng(6432)
        x = rng.normal(size=(14, 6))
        y = rng.normal(size=(9, 5))
        train = np.arange(9)
        test = np.arange(9, 14)
        z = x - x[train].mean(0)
        scale = np.square(z[train]).sum() / len(train)
        a = z[train]
        truth = y.mean(0) + z[test] @ np.linalg.solve(
            a.T @ a + scale * np.eye(6), a.T @ (y - y.mean(0))
        )
        k = x @ x.T
        k[np.ix_(test, test)] = np.nan
        np.testing.assert_allclose(c.weights(k, train, test) @ y, truth, atol=1e-12)
        with self.assertRaises(ValueError):
            c.weights(k, train, train)

    def test_constant_and_ties(self):
        tr = np.arange(5)
        te = np.arange(5, 6)
        k = np.ones((6, 6))
        np.testing.assert_allclose(c.weights(k, tr, te), 0.2)
        k[-1, :5] = [0.8, 0.6, 0.6, 0.6, 0.5]
        np.testing.assert_allclose(
            c.neighbor(k, tr, te), [[1 / 3, 2 / 9, 2 / 9, 2 / 9, 0]]
        )
        um = np.tile([1, 1, 10], 15)
        idx = c.permute(um)
        self.assertEqual(set(idx), set(range(len(um))))
        np.testing.assert_array_equal(um, um[idx])

    def test_grading_cannot_change_training(self):
        t = panel()
        rng = np.random.default_rng(73)
        n = len(t)
        views = {k: rng.normal(size=(n, 5)) for k in c.STATES}
        mat = {
            name: np.eye(n)
            for name in c.KEYS
            if not name.startswith("Raw ")
            and name not in {c.NEIGH, c.MEAN, c.SHUFFLE, c.SCALAR}
        }
        axis = c.unit(rng.normal(size=5))
        tr, te = c.split(t, "A", 1)
        y = rng.normal(size=(n, 5))

        def result(values):
            return {
                name: score
                for name, x, score, e in c.forecast(t, tr, te, values, views, mat, axis)
            }

        ref = result(y[tr])
        y[np.setdiff1d(np.arange(n), tr)] = np.nan
        for k, q in result(y[tr]).items():
            np.testing.assert_array_equal(q, ref[k])
        with self.assertRaises(ValueError):
            result(y)
        with self.assertRaises(ValueError):
            result(y[te])
        with self.assertRaises(ValueError):
            c.unit(np.zeros(3))

    def test_two_doses_are_one_choice(self):
        t = panel()
        q = pd.concat([t, t.assign(um=10, sample=t["sample"] + "2")], ignore_index=True)
        vals = q.assign(score=np.r_[np.zeros(len(t)), np.arange(-len(t), 0)])
        rows = pd.concat(
            [vals.assign(fraction=f, method=k) for f in c.FRACS for k in c.KEYS]
        )
        order = fit.orders(rows, q)
        choices = fit.picks(order)[c.MAIN]
        self.assertEqual(choices, list("fedcbmlkji"))
        with self.assertRaises(ValueError):
            fit.orders(rows.iloc[:-1], q)


if __name__ == "__main__":
    unittest.main()
