"""Independent checks on the comparison at fixed particle count."""

import unittest
from dataclasses import replace
from itertools import combinations, product

import numpy as np

import label_fit
import recipe_budget as b
import recipe_fit as f
import recipe_lock as lock
import recipe_score
import recipe_spread as c
from balance import synthetic
from control_v21 import read


class Settings(unittest.TestCase):
    def test_only_settings(self):
        space = synthetic(1)
        other = replace(space, coord=space.coord.copy())
        other.coord[np.isin(other.donor, other.test)] += 15
        old = label_fit.fit(space, 22, "unified_v21", "mixed", (2,))
        for arm in (f.ORIGINAL, *f.ARMS):
            fit = f.fit(space, arm, 22, (2,))
            masked = f.fit(other, arm, 22, (2,))
            self.assertEqual(fit["status"].item(), "completed")
            np.testing.assert_array_equal(fit["counts_2"], [64, 64])
            self.assertEqual(set(old), set(fit))
            for name, v in fit.items():
                np.testing.assert_array_equal(masked[name], v)
                if arm == f.ORIGINAL:
                    np.testing.assert_array_equal(old[name], v)
        with self.assertRaises(ValueError):
            f.recipe("best")

    def test_frozen(self):
        control = read(lock.CONTROL)
        self.assertEqual(set(lock.allowed(control)), set(f.ARMS))
        with self.assertRaises(ValueError):
            lock.allowed(control.iloc[:-1])
        mask = (
            control.arm.eq("default")
            & control.test.eq("null")
            & control.updates.eq(3000)
        )
        control.loc[mask, "size"] = 0.50
        self.assertNotIn("default", lock.allowed(control))
        self.assertEqual(set(lock.lock()), set(f.ARMS))
        self.assertEqual(recipe_score.replay(), dict.fromkeys(f.ARMS, False))


class Budget(unittest.TestCase):
    def setUp(self):
        self.z = np.array([[[-3, 2], [4, 2], [1, 8]], [[2, 3], [4, 1], [6, -1]]], float)
        self.q = b.equal(self.z)
        self.data = [
            (x, np.array(w)) for x, w in zip(self.z, [[0.3, 0.2, 0.5], [0.4, 0.5, 0.1]])
        ]

    def test_paired(self):
        for k in range(1, 4):
            exact = np.mean(
                [
                    b.evaluate(self.data, b.equal(self.z[:, ix]))
                    for ix in combinations(range(3), k)
                ],
                0,
            )
            np.testing.assert_allclose(
                b.expected(b.evaluate(self.data, self.q), self.q, k, paired=True),
                exact,
                atol=1.0e-12,
            )
        with self.assertRaises(ValueError):
            b.expected((0, 0), self.data, 1, paired=True)
        with self.assertRaises(ValueError):
            b.expected((0, 0), self.q, 4, paired=True)

    def test_replacement(self):
        k = 2
        total = np.zeros(2)
        for ix in product(range(3), repeat=2 * k):
            points = np.stack(
                [a[list(i)] for (a, w), i in zip(self.data, (ix[:k], ix[k:]))]
            )
            mass = np.prod(
                [np.prod(w[list(i)]) for (a, w), i in zip(self.data, (ix[:k], ix[k:]))]
            )
            total += mass * np.array(b.evaluate(self.q, b.equal(points)))
        np.testing.assert_allclose(
            b.expected(b.evaluate(self.q, self.data), self.data, k, paired=False),
            total,
            atol=1.0e-12,
        )

    def test_selection(self):
        for a, w in self.data:
            choices = b.greedy(a, w, 7)
            for j, x in enumerate(choices):

                def cost(point, j=j, choices=choices, a=a, w=w):
                    z = np.concatenate([choices[:j], point[None, :]])
                    return b.evaluate([(a, w)] * 2, b.equal(np.stack([z, z])))[0]

                self.assertAlmostEqual(cost(x), min(map(cost, a)), places=12)

    def test_budget_integrity(self):
        rows = read(f.ROOT / "budget.csv")
        _, tests = b.summarize(rows)
        self.assertFalse(tests.groupby("method").passes.all().any())
        with self.assertRaises((AssertionError, ValueError)):
            b.summarize(rows.iloc[1:])


class Spread(unittest.TestCase):
    def test_restore(self):
        rng = np.random.default_rng(31)
        z = rng.normal(size=(2, 64, 8))
        y = rng.normal(size=(2, 64, 8)) * np.arange(1, 9) + 4
        y[0, :, 3] = y[0, :, 1]
        training = b.equal(y)
        corrected, stats = c.improve(z, training)
        self.assertEqual([r["measured_rank"] for r in stats], [7, 8])
        np.testing.assert_allclose(corrected["spread"].mean(1), z.mean(1), atol=1.0e-10)
        np.testing.assert_allclose(
            corrected["center"], b.calibrated(z, y.mean(1)), atol=1.0e-10
        )
        for p, t in zip(corrected["covariance"], y):
            np.testing.assert_allclose(p.mean(0), t.mean(0), atol=1.0e-10)
            np.testing.assert_allclose(np.cov(p.T), np.cov(t.T), atol=1.0e-10)
        with self.assertRaisesRegex(ValueError, "Singular"):
            c.improve(y, training)
        with self.assertRaises(ValueError):
            c.improve(z[:, :63], training)

    def test_integrity(self):
        c.check_fits(read(f.ROOT / "spread.csv"))
        controls = read(f.ROOT / "spread_controls.csv")
        c.validate_controls(controls)
        with self.assertRaises(ValueError):
            c.validate_controls(controls.iloc[1:])
        controls.loc[0, "size"] += 0.1
        with self.assertRaises(ValueError):
            c.validate_controls(controls)
        rows = read(f.ROOT / "correction.csv")
        _, _, out = c.review(rows)
        self.assertTrue(out[out["mode"].eq("covariance")].improvement.all())
        self.assertFalse(out.replacement.any())
        with self.assertRaises(ValueError):
            c.review(rows.iloc[:-1])


if __name__ == "__main__":
    unittest.main()
