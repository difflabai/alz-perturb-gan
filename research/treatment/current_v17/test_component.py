"""Separate requirements, entire-family splits, proposal encoding and bounds."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

import component_data as data
import component_eval as e
import component_search as s


class Components(unittest.TestCase):
    def test_product_is_per_task(self):
        a = np.random.default_rng(8).uniform(0, 1, (7, len(data.TASKS), 5))
        r = data.derive(a)
        self.assertEqual(len(data.FEATURES), 16)
        for j, k in enumerate(data.MODELS):
            np.testing.assert_allclose(r["Product " + k], a[:, 1:, j].prod(1))
            np.testing.assert_allclose(r["Minimum " + k], a[:, 1:, j].min(1))
            np.testing.assert_allclose(r["Average " + k], a[:, 1:, j].mean(1))
        np.testing.assert_allclose(r["Product consensus"], a[:, 1:, :].mean(2).prod(1))
        a[:, 0] *= 0
        b = data.derive(a)
        self.assertFalse(b[data.SINGLE[:5]].any().any())
        np.testing.assert_array_equal(b[data.SINGLE[5:]], r[data.SINGLE[5:]])

    def test_invalid_predictions(self):
        with self.assertRaisesRegex(ValueError, "probabilities"):
            data.derive(np.zeros((12, 1, 5)))
        x = np.ones((1, len(data.TASKS), len(data.MODELS)))
        x[0, -1, 0] = 1.001
        with self.assertRaisesRegex(ValueError, "probabilities"):
            data.derive(x)

    def test_train_only_fill(self):
        x = np.array([[1, np.nan], [3, np.nan], [np.nan, np.nan]])
        train, test = data.fill(x, np.array([[100.0, 20.0], [np.nan, np.nan]]))
        self.assertEqual(train[2].tolist(), [2, 0, 1, 1])
        self.assertEqual(test[1].tolist(), [2, 0, 1, 1])
        self.assertEqual(test[0].tolist(), [100, 20, 0, 0])

    def test_guard(self):
        st = SimpleNamespace(
            family=np.array(["a", "b", "a"]), group=np.array([1, 0, 1])
        )
        labels = np.zeros((2, len(data.TASKS) + 1), bool)
        with self.assertRaisesRegex(ValueError, "split"):
            data.bank(st, None, np.array([0, 1]), np.array([2]), labels)
        labels[0, 0] = True
        with self.assertRaisesRegex(ValueError, "tasks"):
            data.bank(st, None, np.array([0, 1]), np.array([2]), labels)

    def test_control_does_not_destroy_joint_structure(self):
        y = (
            np.random.default_rng(22)
            .integers(0, 2, (40, len(data.TASKS) + 1))
            .astype(bool)
        )
        y[:, 0] = y[:, 1:-1].all(1)
        g = np.arange(len(y)) % 3
        v = data.scramble(g, y, 1)
        self.assertFalse(np.array_equal(v, y))
        for k in range(3):
            self.assertCountEqual(
                list(map(tuple, y[g == k])), list(map(tuple, v[g == k]))
            )
        np.testing.assert_array_equal(v[:, 0], v[:, 1:-1].all(1))

    def test_same_information_in_both_coordinate_systems(self):
        for a in [
            np.random.default_rng(42).dirichlet(np.ones(16), 24),
            np.full((24, 16), 1 / 16),
        ]:
            for centered in (False, True):
                q, o, u = s.encode(a, centered)
                np.testing.assert_allclose(q * u + o, a, atol=1.0e-14)
                self.assertGreater(u, 0)
                self.assertLessEqual(abs(q).max(), 1)
                if centered:
                    np.testing.assert_allclose(q.mean(0), 0, atol=1.0e-13)

    def test_outside_subsets(self):
        x = data.table(data.P / "subsets.csv")
        h = x[x.subset.isin(["Registry", "Previous", "Either"])]
        self.assertEqual(len(h), 3)
        self.assertFalse(h.possible.any())

    def test_outcomes_and_original_predictions(self):
        x = data.table(data.P / "chosen.csv.gz")
        t = x[x.fraction.eq(1)]
        calls = t[[str(j) + "_call" for j in data.LATER]]
        np.testing.assert_array_equal(
            calls.eq(data.YES).all(axis=1), t.result.eq(data.YES)
        )
        self.assertTrue(t.groupby("rule").key.nunique().eq(20).all())
        a = t[t.rule == e.PG]
        r = data.table(data.BASE / "chosen.csv.gz")
        q = r[r.fraction.eq(1) & r.rule.eq(e.PG)]
        self.assertEqual(set(t.key[t.rule.eq(e.fit.OLD)]), set(q.key))
        self.assertEqual(len(a), 20)

    def test_generator_difference_is_reversed(self):
        q = data.table(data.P / "orders.csv.gz")
        r = q[q.rule.eq(e.CENTERED) & q.subset.eq("Full") & q.fraction.eq(1)].iloc[0]
        checks, res = e.decision(q)
        a = res["centered_against_original"]
        self.assertEqual(a["extra"], -r.extra)
        self.assertEqual(a["gain_low"], -r.gain_high)
        self.assertEqual(a["worst"], -r.best)
        self.assertFalse(set(checks.rule) & {e.PG, e.CENTERED})

    def test_tests_combine_all_requirements(self):
        v = pd.Series(
            [2.0, 0.1, 0.0, 1.0], index=["extra", "gain_low", "extra_families", "worst"]
        )
        self.assertTrue(e.meets(v))
        for k in v.index:
            t = v.copy()
            t[k] = -1
            self.assertFalse(e.meets(t))
