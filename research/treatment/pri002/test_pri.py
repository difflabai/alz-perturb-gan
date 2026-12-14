"""Small, synthetic checks for complete observations and patient-level forecasts."""

import unittest

import numpy as np
import pandas as pd

from clinical import CORE, VISITS, comparison
from effects import adjusted, holm, reference, standardized
from predict import arrays, evaluate, partitions, predict


class Check(unittest.TestCase):
    def test_reference(self):
        a = np.array([True] * 3 + [False] * 3)
        n, k, p = reference(a.astype(float), a)
        self.assertEqual((n, k, p), (20, 2, 0.1))
        self.assertEqual(reference(np.ones(6), a), (20, 20, 1.0))
        self.assertAlmostEqual(standardized(np.array([1, 2, 3, 0, 1, 2]), a), 1.0)
        np.testing.assert_allclose(holm([0.9, 0.002, 0.01]), [0.9, 0.006, 0.02])

    def test_adjusted(self):
        a = np.array([True] * 5 + [False] * 5)
        pre = np.arange(10.0)
        outcome = pre * 0.5 + 2 - a * 3
        np.testing.assert_allclose(
            adjusted(pre, outcome, a), [-3, 0, -3, -3], atol=1e-12
        )

    def test_code_is_not_visit(self):
        ix = pd.MultiIndex.from_tuples(
            [
                (k, i + 1)
                for k, n in [("PRI-002", 9), ("Placebo", 10)]
                for i in range(n)
            ],
            names=["arm", "code"],
        )
        x = pd.DataFrame(np.arange(57.0).reshape(19, 3), columns=VISITS, index=ix)
        y = x.iloc[::-1].copy()
        y.iloc[2, 0] = np.nan
        y.iloc[5, 1] += 1.0
        qa = pd.DataFrame(comparison(x, y, "Fig", "WL"))
        self.assertEqual(qa.matched.sum(), 56)
        self.assertEqual(qa.disagree.sum(), 1)
        self.assertEqual(qa.missing_one.sum(), 1)

    def test_holdout(self):
        rng = np.random.default_rng(304)
        a = np.arange(8) < 3
        x = rng.normal(size=(8, 4))
        y = rng.normal(size=8)
        splits = list(partitions(a, 1.0, rng))
        self.assertEqual(len(splits), 15)
        train, test = splits[1]
        forecast = predict(x, 1, y, a, train, test)
        y[test] = np.nan
        np.testing.assert_allclose(predict(x, 1, y, a, train, test), forecast)
        np.testing.assert_allclose(forecast[:, 0], y[train].mean())
        np.testing.assert_allclose(
            forecast[:, 1], [y[train][a[train] == k].mean() for k in (1, 0)]
        )
        x[test[0]] = 1e6
        np.testing.assert_allclose(predict(x, 1, y, a, train, test)[1], forecast[1])

    def test_complete_records(self):
        ids = pd.MultiIndex.from_product(
            [["PRI-002", "Placebo"], [1, 2, 3, 4]], names=["arm", "code"]
        )
        data = pd.DataFrame(
            np.arange(96.0).reshape(8, 12),
            columns=pd.MultiIndex.from_product([CORE, VISITS]),
            index=ids,
        )
        data.iloc[0, 6] = np.nan
        data.iloc[-1, 5] = np.nan
        data.iloc[1, 10] = np.nan
        x, k, y, a = arrays(data, "WL Recall")
        self.assertEqual(x.shape, (6, 4))
        self.assertEqual(k, 1)
        self.assertEqual(a.sum(), 3)
        np.testing.assert_allclose(y, 2)
        np.testing.assert_allclose(evaluate(x, k, y, a, 1.0, 1), 0, atol=1e-12)

    def test_unequal_arms(self):
        a = np.arange(9) < 4
        x = np.ones((9, 4))
        errors = evaluate(x, 2, a.astype(float), a, 1.0, 1)
        np.testing.assert_allclose(errors[:, 1, :], 0, atol=1e-12)
        np.testing.assert_allclose(errors[a, 0, 0], (1 - 3 / 7) ** 2)
        np.testing.assert_allclose(errors[~a, 0, 0], (3 / 7) ** 2)


if __name__ == "__main__":
    unittest.main()
