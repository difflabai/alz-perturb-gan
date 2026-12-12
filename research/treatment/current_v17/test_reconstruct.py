"""Use deterministic toy observations to check decoding, shrinkage and donor separation."""

import unittest

import numpy as np
import pandas as pd

from reconstruct import class_means, coefficient, empirical, metric


class Recovery(unittest.TestCase):
    def test_weight_by_people(self):
        x = np.array([[0.0, 0], [0, 4], [2, 2], [3, 0], [5, 2]])
        held = class_means(x, np.array([0, 0, 0, 1, 1]), np.array([1, 1, 2, 1, 2]))
        np.testing.assert_allclose(empirical(held), [3, -1])
        ans = metric(empirical(held), held, np.array([True, True]))
        self.assertAlmostEqual(ans["auc"], 1)
        self.assertAlmostEqual(ans["mse"], 0)
        zero = metric(np.zeros(2), held, np.array([True, False]))
        self.assertAlmostEqual(zero["auc"], 0.5)
        self.assertTrue(np.isnan(zero["cosine"]))

    def test_only_training(self):
        z = np.array([[2.0, 1], [-1, 0], [0, -1], [2, 3], [100, 200]])
        slope = np.array([[1, 2, 3], [3, -5, -2]])
        x = z @ slope + np.arange(3)
        x[-1] = 0
        idx = np.arange(4)
        np.testing.assert_allclose(coefficient(z[idx], x[idx]), slope)

    def test_confounded(self):
        a = pd.DataFrame([2.0, 4.0, 6.0], index=[1, 2, 3])
        b = pd.DataFrame([4.0, 6.0, 8.0], index=[1, 2, 3])
        self.assertAlmostEqual(empirical([a, b], True), 1.0)
        self.assertAlmostEqual(empirical([a, b.set_axis([4, 5, 6])], True), 1 / 3)
        self.assertAlmostEqual(empirical([a, a], True), 0.0)

    def test_partial_pairing(self):
        a = pd.DataFrame([2.0, 4.0, 6.0], index=[1, 2, 3])
        b = pd.DataFrame([4.0, 6.0, 8.0, 10.0], index=[1, 2, 3, 4])
        # Var(mean B - mean A) = 5/3 + 4/3 - 2*3*4/(4*3).
        self.assertAlmostEqual(empirical([a, b], True), 8 / 9)


if __name__ == "__main__":
    unittest.main()
