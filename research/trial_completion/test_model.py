"""Check label balance, group representation and the constrained event readout."""

import unittest

import numpy as np

from model import simplex, training_rows


class RepresentationTest(unittest.TestCase):
    def test_windows_preserve_each_arm_and_permutation(self):
        counts = np.array([[13, 4, 1], [9, 6, 5]])
        for size in (1, 16):
            X, arm = training_rows(counts, size)
            for i, ns in enumerate(counts):
                n = ns.sum()
                groups = ((X[arm == i] + 1) / 2).reshape(4, n, 3)
                np.testing.assert_allclose(groups.sum(axis=2), 1)
                for repeat in groups:
                    np.testing.assert_allclose(repeat.sum(axis=0), ns)
                self.assertTrue(np.array_equal(groups * size, (groups * size).round()))
        with self.assertRaises(ValueError):
            training_rows(counts, 25)

    def test_projection_preserves_valid_values_and_respects_active_face(self):
        original = np.array(
            [[0, 0.25, 0.75], [-0.3, 0.9, 0.7], [1.2, -0.4, -0.2], [-0.5, -0.5, -0.5]]
        )
        result = simplex(original)
        np.testing.assert_allclose(
            result, [[0, 0.25, 0.75], [0, 0.6, 0.4], [1, 0, 0], [1 / 3] * 3]
        )
        np.testing.assert_allclose(simplex(result), result, atol=1e-14)
        np.testing.assert_allclose(simplex(original + 2), result, atol=1e-14)
        np.testing.assert_allclose(
            simplex(original[:, ::-1])[:, ::-1], result, atol=1e-14
        )


if __name__ == "__main__":
    unittest.main()
