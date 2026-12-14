"""Synthetic and unit checks for exposure, donor weighting and concentration comparisons."""

import unittest

import numpy as np
import pandas as pd

from adjustment import aging, blocks, contrasts, reassign
from concentrations import sources
from cytokines import predictions, reduced_rank, row_predict
from specificity import delete, scaled


class Check(unittest.TestCase):
    def test_donor_balance(self):
        meta = pd.DataFrame(
            {
                "age": [57, 61, 61, 63, 68, 68, 68, 68, 72],
                "band": [11, 12, 12, 12, 13, 13, 13, 13, 14],
                "sex": ["F"] * 9,
                "depth": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                "dx": [1, 0, 0, 1, 0, 0, 1, 1, 0],
            }
        )
        idx = blocks(meta)
        self.assertEqual(len(idx), 2)
        v = contrasts(meta.dx.values, idx)
        np.testing.assert_allclose(v, [0, -0.2, -0.2, 0.4, -0.3, -0.3, 0.3, 0.3, 0])
        self.assertAlmostEqual(aging(meta) @ meta.age, 1.0)
        self.assertEqual(len(blocks(meta, 2)), 1)
        r = reassign(v, idx, 100, np.random.default_rng(85))
        for k in idx:
            np.testing.assert_allclose(
                np.sort(r[:, k]), np.tile(np.sort(v[k]), (100, 1))
            )
        np.testing.assert_allclose(r[:, [0, 8]], 0.0)

    def test_removing_gene(self):
        v = np.array([1.0, 3.0, 5.0, 7.0])
        w = np.array([1.0, 2.0, 4.0, -8.0])
        np.testing.assert_allclose(
            delete(v, w),
            [scaled(np.delete(v, i)) @ scaled(np.delete(w, i)) for i in range(4)],
        )

    def test_pk(self):
        levels = sources()
        self.assertEqual(len(levels), 17)
        self.assertAlmostEqual(levels.plasma_nM.max(), 294.68, 2)
        self.assertAlmostEqual(levels.csf_nM.max(), 2.0033, 4)
        self.assertAlmostEqual(
            levels.loc[levels.measure == "average12", "plasma_ng_ml"].max(), 650 / 12
        )

    def test_dose_prediction(self):
        x = np.arange(1.0, 8.0)
        y = 150 - 400 * x / (x + 3)
        np.testing.assert_allclose(predictions(x, y, 3.0)[:, 2], y, atol=1e-10)
        a, b = reduced_rank(x, y)
        self.assertAlmostEqual(a, -1)
        self.assertAlmostEqual(b, 1 / 5040)
        first = predictions(x, y, 3.0)[0]
        y[0] = 9999.0
        np.testing.assert_allclose(predictions(x, y, 3.0)[0], first)

    def test_isotonic(self):
        x = np.arange(1.0, 5.0)
        y = np.array([4.0, 1.0, 3.0, -1.0])
        self.assertAlmostEqual(row_predict(x, y, 2.5, 1)[-1], 2)
        self.assertAlmostEqual(row_predict(x, y, 0.0, 1)[-1], 4)
        self.assertAlmostEqual(row_predict(x, y, 8.0, 1)[-1], -1)


if __name__ == "__main__":
    unittest.main()
