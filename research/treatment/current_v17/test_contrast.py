import unittest

import numpy as np
import pandas as pd

from contrast import insert


class MatchTest(unittest.TestCase):
    def setUp(self):
        self.original = pd.DataFrame(
            {
                f"fold{i}-{suffix}": np.roll(np.r_[np.ones(256) / 16, 0, 0], i)
                for i in range(3)
                for suffix in ("empirical", "22", "251")
            }
        )
        self.x = -self.original.filter(regex=r"-(22|251)$")

    def test_order(self):
        z = insert(self.original, self.x.iloc[::-1, ::-1])
        pd.testing.assert_frame_equal(z[list(self.x)], self.x)
        self.assertTrue(z["fold2-empirical"].equals(self.original["fold2-empirical"]))
        self.assertTrue(
            self.original["fold1-22"].eq(self.original["fold1-empirical"]).all()
        )

    def test_wrong_fold(self):
        y = self.x.copy()
        y["fold2-251"] = y["fold1-251"]
        with self.assertRaises(AssertionError):
            insert(self.original, y)

    def test_partial_or_different_scale(self):
        for x in (self.x * 1.05, self.x.iloc[:, 1:], self.x.iloc[1:]):
            with self.assertRaises(AssertionError):
                insert(self.original, x)
