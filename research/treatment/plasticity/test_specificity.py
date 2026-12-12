"""Test all-pairs scoring against explicit recomputation with synthetic drugs."""

from unittest import TestCase

import numpy as np
import pandas as pd

from specificity import A, B, counts, pairings, responses, unit


class TestPairs(TestCase):
    def test_pairing(self):
        key = pd.DataFrame(
            {
                "key": [A, B, "i", "j", "k"],
                "family": ["A", "B", "C", "C", "D"],
                "comparison": [False, False, True, True, True],
            }
        )
        pairs = pairings(key, False)
        few = pairings(key, True)
        np.testing.assert_array_equal(pairs["replace both"], [[2, 3], [4, 4]])
        np.testing.assert_array_equal(few["replace both"], [[2], [4]])
        np.testing.assert_array_equal(pairs["replace rolipram"], [[0, 0, 0], [2, 3, 4]])

    def test_identity(self):
        rng = np.random.default_rng(114)
        profiles = rng.normal(size=(5, 16))
        axis = unit(rng.normal(size=(3, 16)))
        i, j = np.triu_indices(5, 1)
        predicted = responses(profiles, axis, (i, j))
        expected = unit(unit(profiles[i]) + unit(profiles[j])) @ axis.T
        np.testing.assert_allclose(predicted, expected, atol=1e-11)
        self.assertTrue(np.isnan(responses(profiles * 0, axis, (i, j))).all())

    def test_equality(self):
        self.assertTrue(counts(0.1, np.r_[0.1, np.zeros(19)])["passes"])
        self.assertFalse(counts(0.1, np.r_[0.1, np.zeros(18)])["passes"])
        self.assertEqual(counts(0.1, np.array([0.1, 0.05]))["rank"], 2)
        self.assertFalse(counts(0, np.array([-0.1]))["passes"])
        self.assertFalse(counts(0.1, np.array([np.nan]))["passes"])
