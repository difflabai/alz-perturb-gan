"""Check cluster weighting, ties, held outcomes and clinical cutoff handling."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from assess import draw_weights, one, view, weighted_ap
from kin_data import LIMITS
from predict import HERE, rank


class Analysis(unittest.TestCase):
    def test_weights(self):
        scores = np.array([0.1, 1.0, 1.0, 0.1, 0.4, 0.8])
        y = np.array([True, False, True, False, True, False])
        weights = draw_weights(np.array([1, 1, 2, 3, 4, 5]))[:80]
        np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
        weights[0] = 0
        expected = []
        for w in weights:
            if w[y].sum():
                expected.append(average_precision_score(y, scores, sample_weight=w))
        np.testing.assert_allclose(weighted_ap(scores, y, weights), expected)

    def test_ties(self):
        np.testing.assert_array_equal(rank([0, 1, 1, 2]), [3, 1, 2, 0])
        x = np.array([0, 0, 0, 0, 0, 0])
        y = np.array([True, False, False, False, False, False])
        res = one(x, y)
        self.assertEqual(res["hits"], 1)
        self.assertAlmostEqual(res["ap"], 1 / 6)

    def test_high(self):
        frame = pd.DataFrame(
            {
                "target": ["FYN", "SRC", "FYN"],
                "name": ["b", "c", "d"],
                "kd_nm": [10.0, 1.0, 2.0],
                "high": [True, True, False],
            }
        )
        names = pd.DataFrame({"name": list("abcde")})
        primary = view(frame, names, "FYN")
        np.testing.assert_array_equal(
            primary <= LIMITS["FYN"], [False, True, False, False, False]
        )
        self.assertTrue(np.isnan(primary[3]))
        self.assertEqual(view(frame, names, "FYN", False)[3], 2.0)

    def test_reserved(self):
        features = pd.read_csv(HERE / "shared.csv").feature
        self.assertEqual(len(features), 251)
        self.assertTrue(set(features).isdisjoint(LIMITS))
        train = pd.read_csv(HERE / "training_audit.csv")
        test = pd.read_csv(HERE / "forecasts.csv")
        self.assertTrue(set(train[train.status == "resolved"].key).isdisjoint(test.key))
        self.assertEqual(
            test.groupby("target").key.nunique().to_dict(), {"FYN": 225, "SRC": 225}
        )


if __name__ == "__main__":
    unittest.main()
