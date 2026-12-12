"""Verify signs, withheld seeds and compound ordering with toy responses."""

import unittest

import numpy as np
import pandas as pd

from common import (
    METHODS,
    SEEDS,
    agreement,
    center,
    controls,
    cross_identify,
    mean_response,
    scores,
    summarize,
)
from ranking import panel


class Check(unittest.TestCase):
    def setUp(self):
        self.meta = panel()
        self.x = pd.DataFrame(np.eye(8), columns=self.meta.index)
        self.runs = {s: self.x.copy() for s in SEEDS}

    def test_self_excluded(self):
        self.assertTrue(cross_identify(self.runs, self.runs).match.all())
        other = self.runs.copy()
        other[61] = -100 * self.x
        z = cross_identify(self.runs, other)
        self.assertEqual(
            z.groupby("seed").match.sum().to_dict(), {61: 8, 127: 0, 293: 0}
        )
        with self.assertRaises(ValueError):
            mean_response(self.runs, 23)

    def test_reference(self):
        m = pd.DataFrame(
            {f"fold{i}-{k}": [1.0, i + 1] for i in range(3) for k in METHODS}
        )
        np.testing.assert_allclose(controls(m, "osteoclast", "day9").direct, [-1, -2])
        np.testing.assert_allclose(controls(m, "neuron", "fold2").empirical, [-1, -3])
        value, n = scores(self.x, -self.x)
        self.assertEqual(n, 8)
        np.testing.assert_allclose(value, -np.eye(8))

    def test_center(self):
        np.testing.assert_allclose(center(self.x + 2.0), center(self.x))
        with self.assertRaises(ValueError):
            scores(self.x, self.x.rename(index=lambda i: i + 8))

    def test_agreement(self):
        z = self.meta.copy()
        z["cosine"] = z.role.eq("reference") * 8 + np.arange(8)
        z = z.reset_index().assign(
            project="a", centered=False, profile="p", rule="model", omit=0
        )
        data = pd.concat([z.assign(cap=320), z.assign(cap=8192, cosine=-z.cosine)])
        s, r = summarize(data, self.meta)
        self.assertEqual(s.wins.tolist(), [4, 0])
        self.assertEqual(s.auc.tolist(), [1.0, 0.0])
        self.assertEqual(s.win_every_profile.tolist(), [4, 0])
        self.assertAlmostEqual(agreement(r).spearman.iloc[0], -1.0)


if __name__ == "__main__":
    unittest.main()
