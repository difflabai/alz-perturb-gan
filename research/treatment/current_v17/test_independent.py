"""Budget and leakage checks for fitting each class with the same recipe."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from balance import (
    assess,
    balanced_batches,
    collisions,
    fit,
    separate_batches,
    synthetic,
)
from independent import tests as decide
from v17 import SEEDS, STEPS


class Conditions(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_arms(self):
        d = synthetic(1)
        for k in [0, 1]:
            stream = separate_batches(d, 22, k)
            for _ in range(100):
                label, i = next(stream)
                self.assertEqual(k, label)
                self.assertEqual(len(i), 64)
                self.assertTrue((d.labels[i] == k).all())
                self.assertFalse(set(d.donor[i]) & set(d.test))

    def test_shifts(self):
        d = synthetic(1)
        data = d.coord.reshape(2, -1, 8)
        for part in [d.train, d.test]:
            x = data[:, part, :]
            self.assertAlmostEqual(assess(x, x)["size"], 2.0)
            self.assertAlmostEqual(assess(x, x)["cosine"], 1.0)

    def test_conflict(self):
        for seed in SEEDS:
            y, _ = next(balanced_batches(synthetic(0), seed))
            self.assertEqual(torch.bincount(y).tolist(), [32, 32])
            self.assertTrue(all(n > 0 for _, _, n in collisions(seed)))

    def test_steps(self):
        with patch("balance.one_model") as single:
            single.side_effect = lambda sp, s, m, steps, arm: {
                f"support_{n}": np.full((64, 8), arm) for n in steps
            }
            d = fit(synthetic(0), 22, "separate")
            self.assertEqual(single.call_count, 2)
            self.assertTrue(
                all(c.args[3] == [375, 750, 1500] for c in single.call_args_list)
            )
            for n in STEPS:
                for k in [0, 1]:
                    self.assertTrue((d[f"support_{n}"][k] == k).all())

    def test_null_prediction(self):
        d = synthetic(0)
        a = fit(d, 22, "separate", [2, 4])
        d.coord[np.isin(d.donor, d.test)] += 999.0
        b = fit(d, 22, "separate", [2, 4])
        for key, value in a.items():
            np.testing.assert_allclose(value, b[key])

    def test_majority(self):
        rows = []
        for name, errors in [
            ("pooled", [10] * 3),
            ("empirical", [4, 1, 1]),
            ("alternating", [3, 3, 3]),
            ("separate", [1.5] * 3),
        ]:
            for i, x in enumerate(errors):
                for seed in SEEDS:
                    rows.append(
                        {
                            "fold": i,
                            "method": name,
                            "seed": seed,
                            "cohort": "held_out",
                            "energy": x,
                            "contrast_error": x,
                            "updates": 3000,
                        }
                    )
        z = decide(pd.DataFrame(rows))
        self.assertTrue(z.reduction.gt(0).all())
        self.assertEqual(set(z[~z.passes].baseline), {"empirical"})


if __name__ == "__main__":
    unittest.main()
