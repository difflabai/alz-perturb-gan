"""Audit plate pairing, ranking ties and resampling on synthetic inputs."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from exposure import stress
from nominate import smooth
from plates import NAMES, plate_effects
from verify_glia import precision, weights


class Checks(unittest.TestCase):
    def test_unpaired_plate(self):
        rows = []
        for p in ["x", "y"]:
            records = [("DMSO", "-", 100), ("DMSO", "+", 20), ("a", "+", 80)]
            if p == "x":
                records.append(("a", "-", 120))
            for code, condition, y in records:
                rows.append((1, p, code, condition, 1, y, 10, 10))
        tab, missing = plate_effects(
            pd.DataFrame(
                rows,
                columns=[
                    "repeat",
                    "plate",
                    "code",
                    "condition",
                    "tech",
                    "neuron",
                    "astro",
                    "micro",
                ],
            )
        )
        self.assertEqual(len(missing), 1)
        self.assertEqual(len(tab), 1)
        self.assertAlmostEqual(tab.rescue.iloc[0], 0.75)
        self.assertAlmostEqual(tab.interaction.iloc[0], 0.50)
        self.assertAlmostEqual(tab.neuron_rest.iloc[0], 1.2)

    def test_stress(self):
        values = np.ones((3, len(NAMES)))
        df = pd.DataFrame(values, columns=NAMES).assign(repeat=2, code="x")
        df["rescue"] = [0.0, 0.4, 0.6]
        out = stress(df)
        self.assertEqual(out.at["x", "passes"], 1)
        self.assertEqual(out.at["x", "stable_after_each_plate"], 0)

    def test_kernel(self):
        y = np.eye(3)
        np.testing.assert_allclose(smooth(np.eye(3), y), 0.5 * y + 1 / 6)

    def test_resampling(self):
        s = np.array([2.0, 2.0, 1.0, 1.0, 0.5])
        y = np.array([True, False, False, True, False])
        w = weights([1, 1, 2, 3, 4], reps=60)
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        expected = [
            average_precision_score(y, s, sample_weight=v) for v in w if v[y].sum() > 0
        ]
        np.testing.assert_allclose(expected, precision(y, s, w))


if __name__ == "__main__":
    unittest.main()
