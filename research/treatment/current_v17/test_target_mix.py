"""Independent checks of draw weighting, held inputs and switching between models."""

import unittest
from itertools import product

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import target_mix as b
require_local(b)


def example():
    z = np.array(list(product([-1.0, 1.0], repeat=3)))
    w = np.ones(len(z)) / len(z)
    return {
        "z": z,
        "w": w,
        "query": np.array([[0.4, 0.7], [2.0, -0.3], [-2.0, -0.3]]),
        "sd": np.ones(3),
    }


class Mixed(unittest.TestCase):
    def test_direct_penalty_weight(self):
        d = example()
        g = np.tile([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]], (b.a.N // 2, 1))
        info, obj = b.analyze_draw(d, g)
        self.assertFalse(info["lost"])
        self.assertAlmostEqual(info["training_covariance"], 0)
        self.assertAlmostEqual(info["generated_covariance"], 1)
        # Real predictors are uncorrelated, generated covariance is one.
        expected = np.linalg.solve([[1, 0.5], [0.5, 2]], [0.5, 0.5])
        np.testing.assert_allclose(obj.mixed, d["query"] @ expected)
        np.testing.assert_allclose(obj.limited, d["query"].clip(-1, 1) @ expected)
        np.testing.assert_allclose(obj.observed, 0, atol=1e-15)
        self.assertEqual(obj.capped_x.to_list(), [0.4, 1.0, -1.0])
        self.assertEqual(obj.mixed.iloc[0], obj.limited.iloc[0])

    def test_generated_axis_loss(self):
        g = np.tile([[1.0, 0.0, 1.0], [-1.0, 0.0, -1.0]], (b.a.N // 2, 1))
        info, obj = b.analyze_draw(example(), g)
        self.assertTrue(info["lost"])
        self.assertEqual(info["modifier_sd"], 0.0)
        np.testing.assert_allclose(obj.mixed, 0.5 * obj.checked_x)

    def test_negative_and_bad_weights(self):
        z = example()["z"]
        for w in [np.ones(len(z)), np.zeros(len(z)), np.ones(4) / 4]:
            with self.assertRaises(ValueError):
                b.moments(z, w)
        with self.assertRaises(ValueError):
            b.analyze_draw(example(), z)

    def test_routes(self):
        x = pd.Series([1.0, 1.0, np.nan, np.nan])
        y = pd.Series([3.0, np.nan, 3.0, np.nan])
        np.testing.assert_array_equal(b.combine(x, y), [2.0, 1.0, 3.0, np.nan])
        with self.assertRaises(ValueError):
            b.combine(x, y[::-1])

    def test_real_coverage(self):
        z = pd.read_csv(b.OUT / "comparisons.csv", float_precision="round_trip")
        union = z[z.union & ~z.external]
        self.assertEqual(len(union), {"copd": 45, "osteo": 14, "alz": 40}[b.D])
        for r in z.itertuples():
            if r.covered and r.structure:
                self.assertAlmostEqual(r.both_mixed, (r.mixed + r.structure_line) / 2)
            elif r.covered:
                self.assertAlmostEqual(r.both_mixed, r.mixed)
            elif r.structure:
                self.assertAlmostEqual(r.both_mixed, r.structure_line)
            else:
                self.assertTrue(np.isnan(r.both_mixed))
            if r.covered and not (r.limited_clinical or r.limited_modifier):
                self.assertAlmostEqual(r.both_mixed, r.both_limited)

    def test_broken_join(self):
        base = pd.read_csv(b.P / "comparisons.csv", float_precision="round_trip")
        raw = pd.read_csv(b.OUT / "individual.csv", float_precision="round_trip")
        with self.assertRaises(ValueError):
            b.bridge(base, raw.iloc[1:])
        with self.assertRaises(ValueError):
            b.bridge(base, pd.concat([raw, raw.head(1)]))
        with self.assertRaises(ValueError):
            b.bridge(base, raw.assign(fold=42))
        with self.assertRaises(AssertionError):
            b.bridge(base, raw.assign(generated=0.0))

    def test_replay(self):
        b.check_saved()

    def test_gate(self):
        v = dict.fromkeys(b.CONTROL, 1.0)
        v["both_mixed"] = 0.9
        self.assertTrue(b.wins(v, True))
        v["both_mixed"] = 0.91
        self.assertFalse(b.wins(v, True))
        v["both_real"] = 0.91
        self.assertFalse(b.wins(v))


if __name__ == "__main__":
    unittest.main()
