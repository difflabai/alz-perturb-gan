"""Avoid unit, denominator, omission and exposure errors in the AZD1981 checks."""

import unittest

import numpy as np
import pandas as pd

from counts import compare, effect, worst_single
from exposure import errors, load, potency, scenarios
from transfer import HERE, MOUSE, analyze, contrast, exact, forecast, holm, initial


class Tests(unittest.TestCase):
    def test_screen(self):
        s, f = initial()
        self.assertEqual(len(s), 7)
        self.assertAlmostEqual(f, 0.5455052194)
        self.assertEqual(s[0]["n"], 217)

    def test_four_per_arm(self):
        x = np.arange(8.0)
        self.assertAlmostEqual(exact(x[:4], x[4:]), 2 / 70)
        self.assertAlmostEqual(exact(x[::2], x[::2]), 1.0)
        np.testing.assert_allclose(
            holm([0.32, 0.001, 0.05, 0.04]), [0.32, 0.004, 0.12, 0.12]
        )
        a = analyze(np.vstack([x[:4]] * 4))
        self.assertTrue(np.isnan(a["fraction"]))

    def test_contrast(self):
        a = contrast([10, 2, 12, 6])
        self.assertEqual(a["fraction"], 0.5)
        self.assertEqual(a["interaction"], 2)
        b = effect(np.array([10, 2, 6, 12]))
        self.assertEqual(a["fraction"], b["fraction"])
        self.assertEqual(a["interaction"], b["interaction"])
        c = effect(np.array([2, 10, 6, 1]), -1)
        self.assertEqual(c["fraction"], 0.5)
        self.assertEqual(c["interaction"], 3)
        self.assertGreater(effect([8, 2, 12])["fraction"], 1.0)

    def test_envelope(self):
        a = np.array(
            [
                [0.3, 0.4, 0.8],
                [0.2, 0.45, 0.9],
                [0.3, 0.6, 0.9],
                [0.7, 0.4, 0.8],
                [0.9, 0.5, 0.6],
            ]
        )
        mean = a.mean(0)
        responses = [effect(x)["response"] for x in worst_single(mean, 5, 1)]
        for i in range(5):
            for j in range(3):
                y = mean.copy()
                y[j] = np.delete(a[:, j], i).mean()
                self.assertGreaterEqual(effect(y)["response"], min(responses) - 1e-10)

    def test_prediction(self):
        source = pd.DataFrame({"endpoint": MOUSE, "fraction": np.arange(4)})
        x = forecast(source, 0.25)
        self.assertEqual(x.others[0], 2)
        y = source.assign(
            fraction_lo=source.fraction - 0.02, fraction_hi=source.fraction + 0.02
        )
        z = compare(x, y).set_index("model")
        self.assertAlmostEqual(z.loc["same_marker", "mae"], 0.0)
        self.assertAlmostEqual(z.loc["same_marker", "order"], 1.0)
        self.assertAlmostEqual(z.loc["median", "order"], 0.5)
        self.assertAlmostEqual(z.loc["others", "order"], 0.0)

    def test_pk(self):
        q = load()
        c = errors(q)
        self.assertTrue(c.observed.between(0.02859, 0.02861).all())
        d = scenarios(q).query("protein=='measurement' and ratio_model=='ridge'")
        self.assertEqual(len(d), 4)
        np.testing.assert_allclose(d.free_plasma_nm, d.total_peak_nm * 0.0286)
        np.testing.assert_allclose(d.human_over_scenario, 10 * d.rat_over_scenario)
        self.assertTrue((d.needed_for_rat > 1.0).all())
        self.assertTrue(17 < d.brain_scenario_nm.min() < 18)
        self.assertTrue(65 < d.brain_scenario_nm.max() < 66)
        self.assertAlmostEqual(potency().ic50_nm.iloc[0], 10**0.6)

    def test_visible_points(self):
        p = pd.read_csv(HERE / "plot.csv")
        self.assertEqual(len(p), 23)
        self.assertTrue(p.complete_point_gap_px.isna().eq(p.n_read.lt(p.n)).all())
        self.assertLess(p.complete_point_gap_px.abs().max(), 1.0)
        z = pd.read_csv(HERE / "outcomes.csv").set_index("endpoint")
        self.assertGreater(z.loc["immature", "fraction_hi"], 0.25)
        self.assertLess(z.loc["immature", "fraction_lo"], 0.25)
        self.assertGreater(z.loc["mature", "fraction_lo"], 0.25)
        self.assertTrue(
            z.loc[["mature", "immature"], "drop_axis_min_response"].gt(0).all()
        )
        self.assertTrue(z.loc[["DCX", "caspase"], "drug_alone"].lt(0).all())


if __name__ == "__main__":
    unittest.main()
