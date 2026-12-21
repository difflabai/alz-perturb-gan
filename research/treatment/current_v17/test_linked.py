"""Guard the unit of comparison and prevent patient outcomes leaking into inference."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_eval as g
    import linked_fit as f
require_local(f, g)


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = f.panel()

    def test_simple_known_slope(self):
        a = pd.DataFrame({"key": ["A", "A", "B", "C"], "x": [1.0, 2.0, 4.0, 5.0]})
        a["y"] = 2 * a.x - 1
        q = pd.DataFrame({"x": [2.0, 4.0, 10.0]})
        z = f.simple(a, q)
        self.assertEqual(list(z.outside), [False, False, True])
        np.testing.assert_allclose(z.linear, [3, 7, 19])
        np.testing.assert_allclose(z.average, (2 + 7 + 9) / 3)

    def test_drug_weights(self):
        a, b, c, d = f.standardize(self.x)
        np.testing.assert_allclose(
            pd.Series(d, index=self.x.key).groupby(level=0).sum().values,
            1 / self.x.key.nunique(),
        )
        np.testing.assert_allclose(d @ a, 0, atol=1e-12)
        np.testing.assert_allclose(d @ a**2, 1)
        np.testing.assert_allclose(a * c + b, self.x[["x", "y"]], atol=1e-10)

    def test_distinct_folds(self):
        seen = []
        for k in f.folds(self.x):
            full, q = f.split(self.x, k, "full")
            half, r = f.split(self.x, k, "half")
            if k != "joint":
                seen.extend(q.trial)
            self.assertFalse("y" in q)
            pd.testing.assert_frame_equal(q, r)
            self.assertTrue(set(half.key) < set(full.key))
            self.assertFalse(set(half.key) & set(q.key))
            self.assertFalse(set(full.key) & set(q.key))
            self.assertEqual(len(full) + len(q), len(self.x))
        self.assertCountEqual(seen, self.x.trial)

    def test_tampered_held_y(self):
        a, t = f.split(self.x, "1", "full")
        x = self.x.copy()
        x.loc[x.key.isin(t.key), "y"] = -10.0
        b, q = f.split(x, "1", "full")
        pd.testing.assert_frame_equal(q, t)
        pd.testing.assert_frame_equal(b, a)
        pd.testing.assert_frame_equal(f.simple(a, t), f.simple(b, q))

    def test_local_prediction_is_finite(self):
        w = np.array([0.25, 0.75])
        p = np.array([[1, 2], [3, 8]])
        y, ess = f.local(np.array([2, 100.0, -100.0]), p, w)
        np.testing.assert_allclose(y, [6.5, 8, 2])
        np.testing.assert_allclose(ess, [1.6, 1, 1])

    def test_break_pairs(self):
        z, _mu, _sd, w = f.standardize(self.x)
        m = next(f.batches(z, w, "v17", 22)).numpy()
        control = next(f.batches(z, w, "broken", 22)).numpy()
        np.testing.assert_array_equal(m[:, 0], control[:, 0])
        self.assertGreater(np.abs(m[:, 1] - control[:, 1]).sum(), 1)

    def test_drug_error_unit(self):
        d = pd.DataFrame(
            {
                "y": [1.0, 2.0, 6.0],
                "key": ["a", "a", "b"],
                "v17_3000": [0, 3, 2],
                "other": [2, 0, 6],
            }
        )
        s, e = g.differences(d, ["v17_3000", "other"])
        self.assertEqual(e.shape, (2, 2))
        r = s.set_index("method")
        self.assertAlmostEqual(r.at[g.MODEL, "mae"], 2.5)
        self.assertAlmostEqual(r.at["other", "mae"], 0.75)
        self.assertEqual(r.at["other", "won"], 1)
        self.assertEqual(r.at["other", "lo"], -0.5)
        self.assertEqual(r.at["other", "hi"], 4)

    def test_gate(self):
        models = [
            *f.SIMPLE,
            "v17_linear_3000",
            g.MODEL,
            g.MODEL + "_22",
            g.MODEL + "_251",
            "broken_3000",
        ]
        t = pd.DataFrame(
            {"method": models, "mae": [10.0] * 6 + [7.0, 8.0, 9.0, 11.0], "hi": -1.0}
        )
        self.assertTrue(g.transfer_flag(t)[1])
        t.loc[t.method == g.MODEL + "_22", "mae"] = 10.2
        self.assertFalse(g.transfer_flag(t)[1])
        t.loc[t.method == g.MODEL + "_22", "mae"] = 7.0
        t["hi"] = 0.001
        self.assertFalse(g.transfer_flag(t)[1])

    def test_known_control(self):
        k = f.read(f.OUT / "synthetic.csv").set_index("method")
        self.assertAlmostEqual(k.at["broken", "draw_correlation"], 0, delta=0.5)
        self.assertLess(k.at[f.PRIMARY, "draw_correlation"], -0.95)
        self.assertTrue(k.at["v17", "ordered"])

    def test_lock(self):
        x, p, d, b = f.locked()
        with self.assertRaises(ValueError):
            f.check_fits(x, p.iloc[:-1], d)
        r, names = g.forecasts(x, p, b)
        self.assertIn(g.MODEL, names)
        np.testing.assert_allclose(
            r[g.MODEL], r[[g.MODEL + "_22", g.MODEL + "_251"]].mean(axis=1)
        )
        self.assertEqual(
            len(p),
            len(d.step.unique())
            * sum(len(f.split(x, k, size)[1]) for k, size, _, _ in f.task(x)),
        )
        self.assertEqual(
            len(p[p.step == 3000]), 8 * (len(x) + int((r.fold == "joint").sum() / 2))
        )

    def test_harm_and_exclusion(self):
        x, _p, _d, b = g.extra.locked()
        self.assertEqual(len(self.x) - 1, len(x))
        self.assertTrue(g.extra.CASE not in set(b.trial))
        for k in f.folds(self.x):
            self.assertEqual(
                set(f.split(self.x, k, "full")[1].trial) - {g.extra.CASE},
                set(b[b.fold == k].trial),
            )

    def test_denominators(self):
        data = pd.DataFrame(
            {
                "x_active_n": [80, 88, 29, 100],
                "x_control_n": 100,
                "y_active_n": [100, 110, 30, 100],
                "y_control_n": [100, 100, 100, 79],
            }
        )
        self.assertEqual(g.denominator_check(data).tolist(), [True, True, False, False])

    def test_changed_names(self):
        with local_imports():
            import linked_data as extract
        x = {"groups": [{"id": "OG001", "title": "Different drug"}]}
        with self.assertRaisesRegex(ValueError, "Different group"):
            extract.value(x, "OG001", "Drug")

    def test_direction(self):
        x = self.x
        np.testing.assert_allclose(x.x, (x.x_active - x.x_control) * x.scale_x)
        np.testing.assert_allclose(x.y, (x.y_active - x.y_control) * x.scale_y)
        self.assertTrue((np.sign(x.scale_x) == -1).all())
        self.assertTrue((np.sign(x.scale_y) == 1).all())
