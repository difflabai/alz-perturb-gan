"""Challenge split boundaries, counterfactual swaps and group-weighted arm scoring."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import responder_arm_eval as ev
    import responder_arms as fit
require_local(ev, fit)
N, G = {"copd": (19, 11), "osteo": (9, 5), "alz": (7, 7)}[ev.main.STUDY]


class Inputs(unittest.TestCase):
    def test_means_allowed_answers_forbidden(self):
        t = fit.previous.panel()
        for key in t.key.unique():
            train, q, mu, z, sd, w = fit.separate(t, key)
            t2 = t.copy()
            t2.loc[t.key == key, ["y", "left_pct", "right_pct"]] = np.nan
            p, u, *rest = fit.separate(t2, key)
            pd.testing.assert_frame_equal(p, train)
            pd.testing.assert_frame_equal(u, q)
            for lhs, rhs in zip(rest, [mu, z, sd, w], strict=True):
                np.testing.assert_array_equal(lhs, rhs)
            for name in train.key.unique():
                indexes = (train.key == name).to_numpy()
                self.assertAlmostEqual(w[np.tile(indexes, 2)].sum(), 1 / (G - 1))
            with self.assertRaises(ValueError):
                fit.estimates(q.assign(y=0), z, mu, sd, w)
            main = fit.estimates(q, z, mu, sd, w, monotone=True)
            opp = fit.estimates(
                q.assign(x=-q.x, left_mean=q.right_mean, right_mean=q.left_mean),
                z,
                mu,
                sd,
                w,
                monotone=True,
            )
            for k in ["pred", "line", "monotone"]:
                np.testing.assert_allclose(main[k], -opp[k], atol=1e-12)
                np.testing.assert_allclose(
                    main["left_" + k], opp["right_" + k], atol=1e-12
                )
            same = fit.estimates(
                q.assign(x=0, right_mean=q.left_mean), z, mu, sd, w, monotone=True
            )
            self.assertTrue(same[["pred", "line", "monotone"]].eq(0).all().all())

    def test_isotonic_pooling(self):
        z = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0])
        x = np.array([1.0, 3.0, 0.0, 1.0, 2.0])
        y = np.array([6.0, 10.0, 0.0, 2.0, 0.0])
        w = np.array([1.0, 1.0, 1.0, 2.0, 2.0])
        # At one the duplicates give 10/3. After merging the inversion at two, both are two.
        np.testing.assert_allclose(fit.isotonic(x, y, z, w), [0, 0, 1, 2, 2, 10, 10])
        with self.assertRaises(ValueError):
            fit.isotonic(x * 0, y, z, w)


class Predictions(unittest.TestCase):
    def audit(self, n, g):
        files = ev.grade(True)
        t = files["graded"]
        self.assertEqual((len(t), t.key.nunique()), (n, g))
        h = files["arms"].query("scope=='all'").set_index("method")
        s = files["errors"].query("scope=='all'").set_index("method")
        self.assertTrue(set(ev.CONTROL) <= set(s.index))
        for name in h.index:
            a = t["left_" + name] - t.left_pct
            b = t["right_" + name] - t.right_pct
            self.assertAlmostEqual(
                ((a.abs() + b.abs()) / 2).groupby(t.key).mean().mean(),
                h.at[name, "arm_mae"],
            )
            np.testing.assert_allclose(a - b, t[name] - t.y, atol=1e-10)
            self.assertAlmostEqual(h.at[name, "difference_mae"], s.at[name, "mae"])
        for side in ("left_", "right_", ""):
            np.testing.assert_allclose(
                t[side + ev.METHOD],
                (t[side + ev.METHOD + "_22"] + t[side + ev.METHOD + "_251"]) / 2,
                atol=1e-10,
            )
        old = fit.read(fit.previous.OUT / "graded.csv").set_index("trial")
        for name in ("previous", "normal", "origin", "local"):
            np.testing.assert_allclose(
                t[name], old.loc[t.trial, ev.METHOD if name == "previous" else name]
            )
        f, r, b = fit.locked()
        self.assertEqual(len(f), 18 * n)
        self.assertEqual(len(r), 18 * g)
        with self.assertRaises(ValueError):
            ev.merge(old.reset_index(), b, f.iloc[:-1])
        for k, v in t.groupby("key"):
            x = t[t.key != k][["left_mean", "right_mean"]].to_numpy()
            self.assertTrue(
                (v.minimum == x.min()).all() and (v.maximum == x.max()).all()
            )

    def test_panel(self):
        self.audit(N, G)


if __name__ == "__main__":
    unittest.main()
