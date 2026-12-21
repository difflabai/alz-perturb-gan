"""Audit exclusion, reverse comparisons, preserved trial counts and scoring."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import other_trials_eval as ev
    import other_trials_fit as fit
require_local(fit, ev)


class TreatmentComparisons(unittest.TestCase):
    def test_training(self):
        full, q = fit.sources_for_test()
        keys = {k for s in q.key for k in s.split("/")}
        self.assertTrue(set(full.key).isdisjoint(keys))
        self.assertTrue(set(q.trial).isdisjoint(full.trial))
        self.assertNotIn("y", q)
        for scope in {job[0] for job in fit.tasks()}:
            t, _, m, z, _sd, w = fit.training(scope)
            self.assertEqual(len(m), 2 * len(t))
            self.assertEqual(m.trial.nunique(), len(t))
            np.testing.assert_allclose(
                pd.Series(w).groupby(m.key).sum(), 1 / t.key.nunique()
            )
            np.testing.assert_allclose((w @ (z**2)), np.ones(2))
            np.testing.assert_allclose(z[: len(t)], -z[len(t) :], atol=1e-12)
            if scope != "full":
                self.assertNotIn(fit.SMALL, set(t.trial))

    def test_direction(self):
        q = fit.sources_for_test()[1]
        g = np.array([[-1.0, -2.0], [1.0, 2.0], [0.0, 0.5], [0.25, 3.0]])
        scale = np.array([1.0, 3.0])
        for col in ("pred", "line"):
            z = fit.predict(q, g, scale)
            y = fit.predict(q.assign(x=-q.x), g, scale)
            np.testing.assert_allclose(z[col], -y[col])
            np.testing.assert_array_equal(
                fit.predict(q.assign(x=0.0), g, scale)[col], 0.0
            )
        with self.assertRaises(ValueError):
            fit.predict(q.assign(y=0.0), g, scale)

    def test_lock(self):
        f, m, b = fit.locked()
        self.assertEqual(len(m), len(fit.tasks()) * len(fit.STEPS))
        with self.assertRaises(ValueError):
            fit.verify(f.iloc[1:], m, b)
        with self.assertRaises(ValueError):
            fit.verify(f, m.assign(trials=0), b)
        with self.assertRaises(ValueError):
            ev.merge(f.iloc[1:], b)

    def test_group_errors(self):
        predictions = fit.read(fit.OUT / "predictions.csv")
        t = predictions[predictions.scope == "full"]
        diffs = fit.read(fit.OUT / "errors.csv")
        stats = diffs[diffs.scope == "full"].set_index("method", verify_integrity=True)
        omissions = fit.read(fit.OUT / "leave_one_out.csv")
        omissions = omissions[omissions.scope == "full"].set_index(
            "key", verify_integrity=True
        )
        roster = fit.read(fit.OUT / "review.csv")
        self.assertEqual(
            set(roster.loc[roster.status == "retain", "trial"]), set(t.trial)
        )
        first = ev.METHOD
        np.testing.assert_allclose(t[first], (t[first + "_22"] + t[first + "_251"]) / 2)
        for name in (first, *ev.SIMPLE, "smooth21_3000", "unpaired_3000", "plain_3000"):
            e = (t[name] - t.y).abs().groupby(t.key).mean()
            self.assertAlmostEqual(e.mean(), stats.at[name, "mae"])
            self.assertAlmostEqual(
                stats.at[name, "difference"], stats.at[first, "mae"] - e.mean()
            )
            for key in e.index:
                self.assertAlmostEqual(omissions.at[key, name], e.drop(key).mean())

    def test_lines(self):
        t = fit.read(fit.OUT / "predictions.csv")
        result = fit.read(fit.OUT / "slopes.csv").set_index(
            "scope", verify_integrity=True
        )
        self.assertEqual(set(result.index), set(t.scope))
        for s, g in t.groupby("scope"):
            row = result.loc[s]
            for method, key in [
                ("origin", "real"),
                ("smooth_linear_3000", "generated"),
            ]:
                x = g.x.to_numpy()
                y = g[method].to_numpy()
                self.assertAlmostEqual(row[key + "_slope"], x @ y / (x @ x))
                self.assertAlmostEqual(
                    row[key + "_mae"],
                    (g[method] - g.y).abs().groupby(g.key).mean().mean(),
                )
            self.assertAlmostEqual(row.generated_mae - row.real_mae, row.difference)
            left = fit.read(fit.OUT / "leave_one_out.csv")
            subset = left[left.scope == s]
            delta = subset.smooth_linear_3000 - subset.origin
            self.assertEqual(row.omissions_ahead, (delta < 0).sum())
            self.assertAlmostEqual(row.min_omitted, delta.min())
            self.assertAlmostEqual(row.max_omitted, delta.max())
