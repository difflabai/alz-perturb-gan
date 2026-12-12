"""Holdout guards. Only simulated profiles and labels are used here."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from anticipate import PANEL, TARGET, project
from holdout import bootstraps, decision, differences, membership, score


class Holdout(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(651)
        self.x = pd.DataFrame(self.rng.normal(size=(64, len(PANEL))), columns=PANEL)
        self.y = np.array([0, 1] * 32)

    def test_partition(self):
        meta = pd.DataFrame(index=["z", "b", "c", "a"])
        np.testing.assert_array_equal(membership(meta, pd.Index(["a", "c"])), [1, 0])
        for bad in [["a", "c", "x"], ["b", "b"], list(meta.index)]:
            with self.assertRaises(ValueError):
                membership(meta, pd.Index(bad))

    def test_reconstruction_uses_training_only(self):
        genes = PANEL[1:9]
        a = self.x[genes].values
        s = SimpleNamespace(
            train=np.arange(44),
            test=np.arange(44, 64),
            genes=genes,
            dual=np.eye(8),
            coord=a - a[:44].mean(0),
            labels=self.y.copy(),
        )
        states = [
            {
                m: {k: self.rng.normal(size=(2, 64, 8)) for k in (750, 1500, 3000)}
                for m in ("separate", "conditional")
            }
            for _ in range(2)
        ]
        trained = list(project(s, self.x, states))
        s.labels[s.test] = 1 - s.labels[s.test]
        self.x.loc[s.test, PANEL] += 12
        for first, second in zip(trained, project(s, self.x, states), strict=True):
            np.testing.assert_array_equal(first[2], second[2])
        np.testing.assert_allclose(trained[1][2][1:9], trained[2][2][1:9])

    def test_bootstrap(self):
        a = bootstraps(self.y, 52, 1301)
        self.assertEqual(a.shape, (52, 64))
        self.assertTrue((self.y[a].sum(1) == 32).all())
        with self.assertRaises(ValueError):
            bootstraps(self.y * 0, 2, 13)

    def test_covariates_and_state(self):
        nuisance = self.rng.normal(size=64)
        self.x[TARGET] = 0.45 * self.y + 2 * nuisance + 7 * self.x[PANEL[1:4]].mean(1)
        z = np.column_stack([np.ones(64), self.y, nuisance, np.zeros(64)])
        estimates = differences(self.x, z, draws=100)
        self.assertAlmostEqual(
            estimates.loc[estimates.model == "state", "delta"].item(), 0.45
        )
        with self.assertRaises(ValueError):
            differences(self.x, np.column_stack([z, nuisance]), draws=10)

    def test_both_losses_required(self):
        frame = pd.DataFrame({"method": ["direct", "separate"], "step": [0, 3000]})
        frame[PANEL] = np.zeros((2, len(PANEL)))
        frame.loc[0, TARGET] = 0.1
        frame.loc[1, "GPNMB"] = 2
        truth = pd.DataFrame({"gene": PANEL, "delta": 0, "model": "raw"})
        self.assertFalse(score(frame, truth).passes.any())
        frame.loc[1, "GPNMB"] = 0
        self.assertTrue(score(frame, truth).passes.iloc[-1])
        frame.loc[0, TARGET] = 0
        self.assertFalse(score(frame, truth).passes.any())

    def test_distinct_requires_both(self):
        tab = pd.DataFrame(
            {
                "gene": TARGET,
                "stratum": ["paired"] * 3 + ["unpaired"] * 3,
                "model": ["raw", "adjusted", "state"] * 2,
                "delta": [0.16, 0.12, 0.09, 0.15, 0.09, 0.06],
                "low": 0.01,
            }
        )
        self.assertTrue(decision(tab)["retained_and_distinct"])
        tab.loc[2, "delta"] = 0.04
        self.assertFalse(decision(tab)["retained_and_distinct"])
        tab.loc[4, "low"] = -0.03
        self.assertFalse(decision(tab)["replicated_in_stratum"])


if __name__ == "__main__":
    unittest.main()
