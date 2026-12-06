"""Check two-trial evidence and integration over design and effect uncertainty."""

import unittest
from itertools import combinations

import numpy as np
import pandas as pd
from forecast import Z, exceedance
from scipy.stats import norm
from score import replication


class ReplicationTest(unittest.TestCase):
    def test_sampling_uncertainty_and_effect_variation(self):
        x = np.array([-0.3, 0.6])
        weights = np.array([0.25, 0.75])
        target = 0.1 + Z * 0.17
        want = sum(
            w * norm.sf(target, loc=mu, scale=np.sqrt(0.17**2 + 0.22**2 + 0.13**2))
            for mu, w in zip(x, weights)
        )
        self.assertAlmostEqual(exceedance(x, weights, 0.22, 0.17, 0.13, 0.1), want)
        self.assertAlmostEqual(
            exceedance(np.zeros(1), np.ones(1), 0, 0.17, 0, 0), 0.025
        )

    def test_replication_uses_the_two_best_distinct_trials(self):
        groups = {
            "a": [0.001, 0.012, 0.9],
            "b": [0.00001, 0.6],
            "c": [0.003, 0.002],
            "d": [0.01, 0.02, 0.04, 0.08],
        }
        frame = pd.DataFrame(
            [
                {"drug": drug, "margin": 0, "panel": "original", "one_sided_p": p}
                for drug, ps in groups.items()
                for p in ps
            ]
        )
        results = replication(frame).set_index("drug")
        for drug, ps in groups.items():
            expected = max(
                min(1, len(subset) * min(subset))
                for subset in combinations(ps, len(ps) - 1)
            )
            self.assertAlmostEqual(results.loc[drug, "replication_p"], expected)
            tests = results.replication_p.to_dict()
            holm = max(
                min(1, len(s) * min(tests[g] for g in s))
                for n in range(1, len(tests) + 1)
                for s in combinations(tests, n)
                if drug in s
            )
            self.assertAlmostEqual(results.loc[drug, "holm_p"], holm)
        self.assertTrue(results.loc["c", "replicated"])
        self.assertFalse(results.loc["b", "replicated"])


if __name__ == "__main__":
    unittest.main()
