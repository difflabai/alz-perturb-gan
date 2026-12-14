import itertools
import unittest

import numpy as np

from cognition import brier, counts, holm, trial


class OutcomeTests(unittest.TestCase):
    def test_binary_error(self):
        a = [1] * 7 + [0] * 6
        b = [1] + [0] * 10
        r = []
        for i, j in itertools.product(range(len(a)), range(len(b))):
            u = np.delete(a, i)
            v = np.delete(b, j)
            pair = np.array([a[i], b[j]])
            r.append(
                [
                    np.mean((pair - x) ** 2)
                    for x in ([u.mean(), v.mean()], np.mean(np.r_[u, v]), 0)
                ]
            )
        np.testing.assert_allclose(np.mean(r, axis=0), brier(7, 13, 1, 11))

    def test_tail(self):
        result = counts(3, 4, 1, 4)
        gains = []
        v = np.r_[np.ones(4), np.zeros(4)]
        for s in itertools.combinations(range(8), 4):
            n = int(sum(v[list(s)]))
            t, q, _ = brier(n, 4, 4 - n, 4)
            gains.append(q - t)
        self.assertAlmostEqual(
            np.mean(
                np.array(gains) >= result["pooled_brier"] - result["arm_brier"] - 1e-12
            ),
            result["gain_p"],
        )

    def test_denominators(self):
        t = trial()
        self.assertEqual(t["verbal"].placebo.tolist(), [12, 11])
        self.assertEqual(len(t["missing"]), 10)
        self.assertTrue((t["missing"].treated + t["missing"].placebo).eq(27).all())
        self.assertAlmostEqual(t["missing"].fisher_p.max(), 0.236460717)

    def test_holm(self):
        np.testing.assert_allclose(
            holm([0.05, 0.03, 0.002, 0.2]), [0.1, 0.09, 0.008, 0.2]
        )
