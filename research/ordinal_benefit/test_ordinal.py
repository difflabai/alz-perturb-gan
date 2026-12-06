"""Check sharp bounds on tiny populations and verify person-level scoring."""

import itertools
import unittest

import numpy as np
from analyze import mean_se, score_vectors
from bounds import independent, sampling_envelope, sharp


class OrdinalTests(unittest.TestCase):
    def test_against_all_pairings(self):
        a = np.array([0, 1, 1, 2, 3])
        c = np.array([1, 0, 3, 2, 3])
        q = np.stack([np.bincount(x, minlength=4) / 5 for x in [a, c]])
        out = sharp(q)
        pairings = np.array(list(itertools.permutations(c)))
        for event, mask in [
            ("better", a > pairings),
            ("better_by_two", a >= pairings + 2),
            ("worse", a < pairings),
            ("same", a == pairings),
        ]:
            fraction = mask.mean(axis=1)
            np.testing.assert_allclose(
                out[event], [fraction.min(), fraction.max()], atol=1e-10
            )
            self.assertAlmostEqual(independent(q)[event], fraction.mean())

    def test_closed_form_strict_bounds(self):
        rng = np.random.default_rng(136)
        for k in [2, 3, 4, 7]:
            for _ in range(5):
                q = rng.dirichlet(np.ones(k), size=2)
                fa, fc = q.cumsum(axis=1)
                exact = sharp(q)["better"]
                expected = [max(0, (fc - fa).max()), 1 + (np.r_[0, fc[:-1]] - fa).min()]
                np.testing.assert_allclose(exact, expected, atol=1e-9)

    def test_unknown_outcomes(self):
        obs = np.array([[1, 1, 1], [0, 1, 2]])
        n = np.array([4, 4])
        unknown = sharp(obs / n[:, None])
        envelope = sampling_envelope(obs, n)
        levels = np.eye(3)
        completed = [
            sharp((obs + np.array([a, c])) / 4)
            for a, c in itertools.product(levels, repeat=2)
        ]
        for name, (lo, hi) in unknown.items():
            self.assertAlmostEqual(lo, min(row[name][0] for row in completed))
            self.assertAlmostEqual(hi, max(row[name][1] for row in completed))
            self.assertLessEqual(envelope[name][0], lo + 1e-9)
            self.assertGreaterEqual(envelope[name][1], hi - 1e-9)
        with self.assertRaises(ValueError):
            sampling_envelope(obs, n - 2)

    def test_scores_from_participants(self):
        q = np.array([[0.2, 0.5, 0.3], [0.7, 0.15, 0.15]])
        ns = np.array([[1, 3, 2], [3, 1, 1]])
        for metric, values in score_vectors(q).items():
            arms = []
            for p, counts in zip(q, ns, strict=True):
                out = []
                for rank in np.repeat(np.arange(3), counts):
                    if metric == "rps":
                        out.append(
                            np.mean(
                                [
                                    (sum(p[: j + 1]) - int(rank <= j)) ** 2
                                    for j in (0, 1)
                                ]
                            )
                        )
                    else:
                        out.append(-np.log(p[rank]))
                arms.append(out)
            np.testing.assert_allclose(
                mean_se(values, ns),
                [
                    np.mean([np.mean(x) for x in arms]),
                    np.sqrt(sum(np.var(x, ddof=1) / len(x) for x in arms)) / 2,
                ],
            )


if __name__ == "__main__":
    unittest.main()
