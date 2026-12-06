"""Check finite-sample scoring against enumeration of individual held-out patients."""

import itertools
import unittest

import numpy as np
from analyze import local_splits, predict, score_splits
from scipy.stats import betabinom


class BorrowingTest(unittest.TestCase):
    def test_exact_held_out_loss_and_difference(self):
        groups = [[1, 0, 1, 0, 0], [1, 0, 0, 0, 0, 0]]
        q = [0.72, 0.23]
        m = 2
        c = 5
        possibilities = []
        for people, p in zip(groups, q):
            cases = []
            for chosen in itertools.combinations(range(len(people)), m):
                y = sum(people[j] for j in chosen)
                held = [label for j, label in enumerate(people) if j not in chosen]
                a, b = 0.5 + c * p, 0.5 + c * (1 - p)
                lik = betabinom.pmf(y, m, a, b)
                w = lik / (lik + betabinom.pmf(y, m, 0.5, 0.5))
                forecast = w * (a + y) / (a + b + m) + (1 - w) * (0.5 + y) / (1 + m)
                loss = -np.mean(
                    [np.log(forecast if label else 1 - forecast) for label in held]
                )
                cases.append((forecast - np.mean(held), loss))
            possibilities.append(cases)
        errors = []
        losses = []
        for (a, la), (b, lb) in itertools.product(*possibilities):
            errors.append(abs(a - b) * 100)
            losses.append((la + lb) / 2)
        states = [local_splits(sum(g), len(g), m) for g in groups]
        actual = score_splits(states, q, c, m, "robust empirical")
        self.assertAlmostEqual(actual["difference_error_pp"], np.mean(errors))
        self.assertAlmostEqual(actual["log_loss"], np.mean(losses))

    def test_borrowing_after_agreement_and_conflict(self):
        probabilities, weights = predict(
            "robust empirical", 0.8, 25, 25, np.array([0, 20])
        )
        self.assertLess(weights[0], 0.01)
        self.assertGreater(weights[1], 0.75)
        self.assertLess(probabilities[0], 0.03)
        np.testing.assert_allclose(
            predict("local only", 0.8, 25, 25, np.array([0]))[0], 0.5 / 26
        )
        self.assertEqual(
            predict("robust empirical", 0.8, 25, 0, np.array([0]))[1][0], 0.5
        )


if __name__ == "__main__":
    unittest.main()
