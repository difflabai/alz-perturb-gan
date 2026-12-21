"""Check proof semantics against small independent exhaustive rankings."""

import itertools
import unittest
from fractions import Fraction

import numpy as np
import pandas as pd

import attainable_eval as grade
import attainable_search as fit
import attainable_verify as verify
from attainable_inputs import P, ranks, read


def exhaustive(x, i, k):
    # For two components, all order changes occur at pair intersections.
    breaks = {Fraction(0), Fraction(1)}
    for a, b in (x - x[i]).tolist():
        if a != b:
            sec = Fraction(b, b - a)
            if 0 < sec < 1:
                breaks.add(sec)
    order = sorted(breaks)
    for w in [*order, *[(a + b) / 2 for a, b in itertools.pairwise(order)]]:
        y = [w * int(a) + (1 - w) * int(b) for a, b in x]
        if i in sorted(range(len(x)), key=lambda j: -y[j])[:k]:
            return True
    return False


class ProofTests(unittest.TestCase):
    def test_ranks(self):
        a = np.array([[1, 5], [2, 5], [2, 5], [4, 5]])
        z = ranks(a, np.array([[0, 5], [1, 6], [2, 4], [3, 3], [5, 5]]))
        np.testing.assert_array_equal(z, [[-4, 0], [-3, 4], [0, -4], [2, -4], [4, 0]])
        with self.assertRaises(ValueError):
            ranks(a, a * np.nan)

    def test_rival_mixture(self):
        # Every rival loses on some input. Three disjoint pairs force three seats.
        z = np.array([[0, 0]] + [[3, -1], [-1, 3]] * 3)
        self.assertTrue(np.all(np.min(z[1:], axis=1) < 0))
        r = fit.search(z, 0, 3)
        self.assertEqual(verify.validate(z, 0, r, 3)["status"], "excluded")
        self.assertTrue(
            verify.cannot_cover(
                [frozenset([0, 1]), frozenset([1, 2]), frozenset([0, 2])], 1
            )
        )
        self.assertFalse(verify.cannot_cover([frozenset([0, 1]), frozenset([1, 2])], 1))

    def test_stable_tie(self):
        z = np.zeros((8, 3), dtype=np.int64)
        for i in range(8):
            r = verify.validate(z, i, fit.search(z, i))
            self.assertEqual(r["status"], "possible" if i < 5 else "excluded")
            self.assertEqual(r["tied_cut"], i < 5)
        with self.assertRaises(ValueError):
            verify.conflict(z, 0, [[1, 1]])
        self.assertEqual(verify.conflict(z, 2, [[0, 1], [3, 1]]), {0, 3})

    def test_falsified_certificates(self):
        z = np.array([[2, -1], [-1, 2], [0, 0], [2, -1]])
        for group in [
            [],
            [[2, 1]],
            [[0, 0]],
            [[1, -9]],
            [[0, 1], [0, 1]],
            [[0, 100], [1, 1]],
            [[8, 1]],
        ]:
            with self.assertRaises(ValueError):
                verify.conflict(z, 2, group)
        for w in [[0, 0], [1], [-2, 3], [0.2, 0.8], [False, 1], [1, 1]]:
            with self.assertRaises(ValueError):
                verify.validate(z, 2, {"weights": w}, 1)
        with self.assertRaises(ValueError):
            verify.validate(z, 2, {"groups": [[[0, 1], [1, 1]]] * 3}, 2)
        self.assertEqual(verify.validate(z, 2, {"open": True})["status"], "open")
        self.assertEqual(verify.ranking(z, 0, [10**40, 1])[0], 1)

    def test_sweep(self):
        rng = np.random.default_rng(127)
        proven = 0
        for _ in range(16):
            z = rng.integers(-6, 7, (10, 2))
            for i, k in itertools.product(range(len(z)), [1, 3, 5]):
                answer = verify.validate(z, i, fit.search(z, i, k), k)
                if answer["status"] != "open":
                    proven += 1
                    self.assertEqual(
                        answer["status"] == "possible", exhaustive(z, i, k)
                    )
        self.assertEqual(proven, 480)

    def test_saved_proofs(self):
        u = verify.run()
        self.assertTrue(u.status.isin(["excluded", "possible"]).all())
        g, r = grade.panel(u)
        audit = grade.earlier(g)
        self.assertEqual(audit.loc[audit.source.eq("All draws"), "lists"].item(), 4096)
        self.assertTrue(g.loc[g.final, "possible"].all())
        self.assertTrue(g.loc[g.seen, "possible"].all())
        self.assertEqual(g.final.sum(), 20)
        self.assertTrue((g[g.final].groupby("fold").size() == 5).all())
        pd.testing.assert_frame_equal(grade.summarize(g), read(P / "summary.csv"))
        self.assertTrue(r.phase4.any())
        self.assertFalse(any(g.outcome.eq("pass") & g.familiar & g.final))

    def test_cross_project_totals(self):
        expected = {
            1099: (96, 40, 25, 3, 1),
            1476: (100, 36, 7, 1, 0),
            972: (115, 52, 15, 2, 0),
        }
        q = read(P / "summary.csv")
        v = q[q.fold.eq(-1)].set_index(["panel", "outcome"], verify_integrity=True)
        n = v.at[("all", "any"), "n"]
        actual = (
            v.at[("all", "pass"), "n"],
            v.at[("all", "pass"), "possible"],
            v.at[("familiar", "any"), "n"],
            v.at[("familiar", "pass"), "n"],
            v.at[("familiar", "pass"), "possible"],
        )
        self.assertEqual(actual, expected[n])


if __name__ == "__main__":
    unittest.main()
