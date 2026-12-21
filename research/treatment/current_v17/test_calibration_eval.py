"""Stress edge cases for assay identification, missing readings and follow-up diagnostics."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import calibration_eval as e
    from calibration_core import D
if D == "alz":
    with local_imports():
        import calibration_controls as c
        import calibration_plates as b


class Budget(unittest.TestCase):
    def test_ties_and_swap(self):
        m = np.array([[2.0, 1.0], [1.0, 2.0]])
        i, j = np.array([0]), np.array([1])
        self.assertEqual(e.credits(m, m, i, j)[0], 1)
        self.assertEqual(e.credits(m[::-1], m, i, j)[0], 0)
        self.assertEqual(e.credits(m * 0 + 3, m, i, j)[0], 0.5)
        with self.assertRaises(ValueError):
            e.credits(m * np.nan, m, i, j)

    def test_exclude_same_family_and_amount_mismatch(self):
        z = pd.DataFrame(
            {
                "sample": list("abcde"),
                "family": list("abbcd"),
                "block": "A",
                "um": [1, 1, 1, 3, 3],
            }
        )
        pairs, i, j = e.pairs(z, np.arange(len(z)))
        self.assertEqual(set(zip(i, j)), {(0, 1), (0, 2), (3, 4)})
        self.assertTrue(pairs.fam_right.ne(pairs.fam_left).all())

    def test_cancel_shared_unknown(self):
        q = pd.DataFrame(
            {
                "id": list("abcdefgh"),
                "family": list("aabbcdff"),
                "key": list("abcdefgh"),
                "block": list("AAAABBBB"),
                "outcome": [
                    "pass",
                    "unknown",
                    "fail",
                    "unknown",
                    "pass",
                    "pass",
                    "unknown",
                    "fail",
                ],
            }
        )
        w = e.weights(q, 100)
        x = q.assign(picked=np.tile([True, True, False, False], 2))
        y = q.assign(
            picked=np.array([False, True, False, True, True, False, True, False])
        )
        change = e.change(x, y, w)
        self.assertEqual(
            (change["gain"], change["shared"], change["min_gain"], change["max_gain"]),
            (2, 2, 0, 2),
        )
        self.assertEqual(e.change(x, x, w)["low"], 0)
        self.assertEqual(e.change(x, x, w)["high"], 0)
        with self.assertRaises(ValueError):
            e.change(x, y.iloc[:-1], w)
        np.testing.assert_array_equal(
            e.by_family(w, ["a", "a"], slice(None))[:, 0],
            e.by_family(w, ["a", "a"], slice(None))[:, 1],
        )

    @unittest.skipUnless(D == "alz", "Neuron controls only")
    def test_all_solvent_splits(self):
        for n, size in [(11, 462), (12, 924)]:
            a, h = c.split(n)
            self.assertEqual(len(a), size)
            self.assertEqual(len(set(map(tuple, a))), size)
            np.testing.assert_array_equal(
                np.sort(np.hstack([a, h]), axis=1), np.tile(np.arange(n), (size, 1))
            )
        with self.assertRaises(ValueError):
            c.split(6)
        z = np.arange(8)
        q = np.eye(8)
        output = c.placebo(
            c.lab.make(q, np.stack([np.roll(z, i) for i in range(3)], 1)), 8
        )
        self.assertEqual(output.shape, (28, 3))

    @unittest.skipUnless(D == "alz", "Neuron plates only")
    def test_shift_never_uses_held_drug(self):
        ref = {
            "one": np.array([3.0, 2.0]),
            "two": np.array([5.0, 0.0]),
            "held": np.array([-100, 51]),
        }
        np.testing.assert_equal(b.estimate(ref, {"held"}), [4, 1])
        with self.assertRaises(ValueError):
            b.estimate(ref, {"one", "held"})


if __name__ == "__main__":
    unittest.main()
