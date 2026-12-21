"""Identity, invariance to traversal, missing rankings and equal budgets."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import notation_eval as review
    import notation_normalize as fix
    import notation_panel as prep
    import notation_rank as rank


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.s, self.key = prep.identity("N[C@](C)(F)O")
        self.kw = {"verified_smiles": self.s, "verified_key": self.key}

    def test_same_molecule(self):
        self.assertEqual(fix.canonical_input("N[C@](C)(F)O", **self.kw), self.s)
        self.assertEqual(fix.canonical_input(self.s, **self.kw), self.s)

    def test_stereo(self):
        for s in ["N[C@@](C)(F)O", "NC(C)(F)O", "[15NH2][C@](C)(F)O"]:
            with self.assertRaises(ValueError):
                fix.canonical_input(s, **self.kw)

    def test_no_aliases_or_salts(self):
        for s in [
            self.s + ".[Na+]",
            self.s + " HCTZ",
            self.s + "\n",
            self.s + " |atom|",
            "*",
            "COC",
            None,
        ]:
            with self.assertRaises(ValueError):
                fix.canonical_input(s, **self.kw)

    def test_full_key(self):
        with self.assertRaises(ValueError):
            fix.canonical_input(
                self.s, verified_smiles=self.s, verified_key=self.key[:14]
            )
        with self.assertRaises(ValueError):
            fix.canonical_input(
                self.s,
                verified_smiles=self.s,
                verified_key=self.key[:14] + "-UHFFFAOYSA-N",
            )

    def test_no_changed_name(self):
        x = prep.frozen().iloc[:3].copy()
        x.loc[1, "name"] = "changed"
        with self.assertRaises(ValueError):
            fix.normalized(x)
        x.loc[1, "name"] = x.iloc[0]["name"]
        x.loc[1, "um"] = 5
        with self.assertRaises(ValueError):
            fix.normalized(x)

    def test_writings(self):
        x = prep.frozen()
        self.assertTrue(x.distinct.eq(3).all())
        self.assertEqual(len(set(x.inchikey)), len(x) // 3)
        self.assertTrue(
            fix.normalized(x).groupby("parent").smiles.nunique().eq(1).all()
        )
        self.assertTrue((x.groupby("parent").field_tokens.nunique() == 1).any())

    def test_fixed(self):
        u = prep.rewrite("test", self.s, self.key, len)
        self.assertEqual(u, prep.rewrite("test", self.s, self.key, len))
        self.assertNotEqual(u[0], u[1])
        self.assertTrue(all(prep.identity(s) == (self.s, self.key) for s in u))


class MovementTests(unittest.TestCase):
    def test_single(self):
        first = pd.Series([4.0, 2.0, 3.0], index=["a", "b", "c"])
        new = pd.Series([1.0, 3.0, 4.0], index=["a", "b", "c"])
        np.testing.assert_array_equal(rank.single(first, first), [1, 3, 2])
        np.testing.assert_array_equal(rank.single(first, new), [3, 2, 2])
        with self.assertRaises(ValueError):
            rank.single(first, new.iloc[::-1])

    def test_bad_scores(self):
        s = pd.Series([1.0, 2.0, np.nan], index=["c", "a", "b"])
        with self.assertRaises(ValueError):
            rank.single(s, s)

    def test_equal_budget(self):
        a = pd.DataFrame(
            {
                "drug": ["t", "a", "b"],
                "trial": ["t1", "t2", "t3"],
                "parent": ["Y", "X", "Z"],
                "x": [0.2, 0.2, 0.1],
            }
        )
        t, _, v = rank.old.rank_panel(a, "daily", {"x": "Test"}, 1)
        self.assertEqual(v["Test"], ["X"])
        self.assertEqual(t.picked.sum(), 1)

    def test_score_before_rank(self):
        a = pd.DataFrame(
            {
                "range": [1, 2, 3],
                "solo_range": [0, 2, 1],
                "slots": [1] * 3,
                "matched": [True, False, False],
                "stable": [False] * 3,
                "sometimes": [True, True, False],
                "pair_stable": [True, False, False],
                "original": [1, 2, 3],
                "without_original": [2, 1, 3],
            }
        )
        z = review.describe(a)
        self.assertEqual(z["held_out_original"], 0)
        self.assertEqual(z["stable_pair"], 1)
        self.assertEqual(z["moved_alone"], 2)
        self.assertEqual(z["matched"], 1)


if __name__ == "__main__":
    unittest.main()
