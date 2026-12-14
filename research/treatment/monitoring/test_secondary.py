import unittest

import numpy as np
import pandas as pd

from secondary import HERE, contrast, select


class Budget(unittest.TestCase):
    def test_sets(self):
        q = contrast(
            np.array([1, 1, 0, 1]),
            np.array([1, 1, 0, 0], bool),
            np.array([0, 1, 1, 0], bool),
        )
        self.assertEqual(
            [
                q[k]
                for k in (
                    "common",
                    "captured_by_both",
                    "only_primary",
                    "only_other",
                    "missed_by_both",
                )
            ],
            [1, 1, 1, 0, 1],
        )

    def test_arms(self):
        p = np.array([0.8, 0.7, 0.2, 0.2, 0.2, 0.2])
        key = np.array(list("defcab"))
        arms = np.array([0, 0, 1, 1, 1, 1])
        self.assertEqual(np.flatnonzero(select(p, key, arms, False)).tolist(), [0, 1])
        self.assertEqual(np.flatnonzero(select(p, key, arms, True)).tolist(), [0, 4])
        with self.assertRaises(ValueError):
            select(p, np.array(list("aaaaba")), arms, False)

    def test_denominators(self):
        t = pd.read_csv(HERE / "cases.csv")
        self.assertTrue((t.events <= t.valid).all())
        self.assertTrue((t.valid + t.missing == t.total).all())
        for _, v in t.groupby(["study", "field"]):
            self.assertEqual(1, v.groupby(["budget", "model"]).events.sum().nunique())

    def test_diagnostic(self):
        t = pd.read_csv(HERE / "routes.csv")
        self.assertTrue(t.query("width<=8").same_draw.all())
        self.assertFalse(t.query("width==17").same_draw.any())
        self.assertEqual(pd.read_csv(HERE / "matched.csv").matched.sum(), 54)
