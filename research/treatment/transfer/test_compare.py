import unittest

import numpy as np
import pandas as pd

from compare import METHODS, PRIMARY, bounds, eval_scope


class Compare(unittest.TestCase):
    def test_common_unresolved(self):
        a = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 1.0, 0.0, 0.0])
        self.assertEqual(
            bounds(np.array([np.nan, 1.0, np.nan, 0.0, 1.0]), a, b), (0, 1)
        )
        self.assertEqual(bounds(np.array([np.nan] * 5), a, b), (-1, 1))

    def test_ties(self):
        candidates = pd.DataFrame(
            {
                "parent": list("abcdef"),
                "trial": list("ABCDEF"),
                "name": list("uvwxyz"),
                "tau_train": [False] * 6,
                "outcome": ["pass", "unknown", "fail", "pass", "fail", "fail"],
                **{m: np.zeros(6) for m in METHODS},
            }
        )
        candidates[PRIMARY] = [3, 2, 1, 1, 0, 0]
        scores, detail, gate = eval_scope(candidates, "all", 2)
        self.assertFalse(gate["met"])
        self.assertEqual(len(detail), 6 * len(METHODS))
        simple = next(r for r in scores if r["rule"] == "action")
        self.assertAlmostEqual(simple["tie_pass"], 2 / 3)
        self.assertAlmostEqual(simple["gain_min"], 0)
        self.assertEqual(simple["gain_max"], 0)
        self.assertFalse(eval_scope(candidates.iloc[:1], "empty", 2)[2]["enough_slots"])
