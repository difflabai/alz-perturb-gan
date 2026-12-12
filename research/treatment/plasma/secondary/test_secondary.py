import unittest

import numpy as np
import pandas as pd

from consistency import overlap
from match import adjudicate
from predict_extra import model
from reveal import assess


class AssayTests(unittest.TestCase):
    def test_bounds(self):
        a = np.array(["=", ">", ">", "=", "="])
        v = np.array([1.0, 0.5, 1.0, 1.1, 0.8])
        np.testing.assert_allclose(adjudicate(a, v, 1.0), [1, np.nan, 0, 0, 1])
        np.testing.assert_allclose(adjudicate(a, v, v), [1, 0, 0, 1, 1])

    def test_kernel_shrinkage(self):
        k = np.eye(5)
        t = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        y = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        p = model(k, t, y)
        np.testing.assert_allclose(p["kernel"], [0.6, 0.2])
        np.testing.assert_allclose(p["nearest"], [0.2, 0.2])
        np.testing.assert_allclose(p["prevalence"], [0.2, 0.2])

    def test_overlap_is_paired(self):
        a = pd.DataFrame(
            {
                "source_key": ["one", "two", "three"],
                "hit": [1, 0, 1],
                "op": ["="] * 3,
                "ac50": [0.2, 4.0, 0.001],
            }
        )
        b = a.iloc[[2, 0]].copy()
        b.loc[2, ["op", "hit", "ac50"]] = [">", 0, 30.0]
        result = overlap(a, b)
        self.assertEqual(
            (result["both_active"], result["index_only"], result["overlap"]), (1, 1, 2)
        )
        self.assertAlmostEqual(result["worst_point_or_bound"], 30000.0)

    def test_unknowns_not_failures(self):
        x = pd.DataFrame(
            {
                "key": "a",
                "label": [f"T{i:02d}" for i in range(21)],
                "kernel": np.arange(21),
                "nearest": np.ones(21),
                "prevalence": np.ones(21),
            }
        )
        y = x.loc[:19, ["key", "label"]].copy()
        y["positive"] = [0] * 19 + [1]
        _, r, _ = assess(x, y)
        rows = r.loc[r.method == "kernel"].set_index("pool")
        self.assertEqual(rows.loc["all", "unknown"], 1)
        self.assertEqual(rows.loc["reported", "unknown"], 0)
        self.assertTrue(rows.hits.eq(1).all())
