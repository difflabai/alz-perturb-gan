"""Artificial matrices and matched labels to check one specimen per person."""

import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

from pathology import (
    MAIN,
    adjusted,
    corr,
    estimate,
    judge,
    permute,
    probability,
    scores,
)
from source_trial import COUNT, GROUPS, HIGH, ids, normalize
from spot_counts import MARKERS, MYELOID, PANEL, VIEWS, collapse, masks, models


class Samples(unittest.TestCase):
    def test_suffixes(self):
        self.assertEqual(ids("A34583-2"), ids("A34583"))
        self.assertEqual(ids("A34291A"), ids("A34291"))
        self.assertNotEqual(ids("otherA"), ids("other"))
        self.assertNotEqual(ids("A34583-3"), ids("A34583"))
        self.assertEqual(ids("AN1792.102.10"), ids("102-10"))
        self.assertNotEqual(ids("102-10"), ids("102-1"))
        self.assertIsNone(normalize("n/k"))
        self.assertEqual(normalize("2.0"), normalize("2"))

    def test_compartments(self):
        x = np.array([10] * 20)
        mt = np.zeros(20)
        mt[0] = 3
        mt[1] = 2
        subset = np.arange(20) % 5
        v = masks(x, mt, subset)
        self.assertEqual(v["all"].sum(), 20)
        self.assertEqual(v["filtered"].sum(), 19)
        np.testing.assert_array_equal(np.flatnonzero(v["enriched"]), [4, 9, 14, 19])
        with self.assertRaises(ValueError):
            masks(x, mt, np.zeros(20))

    def test_duplicates(self):
        name = MARKERS + ["MT-A", "Z", "Z"]
        x = np.ones((len(name), 20), int)
        x[MARKERS.index(MYELOID[0]), 0] += 15
        a = collapse(csr_matrix(x), name)
        self.assertEqual(a[0]["library"], x.sum())
        self.assertEqual(a[0][MYELOID[0]], 35)
        with self.assertRaises(ValueError):
            collapse(csr_matrix(x), name[:-1] + [PANEL[2]])


class Statistics(unittest.TestCase):
    def test_ties(self):
        a = np.column_stack([np.arange(12) % 3, np.arange(12), np.zeros(12)])
        b = a[:, 0:1]
        r = corr(a, b)
        self.assertAlmostEqual(r[0, 0], 1)
        self.assertAlmostEqual(r[1, 0], spearmanr(a[:, 1], b[:, 0]).statistic)
        self.assertTrue(np.isnan(r[2, 0]))
        self.assertTrue(np.isnan(adjusted(a, b, b[:, 0])).all())
        p, q = permute(a, b, 99)
        self.assertTrue((p[:2] <= q[:2]).all())
        self.assertTrue(np.isnan(q[2, 0]))

    def test_order(self):
        x = np.array([0, 1, 1, 1])[:, None]
        group = np.array([False, False, True, True])
        obs, _ = probability(x, group, 19)
        self.assertAlmostEqual(obs[0], 0.75)

    def test_scoring(self):
        rng = np.random.default_rng(581)
        meta = pd.DataFrame(
            {
                "group": np.repeat(GROUPS, COUNT),
                "age": rng.normal(size=25),
                "female": np.arange(25) % 2,
                "plaque": np.arange(25)[::-1],
                "survival": rng.normal(size=25),
                "titre": rng.normal(size=25),
            }
        )
        x = pd.DataFrame(rng.normal(size=(25, len(MARKERS))), columns=MARKERS)
        m = models()
        z = scores(x, m)
        v = m.loc[m.method.eq("separate") & m.step.eq(3000), PANEL].to_numpy()[0]
        np.testing.assert_allclose(z[MAIN], x[PANEL].to_numpy() @ v / np.linalg.norm(v))
        z["lipid"] = np.arange(25)
        args = [
            estimate(z, meta, pd.Series(np.arange(25)), name, 80, 99) for name in VIEWS
        ]
        a, b, g = [pd.concat(items) for items in zip(*args)]
        self.assertTrue(judge(a, b, g).directional_caution.iloc[0])
        b.loc[b.marker.eq("lipid"), "higher_extensive"] = 0.1
        self.assertFalse(judge(a, b, g).directional_caution.iloc[0])
        with self.assertRaises(ValueError):
            judge(a, b, g[g.method != "direct"])
        self.assertEqual(meta.group.eq(HIGH).sum(), 7)
        with self.assertRaises(ValueError):
            estimate(z.iloc[::-1], meta, meta.age, "all", 2, 4)


if __name__ == "__main__":
    unittest.main()
