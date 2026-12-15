"""Small controls and external replay checks."""

import unittest
from itertools import combinations

import numpy as np
import pandas as pd

from enroll import check_inputs, join, select_pair
from score import (
    benchmark,
    controls,
    enumerate_noise,
    exposures,
    measure,
    paired,
    read,
    score,
    top,
    unit,
)


class NeuralTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        check_inputs()
        cls.agg, cls.each, cls.ctrls, cls.ref = measure()
        cls.exp = exposures(cls.agg, cls.ctrls, cls.ref)
        cls.results = benchmark(cls.agg)

    def test_ceiling_and_separation(self):
        self.assertEqual(select_pair([1, 2, 3, 10], 3), (3, 1))
        self.assertEqual(select_pair([0.3, 1, 3, 10], 0.74), (0.3, None))
        self.assertEqual(select_pair([2, 3, 8], 1), (None, None))
        self.assertEqual(select_pair([1, 2, 3, 4], 4), (4, 2))

    def test_no_stereo_shortcut(self):
        mol = pd.DataFrame({"inchikey": ["A-B-C"], "key": ["K"]})
        probes = pd.DataFrame({"inchikey": ["A-B-C", "A-V-C", np.nan]})
        self.assertEqual(join(probes, mol).key.notna().tolist(), [True, False, False])
        with self.assertRaises(ValueError):
            join(probes, pd.concat([mol, mol]))
        exp = self.exp[self.exp.source == "blood"]
        self.assertEqual(
            set(exp.loc[exp.low.notna() & exp.identity.eq("full key"), "drug"]),
            {"pazopanib"},
        )
        self.assertFalse(exp.drug.isin(["sunitinib", "belinostat"]).any())

    def test_locked_samples(self):
        c = read("coverage.csv")
        self.assertEqual(
            c.reason.value_counts().to_dict(),
            {"no exact sample ID": 8, "fewer than 30,000 counts": 81, "retained": 683},
        )
        self.assertEqual(self.ref.shape, (2, 940))
        self.assertEqual(
            {k: len(v) for k, v in self.ctrls.items()}, {"DGE1": 11, "DGE2": 12}
        )
        self.assertEqual(c.well.nunique(), len(c))
        self.assertEqual(self.each.well.nunique(), len(self.each))
        self.assertTrue(self.agg.loc[self.agg.usable < 3, "direct"].isna().all())
        self.assertFalse(self.agg.loc[self.agg.usable >= 3, "direct"].isna().any())

    def test_pearson_and_leave_one_out(self):
        rng = np.random.default_rng(9)
        v, x, ref = (
            rng.normal(size=(7, 14)),
            rng.normal(size=(3, 14)),
            rng.normal(size=(2, 14)),
        )
        d, y, loo = controls(x, v, ref)
        for k, r in zip(["direct", "separate"], ref, strict=True):
            self.assertAlmostEqual(d[k], -np.corrcoef(x.mean(0) - v.mean(0), r)[0, 1])
        for i in range(3):
            self.assertAlmostEqual(y[i], -np.corrcoef(x[i] - v.mean(0), ref[0])[0, 1])
            reduced = np.delete(x, i, axis=0)
            self.assertAlmostEqual(
                loo[i], -np.corrcoef(reduced.mean(0) - v.mean(0), ref[0])[0, 1]
            )
        with self.assertRaises(ValueError):
            controls(x[:2], v, ref)
        with self.assertRaises(ValueError):
            controls(x, v[:5], ref)
        with self.assertRaises(ValueError):
            unit(np.ones(3))
        self.assertAlmostEqual(score(-ref[0], ref[0]), 1.0)

    def test_disjoint_vehicle_splits(self):
        rng = np.random.default_rng(732)
        x = rng.normal(size=(8, 15))
        r = rng.normal(size=15)
        offsets = set(range(len(x)))
        observed = []
        for a, b in combinations(combinations(range(len(x)), 3), 2):
            if not set(a).isdisjoint(b):
                continue
            ctrl = x[sorted(offsets - set(a) - set(b))].mean(0)
            observed.append(
                min(
                    -np.corrcoef(r, x[list(ids)].mean(0) - ctrl)[0, 1] for ids in (a, b)
                )
            )
        np.testing.assert_allclose(
            sorted(observed), sorted(enumerate_noise(x, r)), atol=1e-12
        )
        self.assertEqual(len(observed), 280)
        self.assertEqual(self.exp.at_least.dropna().tolist(), [2146, 1332, 1218])
        self.assertEqual(set(self.exp.total_splits.dropna()), {4620})

    def test_level_and_plate_mismatch(self):
        x = paired(self.agg, "DGE1", "metformin", 0.3, 1.0)
        self.assertEqual(x["direct_both"], 0)
        with self.assertRaises(KeyError):
            paired(self.agg, "DGE2", "metformin", 0.3, 1.0)
        with self.assertRaises(ValueError):
            paired(self.agg, "DGE1", "metformin", 1.0, 1.0)
        self.assertNotIn(
            "direct_both", paired(self.agg, "DGE2", "sorafenib", 1.0, 10.0)
        )
        self.assertTrue(self.exp.loc[self.exp.low.isna(), "direct_both"].isna().all())

    def test_equal_lists(self):
        _, stats, sens, agreement = self.results
        self.assertEqual(set(stats.available), {8})
        self.assertEqual(len(stats), 34)
        self.assertEqual(set(stats.positives), {3})
        self.assertEqual(set(stats.expected), {1.875})
        self.assertEqual(set(stats.well_min), {0})
        self.assertEqual(stats.original_both.sum(), 0)
        self.assertTrue(stats.picks.map(lambda s: len(set(s.split("|"))) == 5).all())
        self.assertEqual(set(sens.remaining), {7})
        self.assertEqual(len(sens), 8 * 34)
        self.assertEqual(agreement.iloc[0].same_direction_10, 5)
        self.assertEqual(
            stats.set_index("method")
            .loc[
                [
                    "ParticleGAN",
                    "ParticleGAN repeat",
                    "CellGemma generated",
                    "Fingerprint",
                    "Earlier measurement",
                ],
                "direct",
            ]
            .tolist(),
            [2, 1, 2, 1, 3],
        )
        fake = pd.DataFrame({"key": ["z", "a", "b"], "score": [1, 1, 1]})
        self.assertEqual(top(fake, "score", 2).key.tolist(), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
