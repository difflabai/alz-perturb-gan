"""Tests of shared gene selection, age balance, leakage and paired scoring."""

import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import age_fit as af
import shared_data as sd
import shared_fit as sf
import shared_score as sc
from v17 import SEEDS, STEPS


class Refit(unittest.TestCase):
    def test_every_model_registered(self):
        tasks = list(sf.jobs())
        self.assertEqual(len(set(tasks)), 48)
        self.assertEqual(len({sf.path(*j) for j in tasks}), 48)
        self.assertEqual(len(sd.manifest()), 3)
        self.assertEqual(
            [r["previous_covered"] for r in sd.manifest().values()], [241, 242, 242]
        )
        self.assertEqual({r["covered"] for r in sd.manifest().values()}, {256})

    def test_exactly_one_identifier_and_symbol(self):
        x = pd.DataFrame({"symbol": list("AAZEBC"), "ensembl": list("123456")})
        y = pd.DataFrame({"symbol": list("AZWCCE"), "ensembl": list("137682")})
        # Z is the sole unambiguous match. E has the wrong identifier.
        shared = sd.meet(x, y)
        self.assertEqual(shared.to_dict("records"), [{"symbol": "Z", "ensembl": "3"}])
        pd.testing.assert_frame_equal(shared, sd.meet(y, x))
        with self.assertRaises(ValueError):
            sd.meet(x, y.assign(ensembl=list("137687")))

    def test_exclude_other_counts_from_denominator(self):
        x = pd.DataFrame({"symbol": list("ZAB"), "ensembl": list("123")})
        common = sd.meet(x, x.iloc[[0, 1]])
        inp = np.array([[1, 3, 60], [2, 6, 1]], dtype=float)
        got = sd.restrict(inp, x, common, pd.Index(["a", "b"]))
        self.assertEqual(list(got.columns), ["A", "Z"])
        np.testing.assert_allclose(np.expm1(got), [[7500, 2500], [7500, 2500]])
        with self.assertRaises(ValueError):
            sd.restrict(inp, x, common.assign(symbol="Q"), got.index)
        with self.assertRaises(ValueError):
            sd.restrict(inp, x, common, pd.Index(["a", "a"]))

    def test_observed_age(self):
        self.assertEqual(
            [
                af.age(v)
                for v in (
                    "79-year-old stage",
                    "80 year-old and over stage",
                    "89-year-old stage",
                )
            ],
            [79, 80, 89],
        )
        for bad in ("80 or ~", "unknown", "8-year-old stage"):
            with self.assertRaises(ValueError):
                af.age(bad)


class Older(unittest.TestCase):
    def setUp(self):
        self.q = pd.DataFrame(
            {
                "label": [0] * 6 + [1] * 6,
                "sex": ["female", "male", "female", "male", "male", "male"] * 2,
                af.OLDER: [True, True, True, True, False, True] * 2,
            }
        )
        self.sp = SimpleNamespace(
            train=np.array([0, 1, 2, 4, 6, 7, 8, 10]),
            donor=np.arange(12),
            labels=self.q.label.to_numpy().copy(),
            coord=np.arange(96).reshape(12, 8).astype(np.float32),
        )

    def test_person_draws_exact_strata_without_holdouts(self):
        altered = self.q.copy()
        altered.loc[[3, 5, 9, 11], af.OLDER] = False
        sample = af.batches(self.q, self.sp, 22, af.lf.MIXED)
        copy = af.batches(altered, self.sp, 22, af.lf.MIXED)
        for _ in range(6):
            labels, ids = next(sample)
            np.testing.assert_array_equal(next(copy)[1], ids)
            self.assertTrue(set(ids) <= {0, 1, 2, 6, 7, 8})
            self.assertEqual(np.bincount(labels).tolist(), [32, 32])
            self.assertEqual(np.bincount(ids)[[1, 7]].tolist(), [16, 16])
        broken = self.q.copy()
        broken.loc[1, af.OLDER] = False
        with self.assertRaises(ValueError):
            af.strata(self.sp, broken)
        with self.assertRaises(ValueError):
            af.strata(self.sp, self.q.iloc[::-1])

    def test_observations_and_bootstrap(self):
        q = self.q[self.q[af.OLDER]]
        a = sc.balanced_draws(q, 19, n=64)
        b = sc.balanced_draws(q, 20, n=64)
        np.testing.assert_array_equal(a[:, 0], b[:, 0])
        self.assertFalse(np.array_equal(a, b))
        for k in (0, 1):
            for s in af.SEX:
                mask = (q.label == k) & (q.sex == s)
                np.testing.assert_allclose(a[k][:, mask].sum(1), 0.5)
                self.assertEqual(a[1 - k][:, mask].sum(), 0)
            self.assertAlmostEqual(1 / np.square(a[k, 0]).sum(), 4.8)
        with self.assertRaises(ValueError):
            sc.balanced_draws(self.q, 19, n=4)
        np.testing.assert_allclose(
            sc.balanced_draws(q, sc.ss.SEED, n=8),
            sc.ss.weights(q, af.OLDER, 8),
            atol=0,
            rtol=0,
        )

    def test_references(self):
        models = sc.references(self.sp, self.q)
        np.testing.assert_allclose(models[sc.MATCH][0][1], [0.25, 0.5, 0.25, 0, 0, 0])
        np.testing.assert_allclose(sc.prior.gap(models[sc.POOL]), 0)
        np.testing.assert_allclose(models[sc.AGE][0][1], [1 / 3] * 3)
        np.testing.assert_allclose(models[sc.MEAS][0][1], [0.25] * 4)

    def test_all_paired_requirements(self):
        obs = defaultdict(lambda: defaultdict(dict))
        for variant, study in (
            (sc.OLD, sc.HELD),
            (sc.NEW, sc.HELD),
            (sc.NEW, sc.OTHER),
        ):
            for k, m in enumerate(sc.METHODS):
                n = STEPS[-1] if m in (sc.NET, sc.BAL) else 0
                for f in sf.FOLDS:
                    for seed in SEEDS if n else (0,):
                        for metric in sc.ss.METHODS:
                            obs[variant, study, m, n, metric][f][seed] = np.full(
                                11,
                                1 if metric == "contrast_cosine" else 8 - k,
                                dtype=float,
                            )
        with patch.object(sc.ss, "REPS", 10):
            self.assertTrue(sc.summarize_age(obs)["older_decisions"].passes.all())
            for f, x in obs[sc.NEW, sc.OTHER, sc.BAL, STEPS[-1], "energy"].items():
                for v in x.values():
                    v[-1] = 60
            check = sc.summarize_age(obs)["older_decisions"]
            self.assertEqual(check.passes.tolist(), [True, False, False])
            obs[sc.NEW, sc.OTHER, sc.BAL, STEPS[-1], "energy"].pop("fold0")
            with self.assertRaises(ValueError):
                sc.summarize_age(obs)


if __name__ == "__main__":
    unittest.main()
