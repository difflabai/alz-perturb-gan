"""Check separation, numerical controls, product rules and the registered decisions."""

import json
import unittest

import numpy as np
import pandas as pd
import torch

from market import active, match
from measurements import HERE, freeze_path, load_panel, opposition
from predictors import GENERATED, MEASURED, families, predict
from release import DIM, SEEDS, Conditional, PassLabels, network, recipe, spec
from review import flag, growth, pair_at_peak
from search import PRIMARY, REPEAT, K, top, verify_refits


class Rules(unittest.TestCase):
    def test_products(self):
        names = {"DONEPEZIL": "X", "CLINDAMYCIN": "Y"}
        self.assertEqual(
            match("Donepezil hydrochloride", names), ("DONEPEZIL", "parent label")
        )
        for s in [
            "Donepezil analogue",
            "Clindamycin (Phosphate)",
            "CLINDAMYCIN PALMITATE",
            "clindamycin (2-palmitate hydrochloride)",
        ]:
            self.assertEqual(match(s, names), ("", ""))
        self.assertFalse(active({"marketing_start_date": "20261216"}))
        self.assertFalse(
            active(
                {"marketing_start_date": "20181201", "marketing_end_date": "20261215"}
            )
        )
        self.assertTrue(active({"marketing_start_date": "20181201"}))

    def test_family_folds(self):
        u = load_panel()
        fold = families(u)
        self.assertTrue(
            (u.assign(fold=fold).groupby("family").fold.nunique() == 1).all()
        )
        self.assertTrue((fold[u.listing.ne("") | u.stage.eq("APPROVAL")] == -1).all())
        for i in range(5):
            self.assertGreaterEqual((fold == i).sum(), K)
        a = np.flatnonzero(fold == 0)
        with self.assertRaisesRegex(ValueError, "Family leakage"):
            predict(u, None, None, a, a[:1])

    def test_strict_threshold_and_missing(self):
        np.testing.assert_array_equal(
            flag(pd.Series([0.06, 0.060001, np.nan]), 0.06), ["fail", "pass", "unknown"]
        )
        axis = np.array([1.0, 2.0, np.nan, 3.0])
        y = np.array(
            [[5.0, 4.0, -4.0, 3.0], [3.0, 3.0, 2.0, 3.0], [1.0, np.nan, 0.0, 2.0]]
        )
        np.testing.assert_allclose(
            opposition(y, axis), [1.0, np.nan, np.nan], atol=1e-14
        )
        np.testing.assert_array_equal(top(np.ones(11)), np.arange(10))
        with self.assertRaises(ValueError):
            top(np.r_[np.ones(10), np.nan])

    def test_dose_selection_uses_concentration_only(self):
        test = pd.DataFrame(
            {
                "key": ["A"] * 5 + ["B", "C"],
                "pert_dose": [10.0, 5.0, 4.0, 2.0, 1.0, 2.0, 1.0],
                "score": [0.1, 0.09, 0.25, 0.01, 0.22, 0.08, 0.17],
                "unbound": [6.0] * 5 + [2.0, np.nan],
                "growth": [
                    "clear",
                    "clear",
                    "clear",
                    "warning",
                    "clear",
                    "clear",
                    "unknown",
                ],
                "anchor": 1.0,
                "panel": 0.9,
                "A549": 0.9,
                "lines": 156,
            }
        )
        pairs = pair_at_peak(test, 0.05).set_index("key")
        self.assertEqual(list(pairs.index), ["A", "B"])
        self.assertEqual(pairs.loc["A", "low_pert_dose"], 2.0)
        self.assertEqual(pairs.loc["A", "pair"], "fail")
        self.assertEqual(pairs.loc["B", "pair"], "unknown")
        self.assertEqual(pairs.loc["B", "pair_growth"], "unknown")

    def test_growth_controls(self):
        t = pd.DataFrame(
            {
                "key": ["A", "A", "B"],
                "anchor": [0.5, 2.0, 1.0],
                "lines": [105] * 3,
                "panel": [0.85, 0.9, 0.79],
                "A549": [0.79, 1.0, 1.0],
                "identity": "full",
                "screen": "PRISM secondary",
            }
        )
        levels = pd.DataFrame({"key": ["A", "B", "C"], "pert_dose": [1.0, 1.0, 1.0]})
        self.assertEqual(
            growth(t, levels, True).growth.tolist(), ["warning", "warning", "unknown"]
        )
        self.assertEqual(
            growth(t, levels, False).growth.tolist(), ["clear", "warning", "unknown"]
        )

    def test_prior_order_and_class_labels(self):
        from particlegan import init

        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            for seed in SEEDS:
                torch.random.default_generator.manual_seed(seed)
                setup = recipe()
                g, d = Conditional(16, DIM), Conditional(DIM, 1)
                tr = network(seed, g, d, setup, labelled=True)
                self.assertIsInstance(tr.penalty, PassLabels)
                torch.random.default_generator.manual_seed(seed)
                rule, sigma = recipe()
                ref, critic = Conditional(16, DIM), Conditional(DIM, 1)
                init.deterministic_orthogonal_(ref, seed=seed)
                init.deterministic_orthogonal_(critic, seed=seed + 1)
                expected = rule.make_prior(sigma=sigma)
                torch.testing.assert_close(
                    tr.prior.base.z, expected.base.z, atol=0, rtol=0
                )
                for k in (0, 1):
                    d.select(k)
                    self.assertTrue(
                        torch.equal(d.labels(torch.zeros(3, DIM)), torch.full((3,), k))
                    )
        self.assertEqual(spec()["recipe"], "unified_v17")
        self.assertEqual(
            tuple(zip(GENERATED, MEASURED, strict=True)), ((6, 5), (8, 7), (15, 14))
        )


@unittest.skipUnless((HERE / "freeze.json").exists(), "before freeze")
class Stored(unittest.TestCase):
    def test_refits_and_picks(self):
        from evaluate import verify

        verify_refits()
        record, ranks, picks = verify()
        keys = set(ranks.key[ranks.role == "listed"])
        self.assertIn(PRIMARY, picks)
        self.assertIn(REPEAT, picks)
        self.assertTrue(
            all(len(set(v)) == K and set(v) <= keys for v in picks.values())
        )
        inputs = pd.read_csv(HERE / "inputs.csv", float_precision="round_trip")
        self.assertEqual(
            max(0.05, inputs.development.dropna().quantile(0.9)), record["cutoff"]
        )
        self.assertFalse(
            set(inputs.loc[inputs.development.notna(), "key"]) & set(ranks.key)
        )

    @unittest.skipUnless((HERE / "results.json").exists(), "before scoring")
    def test_reporting_matches_observations(self):
        scores = pd.read_csv(HERE / "performance.csv", index_col="method")
        obs = pd.read_csv(freeze_path() / "outcomes.csv", index_col="id")
        picks = json.loads((freeze_path() / "picks.json").read_text())
        self.assertEqual(set(picks), set(scores.index))
        for k, v in picks.items():
            self.assertEqual(
                (obs.loc[v, "outcome"] == "pass").sum(), scores.loc[k, "hits"]
            )


if __name__ == "__main__":
    unittest.main()
