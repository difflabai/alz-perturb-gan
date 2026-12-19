"""Synthetic records and consistency tests, with no study workbook required."""

import itertools
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evaluate import budgets, captured, differences, draws, measure
from fit import ARCHIVE_RELEASE, VERSION, checkpoint, smooth, training_release
from freeze import simple
from participants import Study, standardize


class TestStudy(unittest.TestCase):
    def test_current_training_and_verified_releases(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            self.assertEqual(training_release(p, True), VERSION)
            self.assertEqual(VERSION, "0.19.0")
            for version in [ARCHIVE_RELEASE, "0.18.1", VERSION]:
                (p / "forecasts.json").write_text(json.dumps([{"release": version}]))
                self.assertEqual(training_release(p, False), version)
            for versions in [[], ["0.15.0"], [ARCHIVE_RELEASE, VERSION]]:
                (p / "forecasts.json").write_text(
                    json.dumps([{"release": v} for v in versions])
                )
                with self.assertRaises(ValueError):
                    training_release(p, False)

    def setUp(self):
        self.study = Study(
            "copd",
            np.array([[i % 2, i + 2, 2.0] for i in range(12)]),
            np.array([0, 0, 1, 1] * 3),
            np.array(list("abcdefghijkl")),
            np.arange(12),
            np.array(["A"] * 8 + ["B"] * 4),
            {"main": [0, 1, 2]},
            np.arange(12) % 2,
        ).validate()

    def test_unknowns_stay_within_train(self):
        a, b = standardize(
            np.array([[1.0, 3], [np.nan, 3], [5, 3]]),
            np.array([[1.0e9, 3], [np.nan, 4]]),
        )
        np.testing.assert_allclose(a[:, 0], [-np.sqrt(1.5), 0, np.sqrt(1.5)])
        np.testing.assert_array_equal(b[1], [0, 1])
        with self.assertRaises(ValueError):
            standardize(np.full((2, 2), np.nan), np.zeros((1, 2)))

    def test_test_labels_have_no_influence(self):
        orig = self.study.inputs("B", "full")
        y = self.study.outcome.copy()
        y[-4:] = 1 - y[-4:]
        new = replace(self.study, outcome=y).inputs("B", "full")
        self.assertEqual(orig.training_keys, new.training_keys)
        np.testing.assert_array_equal(orig.joint()[0], new.joint()[0])
        self.assertFalse(hasattr(orig, "held_y"))
        for name, v in simple(orig, "copd").items():
            np.testing.assert_array_equal(v, simple(new, "copd")[name])

    def test_blocks_cannot_cross(self):
        with self.assertRaises(ValueError):
            replace(self.study, block=np.arange(12) % 4).validate()
        with self.assertRaises(ValueError):
            self.study.inputs("C", "full")

    def test_kernel_numerical(self):
        x = np.array([[-1.0], [1.0]])
        np.testing.assert_allclose(
            smooth(x, np.array([0.0, 1.0]), np.array([[0.0], [1000.0]])), [0.5, 1]
        )

    def test_checkpoint(self):
        class Mock:
            G = torch.nn.Linear(2, 3)
            D = torch.nn.Linear(3, 1)
            prior = torch.nn.Linear(2, 2)

        with tempfile.TemporaryDirectory() as folder:
            saved = Mock.G.weight.detach().clone()
            checkpoint(Mock, Path(folder), 300, "matched", True)
            with torch.no_grad():
                Mock.G.weight.zero_()
            checkpoint(Mock, Path(folder), 300, "matched", False)
            torch.testing.assert_close(saved, Mock.G.weight)
            with self.assertRaises(ValueError):
                checkpoint(Mock, Path(folder), 300, "stale", False)


class TestReview(unittest.TestCase):
    def test_multiplicity_and_ties(self):
        y = np.array([1, 0, 1, 0])
        key = np.array(["z", "a", "b", "c"])
        p = np.array([0.9, 0.9, 0.9, 0.4])
        w = np.array([[1, 1, 1, 1], [2, 1, 0, 1], [0, 2, 0, 2]])
        slots = np.array([2, 2, 3])
        hit, credit, lo, hi = captured(y, p, key, w, slots)
        np.testing.assert_array_equal(hit, [1, 1, 0])
        np.testing.assert_allclose(credit, [4 / 3, 4 / 3, 0])
        np.testing.assert_array_equal(lo, [1, 1, 0])
        np.testing.assert_array_equal(hi, [2, 2, 0])

    def test_agreement_with_enumeration(self):
        rng = np.random.default_rng(906)
        for _ in range(50):
            y = rng.integers(0, 2, 5)
            p = rng.choice([0.2, 0.6, 0.8], 5)
            key = np.arange(5)
            w = rng.integers(0, 3, size=(1, 5))
            slots = rng.integers(0, w.sum() + 1, 1)
            ix = np.repeat(key, w[0])
            candidates = list(itertools.combinations(ix, slots[0]))
            best = max(sum(p[list(c)]) for c in candidates)
            hits = [
                sum(y[list(c)]) for c in candidates if np.isclose(sum(p[list(c)]), best)
            ]
            _, credit, lo, hi = captured(y, p, key, w, slots)
            np.testing.assert_allclose(
                [credit[0], lo[0], hi[0]], [np.mean(hits), min(hits), max(hits)]
            )

    def test_cluster_resampling(self):
        block = np.array([0, 1, 1, 2, 2, 3, 4, 4, 4])
        arm = np.array([0] * 6 + [1] * 3)
        w = draws(block, arm, np.random.default_rng(1), 20)
        np.testing.assert_array_equal(w[:, 1], w[:, 2])
        np.testing.assert_array_equal(w[:, 3], w[:, 4])
        np.testing.assert_array_equal(w[:, 6:], np.ones((21, 3)))
        with self.assertRaises(ValueError):
            draws(block, np.arange(9) % 2, np.random.default_rng(1), 20)

    def test_fixed_calls(self):
        arm = np.arange(11) % 2
        w = draws(np.arange(11), arm, np.random.default_rng(25), 50)
        budget = budgets(w, arm, True)
        for _, slots in budget:
            np.testing.assert_array_equal(slots, np.full(51, 2))
        y = arm.copy()
        key = np.arange(11)
        p = 0.1 + 0.8 * y
        fixed = measure(y, p, key, arm, w, True)
        mixed = measure(y, p, key, arm, w, False)
        flat = measure(y, np.full(11, 0.5), key, arm, w, False)
        np.testing.assert_allclose(fixed.expected, fixed.lottery)
        np.testing.assert_allclose(flat.expected, flat.lottery)
        self.assertEqual(mixed.summary()["within_fold_auc"], 1)
        self.assertEqual(flat.summary()["within_fold_auc"], 0.5)
        self.assertTrue(np.isnan(fixed.summary()["within_fold_auc"]))
        self.assertEqual(mixed.summary()["reached"], 4)
        self.assertTrue(differences(flat, mixed)["brier_gain"] > 0)
        self.assertEqual(mixed.plus(flat).summary()["calls"], 8)

    def test_perfect_tie_logloss(self):
        y = np.array([0, 1])
        res = measure(
            y, np.full(2, 0.5), np.arange(2), np.zeros(2), np.ones((2, 2), int), False
        ).summary()
        self.assertAlmostEqual(res["log_loss"], np.log(2))
        self.assertEqual(res["brier"], 0.25)
        self.assertEqual(res["reached_tie_average"], 0.5)
        self.assertEqual(res["calls"], 1)
