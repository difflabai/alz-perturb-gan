"""Independent checks on the published scores, without donor files or weights."""

import json
import unittest
from unittest.mock import patch

import assays
import consistency
import level_test as study
import levels
import numpy as np
import pandas as pd
import register
import screen as s
from sklearn.metrics import average_precision_score


def by_key(path):
    return s.read(path).set_index("key", verify_integrity=True)


class StudyChecks(unittest.TestCase):
    def test_agreement_boundaries(self):
        a = np.array([0.05, 0.2, 0.2, 0.051, np.nan])
        b = np.array([0.3, 0.05, 0.2, 0.06, 0.3])
        pair = np.array([0.3, 0.4, 0, 1e-6, 0.4])
        np.testing.assert_array_equal(
            study.agreement(a, b, pair), [False, False, False, True, False]
        )

    def test_missing_growth_and_warning(self):
        panel = pd.DataFrame({"high": [2] * 5, "low": [1] * 5}, index=list("ABCDE"))
        observed = pd.DataFrame(
            [
                ("A", 1, "clear"),
                ("A", 2, "clear"),
                ("B", 1, "warning"),
                ("B", 2, "clear"),
                ("C", 2, "clear"),
                ("D", 2, "warning"),
                ("E", 3, "clear"),
            ],
            columns=["key", "pert_dose", "growth"],
        )
        with patch.object(s, "read", return_value=observed):
            np.testing.assert_array_equal(
                study.growth(panel),
                ["clear", "warning", "unknown", "warning", "unknown"],
            )

    def test_reference_precision(self):
        truth = np.array([True, False, True, False])
        ranks = np.array([3, 1, 2, 4])
        weights = np.array([[1, 1, 1, 1], [3, 3, 2, 0], [0, 2, 0, 2]])
        ap = assays.precision(ranks, truth, weights)
        for w, score in zip(weights[:2], ap[:2], strict=True):
            self.assertAlmostEqual(
                score, average_precision_score(truth, -ranks, sample_weight=w)
            )
        self.assertTrue(np.isnan(ap[2]))
        self.assertTrue(
            np.isnan(assays.precision(ranks, ~np.ones(4, bool), weights)).all()
        )

    def test_cohorts_and_concentration_pairing(self):
        paired = by_key(levels.ROOT / "paired.csv")
        inventory = by_key(levels.ROOT / "high/inventory.csv")
        self.assertEqual(len(paired), levels.N)
        self.assertEqual(len(inventory), levels.LIBRARY)
        self.assertTrue(paired.inchikey.is_unique)
        self.assertTrue(paired.inchikey.equals(inventory.loc[paired.index, "inchikey"]))
        self.assertTrue(
            (
                (paired.low > 0)
                & (paired.low * 2 <= paired.high + 1e-10)
                & (paired.high <= paired.limit + 1e-10)
            ).all()
        )
        probes = {}
        for label in ("high", "low"):
            t = by_key(levels.ROOT / label / "ranks.csv").loc[paired.index]
            for col in (
                "particles_rank",
                "mean_rank",
                "small",
                "particles",
                "large",
                "positive_fits",
            ):
                np.testing.assert_array_equal(t[col], paired[label + "_" + col])
            probes[label] = t[["small", "particles", "large"]].gt(0)
        closer = probes["high"] & probes["low"]
        np.testing.assert_array_equal(paired.closer_both, closer.particles)
        np.testing.assert_array_equal(paired.all_steps, closer.all(axis=1))
        other = s.read(levels.ROOT / "external.csv")
        external = other[other.primary]
        self.assertEqual(external.cohort.nunique(), 2 if s.STUDY == "copd" else 1)
        passed, supported = (
            pd.Series(True, index=paired.index),
            pd.Series(True, index=paired.index),
        )
        for _, group in external.groupby("cohort"):
            x = group.set_index("key", verify_integrity=True)
            self.assertEqual(set(x.index), set(paired.index))
            x = x.loc[paired.index]
            same = (
                x.high_cosine.gt(0.05)
                & x.low_cosine.gt(0.05)
                & paired.pair_cosine.gt(0)
            )
            np.testing.assert_array_equal(x.agreement, same)
            passed &= same
            supported &= x.high_lower.gt(0) & x.low_lower.gt(0)
        np.testing.assert_array_equal(paired.rna_agreement, passed)
        np.testing.assert_array_equal(paired.external_lower_positive, supported)
        all_checks = (
            passed
            & supported
            & closer.all(axis=1)
            & paired.growth_check.eq("clear")
            & ~paired.identity_hold
        )
        np.testing.assert_array_equal(paired.all_checks, all_checks)
        receipt = json.loads((levels.ROOT / "decision.json").read_text())
        self.assertEqual(receipt["higher_closer"], probes["high"].particles.sum())
        self.assertEqual(receipt["lower_closer"], probes["low"].particles.sum())
        self.assertEqual(receipt["closer_both"], closer.particles.sum())
        self.assertEqual(receipt["all_steps"], closer.all(axis=1).sum())
        self.assertEqual(receipt["cleared"], all_checks.sum())
        self.assertEqual(receipt["rna_agreement"], passed.sum())
        self.assertFalse(receipt["promote"])

    def test_replay_screen(self):
        data = by_key(assays.ROOT / "assay.csv")
        self.assertEqual(len(data), s.N_TEST)
        self.assertEqual(data.peak_screen.sum(), s.N_PEAK)
        metrics = s.read(assays.ROOT / "methods.csv")
        lab = assays.measurements(s.rows()[1])
        np.testing.assert_array_equal(data.hit, lab.loc[data.index, "hit"])
        for entry in metrics.itertuples():
            panel = data if entry.pool == "screen" else data[data.peak_screen]
            ranked = by_key(s.HERE / entry.phase / "ranks.csv").loc[panel.index]
            order = {v: k for k, v in s.METHODS.items()}[entry.method] + "_rank"
            ids = ranked.nsmallest(entry.budget, order).index
            choices = json.loads(
                (s.HERE / entry.phase / (entry.pool + "_picks.json")).read_text()
            )
            self.assertEqual(list(ids), choices[entry.method])
            self.assertEqual(entry.n, len(panel))
            self.assertEqual(entry.hits, int(panel.loc[ids, "hit"].sum()))
            if panel.hit.any():
                self.assertAlmostEqual(
                    float(entry.average_precision),
                    average_precision_score(panel.hit, -ranked[order]),
                    places=8,
                )
            else:
                self.assertEqual(entry.average_precision, "")
        first = set(data.nsmallest(5, "predicted_particles_rank").index)
        measured = set(data.nsmallest(5, "measured_particles_rank").index)
        self.assertFalse(first & measured)
        self.assertFalse(data.loc[sorted(first), "hit"].any())

    def test_same_fit_at_both_levels(self):
        a = pd.DataFrame(
            {
                "key": ["test", "test"],
                "fold": [0, 0],
                "seed": [1, 2],
                "particles": [1, -1],
                "small": [1, 1],
                "large": [0, 1],
            }
        )
        b = a.assign(particles=[-1, 1]).iloc[::-1]
        result = consistency.pair_counts(a, b).loc["test"]
        self.assertEqual(result.particles_fits, 0)
        self.assertEqual(result.small_fits, 2)
        self.assertEqual(result.large_fits, 1)
        with self.assertRaises(ValueError):
            consistency.pair_counts(a, b.iloc[1:])
        consistency.analyze(True)

    def test_rounds(self):
        register.register(True)
        with self.assertRaises(ValueError):
            register.publish(
                "bad", "", "", "", "", {}, pd.Series([None], index=["drug"]), {}, True
            )


if __name__ == "__main__":
    unittest.main()
