"""Verify control selection, randomness and the link between the frozen picks and outcomes."""

import itertools
import unittest

import numpy as np
import pandas as pd

from evaluate import matched_null, paired_test
from readout import relative
from registry import HERE


class CheckNeuronScreen(unittest.TestCase):
    def test_plate_and_qc(self):
        frame = pd.DataFrame(
            {
                "batch": ["A", "A", "A", "A", "A", "A"] * 6,
                "drug": ["DMSO", "DMSO", "DMSO", "drug", "drug", "drug"] * 6,
                "cpm": [100, 100, 175, 149, 150, 176] * 6,
                "published": [1.0, 2.0, np.nan, 3.0, 4.0, 5.0] * 6,
            }
        )
        frame.batch = np.repeat(list("abcdef"), 6)
        folds, hits = relative(frame)
        self.assertEqual(hits.iloc[3:6].to_list(), [False, True, True])
        self.assertEqual(folds.iloc[4], 1.5)
        _, all_hits = relative(frame, True)
        self.assertEqual(all_hits.iloc[3:6].to_list(), [False, False, True])

    def test_exact_tail(self):
        frame = pd.DataFrame(
            {"batch": list("aaabbbb"), "signal": [1, 0, 0, 1, 1, 0, 0]}
        )
        choices = frame.iloc[[0, 3, 5]]
        e, tail = matched_null(frame, choices)
        brute = [
            x + y + z
            for x in frame.signal[:3]
            for y, z in itertools.combinations(frame.signal[3:], 2)
        ]
        self.assertAlmostEqual(e, np.mean(brute))
        self.assertAlmostEqual(tail, np.mean(np.array(brute) >= 2))

    def test_paired(self):
        a = pd.DataFrame(
            {"code": ["a", "b", "c"], "signal": [True, True, True], "rank": [3, 1, 2]}
        )
        b = pd.DataFrame(
            {"code": ["b", "d", "e"], "signal": [True, False, False], "rank": [1, 3, 2]}
        )
        result = paired_test(a, b)
        self.assertEqual(result["common"], 1)
        self.assertAlmostEqual(result["p"], 0.25)
        self.assertAlmostEqual(paired_test(a, a)["p"], 1)

    def test_frozen_choices(self):
        original = pd.read_csv(HERE / "picks.csv")
        scored = pd.read_csv(HERE / "scored_picks.csv")
        pd.testing.assert_frame_equal(original, scored[original.columns], rtol=1e-6)
        self.assertEqual(len(scored), 160)
        registry = pd.read_csv(HERE / "registry.csv")
        excluded = registry.loc[registry.status != "eligible", "code"]
        self.assertFalse(scored.loc[scored.primary, "code"].isin(excluded).any())
        self.assertTrue(
            (scored[["target", "total", "fold", "signal"]].notna()).all().all()
        )


if __name__ == "__main__":
    unittest.main()
