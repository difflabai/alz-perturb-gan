"""Regression tests for eligibility, paired warnings and the two frozen rankings."""

import unittest

import numpy as np
import pandas as pd

from extract_counts import summarize
from image_common import HERE, MODEL, SHIFT, STUDY, load_panel, read
from judge import ap, assess, outcome, panel
from match_levels import align, literal, run
from rank_images import picks, verify
from rank_images import run as replay


class TestImages(unittest.TestCase):
    def test_warning_and_missing(self):
        frame = pd.DataFrame(
            {
                "key": ["a"] * 4 + ["b"] * 5 + ["c"],
                "step": 1,
                "level": 10.0,
                "ratio": [0.2, 0.7, 0.85, 0.9, 0.75, 0.75, 0.75, 0.9, 1.0, 0.0],
                "pos_ratio": 0.8,
                "batch": 1,
            }
        )
        q = summarize(frame)
        self.assertEqual(q.warning.tolist(), [0, 1, -1])
        self.assertEqual(q.adjusted.tolist(), [0, 0, -1])
        np.testing.assert_array_equal(
            outcome([1, 1, 1, 0, -1], [1, 0, -1, -1, -1]), [1, 0, -1, 0, -1]
        )

    def test_require_two_real_measurements(self):
        self.assertTrue(literal(0.123457, 10 / 81))
        self.assertTrue(literal(0.0411523, 10 / 243))
        self.assertFalse(literal(0.1, 10 / 81))
        t = pd.DataFrame(
            {
                "key": ["a", "a"],
                "nominal": [False, False],
                "distance": [1.1, 1.1],
                "rna": [0.1, 0.1],
                "image": [0.1, 0.3],
                "earlier_check": ["unknown", "unknown"],
                "plates": [2, 2],
                "repeat": [1, 1],
                "warning": [0, 0],
            }
        )
        self.assertEqual(align(t).iloc[0].close_pair, 0)
        t.loc[1, "rna"] = 0.3
        self.assertEqual(align(t).iloc[0].close_no_prior, 1)

    def test_roster_and_ties(self):
        q = load_panel()
        self.assertEqual(len(q), 757)
        self.assertEqual(q.groupby("family").fold.nunique().max(), 1)
        self.assertEqual(q[q.role.eq("listed")].family.nunique(), 272)
        np.testing.assert_array_equal(picks(np.zeros(23)), np.arange(10))
        self.assertAlmostEqual(ap([0, 0, 0, 0], [1, 0, 1, 0]), 0.5)
        self.assertAlmostEqual(ap([10, 9, 8], [1, 0, 1]), 5 / 6)
        labels = read(HERE / "inputs_100.csv.gz")
        self.assertTrue(
            labels.loc[labels.fold.eq(-1), ["target", "low"]].isna().all().all()
        )

    def test_observed(self):
        for role in ["listed", "development"]:
            w = read(HERE / (role + "_wells.csv.gz"))
            self.assertTrue(np.allclose(w.cells / w.background, w.ratio))
            self.assertFalse(w.duplicated(["plate", "well"]).any())
            self.assertTrue((w.step == w.position).all())
            pd.testing.assert_frame_equal(
                summarize(w),
                read(HERE / (role + ".csv")),
                check_exact=True,
                check_dtype=False,
            )
        q = read(HERE / "blanks.csv")
        self.assertEqual(q[q.warning.eq(1)].row.unique().tolist(), ["A"])
        self.assertEqual(q.strong.sum(), 0)
        m = read(HERE / "methods.csv")
        raw = m[m.scope.eq("all")].set_index("method")
        self.assertEqual(raw.loc[MODEL, "warning"], 9)
        self.assertEqual(raw.loc[MODEL + " repeat", "warning"], 10)
        self.assertEqual(raw.loc["Combined", "strong"], 10)
        a = read(HERE / "picks.csv")
        for _, scope in a.groupby("scope"):
            self.assertTrue(scope.groupby("method").key.nunique().eq(10).all())
            for suffix in ("", " repeat"):
                for left, right in [
                    (SHIFT, "Unchanged examples"),
                    (MODEL, MODEL + " Measured substitute"),
                ]:
                    self.assertEqual(
                        set(scope.key[scope.method.eq(left + suffix)]),
                        set(scope.key[scope.method.eq(right + suffix)]),
                    )

    def test_replay(self):
        verify()
        replay(True)
        assess(panel(True), True)
        run(True)
        fresh = read(HERE / "new_pairs.csv")
        self.assertEqual(fresh.key.nunique(), {"copd": 10, "osteo": 4, "alz": 0}[STUDY])
        self.assertFalse(fresh.first_above.any())
        self.assertTrue(fresh.warning.eq(0).all())
        self.assertTrue(fresh.earlier_check.eq("unknown").all())
        self.assertFalse(read(HERE / "drugs.csv").close_hits.any())


if __name__ == "__main__":
    unittest.main()
