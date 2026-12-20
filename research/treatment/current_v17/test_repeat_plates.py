"""Regression checks for pairing, fixed thresholds, uncertainty and model outputs."""

import json
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import repeat_checks as review
import repeat_measures as fm
import repeat_open as op
import repeat_roster as rr
import repeat_test as bench


class Design(unittest.TestCase):
    def test_selection_uses_no_scores(self):
        t = pd.DataFrame(
            {
                "key": list("AAAABBC"),
                "pert_dose": [0.1, 0.4, 1.0, 10.0, 2.0, 1.0, 1.0],
                "plates": [3, 2, 1, 5, 1, 2, 2],
                "peak": [1.0, 1.0, 1.0, 1.0, np.nan, np.nan, 2.0],
                "set": ["test"] * 6 + ["development"],
            }
        )
        a = rr.selections(t).set_index("key")
        self.assertEqual(list(a.index), ["A", "B"])
        self.assertEqual(a.loc["A", "main"], 10)
        self.assertEqual(a.loc["A", "high"], 1)
        self.assertEqual(a.loc["A", "low"], 0.4)
        self.assertEqual(a.loc["B", "main"], 1)
        self.assertTrue(a.loc["B", ["low", "high"]].isna().all())
        pd.testing.assert_frame_equal(
            a, rr.selections(t.assign(score=-1e6, rank=1)).set_index("key")
        )

    def test_missing_drug_is_never_paired_by_position(self):
        z = pd.DataFrame(
            {
                "key": list("BABA"),
                "side": ["high", "low", "low", "high"],
                "direct": [10, 2, 4, 1],
                "projected": [2, 6, 0, 4],
                "generated": [7, 5, 3, 2],
                "blend": [6, 7, 8, 9],
            }
        ).sort_values(["key", "side"])
        ref = pd.DataFrame({"key": ["A", "B"]})
        p = bench.join_pairs(z, ref)
        np.testing.assert_array_equal(p.cell_direct, [1, 4])
        np.testing.assert_array_equal(p.cell_generated, [2, 3])
        with self.assertRaises((ValueError, AssertionError)):
            bench.join_pairs(z.iloc[:-1], ref)
        with self.assertRaises(ValueError):
            bench.join_pairs(pd.concat([z, z]), ref)

    def test_match_plate_identity_across_amounts(self):
        x = pd.DataFrame(
            {
                "key": ["A", "A", "B", "B"],
                "pert_dose": [1, 0.5, 1, 0.5],
                "high": [1, 0, 1, 0],
                "low": [0, 1, 0, 1],
            }
        )
        v = x[rr.LEVEL].loc[[0, 0, 1, 1, 2, 2, 3, 3]].copy()
        v["rna_plate"] = list("ABCBABCA")
        v["order"] = [1, 2] * 4
        t = pd.DataFrame(
            {
                "key": ["A", "B"],
                "replicated": True,
                "first_direct": [0.05, 0.08],
                "later_direct": [0.12, 0.04],
                "high_profile_support": 1,
                "low_profile_support": 1,
            }
        )
        y = review.independent(x, v, t, SimpleNamespace(direct=0.05))
        self.assertEqual(y.shared_plate.tolist(), [False, True])
        self.assertEqual(y.fresh_plates_at_both.tolist(), [True, False])
        self.assertEqual(y.first_pass.tolist(), [False, True])
        self.assertEqual(y.later_pass.tolist(), [True, False])

    def test_repeat_is_strict_and_needs_every_plate(self):
        v = pd.DataFrame(
            {
                "plates": [2, 1, 2, 2],
                "direct": [0.08] * 4,
                "min_direct": [0.05, 0.07, 0.051, 0.06],
                "min_adjusted_direct": [0.051, 0.07, np.nan, 0.06],
            }
        )
        y = op.compare(v, {"direct": 0.05}, ["direct"])
        self.assertEqual(y.direct_repeat.tolist(), [False, False, True, True])
        self.assertEqual(y.direct_adjusted.tolist(), [True, False, False, True])

    def test_equal_well_and_plate_weight(self):
        u = pd.DataFrame({"a": list("XXXYY"), "w": ["a", "a", "b", "a", "a"]})
        obs = np.array([[2], [2], [4], [9], [9]])
        w, x = fm.group(u, obs, ["a", "w"])
        plates, q = fm.group(w, x, ["a"])
        self.assertEqual(plates.a.tolist(), ["X", "Y"])
        np.testing.assert_array_equal(q[:, 0], [3, 9])
        self.assertEqual(q.mean(), 6)

    def test_sign_overlap_and_zero(self):
        rng = np.random.default_rng(41)
        axes = rng.normal(size=178)
        frame = pd.DataFrame(
            {
                "direct": axes,
                "projected": axes,
                "generated": -axes,
                "legacy": axes,
                "separate": axes,
                "air_direct": axes,
                "air_projected": axes,
                "air_generated": -axes,
            }
        )
        arr = fm.scores(np.array([axes[::-1], -axes[::-1]]), frame.index[::-1], frame)
        np.testing.assert_allclose(arr.direct, [-1, 1], atol=1e-12)
        np.testing.assert_allclose(arr.generated, [1, -1], atol=1e-12)
        np.testing.assert_allclose(arr.blend, 0, atol=1e-12)
        with self.assertRaises(ValueError):
            fm.unit(np.ones((2, 178)))
        with self.assertRaises(ValueError):
            fm.scores(np.array([axes[:50]]), frame.index[:50], frame)


class Resampling(unittest.TestCase):
    def test_repeat_blocks_and_tied_midrank(self):
        t = np.array([2.0, 1.0, 1.0, -3.0, 4.0])
        v = np.array([6.0, 7.0, 3.0, -1.0, 4.0])
        w = np.vstack(list(bench.resample(["A", "A", "B", "C", "C"], 64)))
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        np.testing.assert_array_equal(w[:, 3], w[:, 4])
        np.testing.assert_array_equal(w[:, [0, 2, 3]].sum(1), 3)
        a = bench.rank_matrix(t, w)
        b = bench.rank_matrix(v, w)
        ids = np.arange(len(v))
        for weights, s in zip(w, np.sum(a * b * w, axis=1), strict=True):
            sel = ids.repeat(weights)
            if min(np.ptp(t[sel]), np.ptp(v[sel])) > 0:
                self.assertAlmostEqual(s, spearmanr(t[sel], v[sel]).statistic)
            else:
                self.assertTrue(np.isnan(s))
        order = np.argsort(-t, kind="stable")
        p = bench.selected(order, w, 2)
        for h, x in zip(w, p, strict=True):
            np.testing.assert_array_equal(
                x, np.bincount(ids.repeat(h[order])[:2], minlength=len(t))
            )

    def test_metrics_match_explicit_and_invalid_input(self):
        t = pd.DataFrame(
            {
                "key": list("abcdef"),
                "block": list("aabbcd"),
                "x": [2, 2, 6, 0, -1, 4],
                "y": [1, 0, 5, 3, 2, 2],
            }
        )

        def test(v):
            return bench.metrics(
                v, {"direct": "x", "copy": "x"}, {"direct": "y"}, {"direct": 2}, n=36
            )

        u = test(t)
        np.testing.assert_allclose(u.rho, spearmanr(t.x, t.y).statistic)
        self.assertTrue(u.delta_rho_lo.eq(0).all())
        self.assertTrue((u.hits == 2).all() and (u.tenth_hits == 1).all())
        for bad in (t.iloc[::-1], t.assign(key="A"), t.assign(y=np.nan)):
            with self.assertRaises(ValueError):
                test(bad)


class Evidence(unittest.TestCase):
    def test_boundaries_and_lock(self):
        fm.frozen()
        saved = json.loads((rr.OUT / "audit.json").read_text())
        self.assertEqual(saved["plan"], rr.PLAN)
        table = {
            str(f.relative_to(rr.OUT)): fm.cd.stamp(f)
            for f in rr.OUT.iterdir()
            if f.name != "audit.json" and f.is_file()
        }
        self.assertEqual(saved["scores"], table)
        ids = bench.load("allocation")
        self.assertTrue(ids.groupby("key").set.nunique().eq(1).all())
        self.assertTrue(ids.loc[ids.main == 1].key.is_unique)
        first = bench.load("first")
        self.assertEqual(set(first.key), set(ids.key[ids.set == "test"]))
        self.assertFalse(first.duplicated(rr.LEVEL).any())
        self.assertTrue(first.order.eq(1).all())
        self.assertTrue(set(first.key).isdisjoint(set(bench.load("development").key)))
        self.assertTrue(first.loc[first.main == 1, "plates"].ge(2).all())
        self.assertTrue(first.loc[first.main == 1, rr.DOSE].le(10).all())
        pairs = bench.load("exposure")
        self.assertTrue((pairs.low_pert_dose * 2 <= pairs.high_pert_dose).all())
        self.assertTrue((pairs.high_pert_dose <= pairs.peak).all())
        np.testing.assert_array_equal(pairs.follow, pairs.vehicle & pairs.growth_clear)
        self.assertFalse(
            (
                pairs.follow
                & (~pairs.replicated | ~pairs.two_anchors | pairs.growth_warning)
            ).any()
        )

    def test_inference_outputs(self):
        import repeat_cell as rc

        z = rc.vectors()
        calls = bench.load("calls")
        self.assertEqual(len(calls), 4 * (len(z) + 1))
        self.assertTrue(calls.prompt_hash.is_unique)
        self.assertTrue(calls.groupby("tag").size().eq(4).all())
        self.assertTrue(
            np.isfinite(z.values).all() and z.index.is_unique and z.columns.is_unique
        )
        self.assertLessEqual(np.abs(z.values).max(), 2)
        self.assertTrue(calls.direct_cosine.dropna().gt(0.99).all())
        exact = rr.read(rr.OUT / "pairs.csv").dropna()
        self.assertEqual(z.index.tolist(), exact.tag.tolist())
        self.assertTrue(exact.groupby("key").side.nunique().eq(2).all())


if __name__ == "__main__":
    unittest.main()
