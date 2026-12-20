"""Independent sign, sampling, pairing and source-integrity checks."""

import json
import unittest

import numpy as np
import pandas as pd

import treated_score as s


class PanelTest(unittest.TestCase):
    def test_nested_common_genes(self):
        idx = pd.Index(list("FEDCBA"))
        old = pd.Index(list("AEQ"))
        p = s.panels(idx, old, 2, 4)
        self.assertEqual(list(idx[p["panel"]]), ["E", "A"])
        self.assertEqual(list(idx[p["additional"]]), ["F", "D", "C", "B"])
        np.testing.assert_array_equal(p["panel"] ^ p["additional"], p["all"])
        for a, b in [(idx, old.append(old)), (idx.append(idx), old), (idx[:4], old)]:
            with self.assertRaises(ValueError):
                s.panels(a, b, 2, 4)
        with self.assertRaises(ValueError):
            s.panels(idx, old)

    def test_exact_signal_and_null_after_recentring(self):
        a = np.array([-1.0, 0.0, 1.0])
        ref = np.column_stack([a, -a, [1, -2, 1]])
        np.testing.assert_allclose(
            s.opposite(800 - 5 * a, ref + 60), [1, -1, 0], atol=1e-11
        )
        with self.assertRaises(ValueError):
            s.opposite(np.ones(3), ref)
        with self.assertRaises(ValueError):
            s.opposite(a, np.ones((3, 3)))

    def test_equal_size_sampling_replays_including_partial_batch(self):
        g = np.random.default_rng(44)
        y, axis = g.normal(size=42), g.normal(size=(42, 3))
        draw = np.random.default_rng(s.SEED)
        pick = [draw.choice(42, 17, replace=False) for _ in range(54)]
        expected = [s.opposite(y[j], axis[j]) for j in pick]
        np.testing.assert_allclose(s.equal_size(y, axis, 17, 54), expected, atol=1e-13)

    def test_paired_statistic_matches_direct_draws(self):
        g = np.random.default_rng(3)
        y, axis = g.normal(size=(4, 40)), g.normal(size=(40, 3))
        w = np.array([0.5, 0.5, -0.5, -0.5])
        leaves = np.array(
            [
                [0, 1, -0.5, -0.5],
                [1, 0, -0.5, -0.5],
                [0.5, 0.5, 0, -1],
                [0.5, 0.5, -1, 0],
            ]
        )
        boot = np.vstack([w, leaves, 2 * w])
        perm = np.vstack([w, -w, leaves])
        genes = pd.Index(["g" + str(i) for i in range(len(axis))])
        tbl, sampled = s.estimate(y, axis, genes, (w, leaves, boot, perm))
        np.testing.assert_allclose(tbl.score, s.opposite(w @ y, axis), atol=1e-11)
        np.testing.assert_allclose(tbl.leave_min, s.opposite(leaves @ y, axis).min(0))
        np.testing.assert_allclose(sampled, s.opposite(boot @ y, axis), atol=1e-11)
        np.testing.assert_allclose(tbl.high, np.quantile(sampled, 0.975, axis=0))
        self.assertTrue(tbl.p.between(3 / 7, 1).all())
        for i, r in tbl.iterrows():
            center = (w @ y) - np.mean(w @ y)
            j = np.abs(center * (axis[:, i] - axis[:, i].mean())).argmax()
            self.assertEqual(r.largest, genes[j])
            keep = genes != r.largest
            self.assertAlmostEqual(
                r.without_largest, -np.corrcoef(w @ y[:, keep], axis[keep, i])[0, 1]
            )

    def test_changing_original_measurements_is_detected(self):
        x = pd.DataFrame(
            np.arange(1200).reshape(2, 600), columns=["g" + str(i) for i in range(600)]
        )
        w = np.array([1.0, -1.0])
        old = pd.DataFrame({"gene": x.columns[::-1], "delta": -600.0})
        s.verify_effect(x, w, old)
        with self.assertRaises(AssertionError):
            s.verify_effect(x, w, old.assign(delta=600.0))

    def test_registered_endpoints_and_complete_pairs(self):
        axis, orig = s.axes()
        self.assertEqual(list(axis), list(s.SOURCES))
        self.assertEqual(len(orig), 978)
        q = s.read(s.FOLDER / "response.csv")
        z = s.read(s.FOLDER / "paired.csv")
        key = ["key", "subset", "scale"]
        for _, x in q.groupby(key):
            self.assertEqual(len(x), 9)
            t = x.pivot(index="panel", columns="source", values="score")
            counts = x.pivot(index="panel", columns="source", values="genes")
            np.testing.assert_array_equal(
                counts.loc["all"], counts.loc["panel"] + counts.loc["additional"]
            )
            self.assertTrue(np.isfinite(t).all().all())
            self.assertTrue(x.score.abs().le(1).all())
            mask = np.logical_and.reduce([z[c] == x[c].iat[0] for c in key])
            self.assertEqual(mask.sum(), 5)
            for r in z[mask].itertuples():
                self.assertAlmostEqual(
                    r.gain, t.at["all", r.source] - t.at[r.reference_panel, r.reference]
                )
        self.assertEqual(
            json.loads((s.FOLDER / "decision.json").read_text()), s.decision(q, z)
        )


if __name__ == "__main__":
    unittest.main()
