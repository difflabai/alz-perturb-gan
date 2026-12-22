"""Exercise the sensitivity cohort, family bootstrap and raw control rules."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import target_limits as l
    import target_quality as q
require_local(q, l)


class Bounds(unittest.TestCase):
    def test_clinical_cap(self):
        d = {
            "query": np.array([[1.0], [-1.0], [4.0], [-4.0]]),
            "w": np.array([0.5, 0.5]),
            "z": np.array([[2.0, 1.0], [-2.0, -1.0]]),
            "sd": np.ones(2),
        }
        y, lim = l.bound(d)
        np.testing.assert_allclose(y, [0.5, -0.5, 2.0, -2.0])
        np.testing.assert_allclose(lim, [0.5, -0.5, 1.0, -1.0])

    def test_resample(self):
        v = pd.DataFrame({"family": ["a", "a", "b"], "delta": [-20, 22, 4]})
        np.testing.assert_allclose(l.intervals(v), [1, 4])
        np.testing.assert_allclose(l.intervals(v.iloc[::-1]), [1, 4])
        with self.assertRaises(ValueError):
            l.intervals(v.iloc[:2])

    def test_coverage_bounds(self):
        self.assertTrue(q.rule([30, 40, 30, 50]))
        self.assertTrue(q.rule([60, 100, 48, 80]))
        self.assertFalse(q.rule([60, 100, 47, 80]))
        self.assertFalse(q.rule([29, 43, 29, 43]))
        for x in [[1, 2, 3], [0, 0, 0, 0], [99, -1, 12, 1], [1.5, 3, 4, 5]]:
            with self.assertRaises(ValueError):
                q.rule(x)

    def test_train_does_not_include_excluded(self):
        x = q.inputs()
        skipped = set(q.a.read(q.OUT / "eligibility.csv").query("~retain").trial)
        self.assertIn(q.REASONS[q.D], skipped)
        self.assertFalse(skipped & set(x.trial))
        held = []
        for k in range(q.m.K):
            tr, ho = q.m.split(x, k)
            self.assertFalse(skipped & set(tr.trial))
            self.assertFalse(set(tr.family) & set(ho.family))
            self.assertNotIn("y", ho)
            held.extend(ho.trial)
        self.assertCountEqual(held, x.trial)

    def test_reference(self):
        original = q.m.freeze()
        z = q.baseline(original).sort_values("trial")
        v = q.p.frozen()["baselines"].sort_values("trial")
        pd.testing.assert_frame_equal(
            z.reset_index(drop=True),
            v[z.columns].reset_index(drop=True),
            check_exact=True,
            check_dtype=False,
        )

    def test_manifest(self):
        with TemporaryDirectory() as root:
            f = Path(root) / "lock.json"
            f.write_text('{"TARGET_QUALITY.md":"mismatch"}')
            with self.assertRaises(ValueError):
                q.verify(f)

    def test_paired_rows(self):
        l.run(True)
        stats = q.a.read(l.P / "paired.csv")
        self.assertTrue((stats.closer + stats.tied + stats.worse).eq(stats.drugs).all())
        np.testing.assert_allclose(
            stats.error - stats.baseline, stats.change, atol=1e-13
        )
        for r in stats.itertuples():
            self.assertLessEqual(r.omission_min - 1e-10, r.change)
            self.assertGreaterEqual(r.omission_max + 1e-10, r.change)

    @unittest.skipUnless(q.LOCK.exists(), "Waiting for refit")
    def test_final_data(self):
        q.run(True)
        q.verify(q.LOCK)
        summaries = q.a.read(q.OUT / "errors.csv")
        pairs = q.a.read(q.OUT / "comparisons.csv")
        counts = q.a.read(q.OUT / "eligibility.csv")
        self.assertEqual(
            set(pairs[~pairs.external].trial), set(counts[counts.retain].trial)
        )
        for r in summaries.itertuples():
            g = (
                pairs[pairs.external]
                if r.panel == "outside"
                else pairs[pairs.covered & ~pairs.external]
            )
            if r.panel == "added":
                g = g[~g.structure]
            c = r.method + ("_earlier" if r.source == "earlier" else "")
            self.assertEqual(len(g), r.trials)
            diffs = (g[c] - g.y).abs().groupby(g.key).mean()
            self.assertEqual(len(diffs), r.drugs)
            self.assertAlmostEqual(r.error, diffs.mean())
        runs = q.a.read(q.OUT / "runs.csv")
        self.assertCountEqual(list(zip(runs.arm, runs.fold, runs.seed)), q.JOBS)
        clean = q.inputs()
        for r in runs.itertuples():
            tr, _ = q.m.split(clean, r.fold)
            self.assertCountEqual(tr.trial, r.training.split("|"))


if __name__ == "__main__":
    unittest.main()
