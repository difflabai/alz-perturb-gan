"""Audits that run without PyTorch, a trained model or an external cache."""

import json
import unittest

import numpy as np
import pandas as pd

from evaluate_levels import score, unmask
from models import ARCHIVE, HERE, NAMES, ROUND, inputs, one_per_drug, weights
from prepare import nearest
from register_study import plan
from study import run, table


class Audit(unittest.TestCase):
    def test_signed_result_and_mask(self):
        _, t = inputs()
        a, b = t[t.role == "fit"], t[t.role != "fit"]
        self.assertTrue(b.train_y.isna().all())
        self.assertFalse(set(a.family) & set(b.family))
        np.testing.assert_allclose(
            pd.Series(weights(t), index=t.index).groupby(t.key).sum(), 1
        )
        self.assertEqual(len(a), len(table(HERE / "development.csv.gz")))
        self.assertEqual(len(b), len(table(HERE / "predictions.csv.gz")))
        self.assertEqual(len(NAMES), 16)

    def test_known_anchor(self):
        _, x = inputs()
        old = table(ARCHIVE / "concentrations.csv")
        ref = old[old.pert_dose == 10].set_index("key").score
        test = x[x.role != "fit"]
        np.testing.assert_allclose(test.main, ref.loc[test.key], atol=1e-12)

    def test_missing_queries(self):
        m, t, p, s, q = unmask()
        self.assertTrue((q.level <= q.peak).all())
        spans = q.groupby("key")["level"].agg(["min", "max", "size"])
        self.assertTrue(spans["size"].eq(2).all())
        self.assertTrue((spans["max"] >= spans["min"] * 2).all())
        registered = set().union(*p.values())
        self.assertTrue(registered.issubset(set(s.key)))
        self.assertEqual(len(s), t.key.nunique())
        self.assertTrue(all(len(set(ids)) == len(ids) == 10 for ids in p.values()))
        self.assertTrue(np.isfinite(s.score).all())
        self.assertTrue(0 < m["cutoff"] < 1)

    def test_concentration(self):
        self.assertEqual(nearest([(1.25, 2), (0.8, 3)], 1), 3)
        self.assertIsNone(nearest([(1.251, 2)], 1))
        self.assertIsNone(nearest([], 1))
        self.assertEqual(nearest([(1, 0)], 1), 0)
        t = pd.DataFrame(
            {
                "key": ["x", "x", "y"],
                "role": ["listed", "listed", "query"],
                "level": [2, 0.5, 1],
            }
        )
        self.assertEqual(one_per_drug(t).level.to_list(), [0.5])

    def test_scores(self):
        files, info = score()
        for path, data in files.items():
            self.assertEqual(data, path.read_bytes(), path.name)
        m = json.loads((HERE / "freeze.json").read_text())
        self.assertFalse(info["adopt"])
        if m["failures"]:
            self.assertNotIn("ParticleGAN repeat", info["hits_in_ten"])
            self.assertIn("Reordered 251 step 1200", info["hits_in_ten"])
        self.assertEqual(info["drugs"], len(table(ROUND / "outcomes.csv")))

    def test_assignment(self):
        match = table(HERE / "materials.csv")
        clean = match[match.reason == "matched"]
        self.assertTrue(clean.key.is_unique)
        self.assertTrue(clean.inchikey.eq(clean.source_parent).all())
        counts = table(HERE / "plates.csv")
        fixed = table(HERE / "plan.csv")
        pd.testing.assert_frame_equal(
            plan(counts, match).reset_index(drop=True), fixed, check_exact=True
        )
        self.assertTrue(
            (fixed.lower.dropna() <= fixed.dropna(subset=["lower"]).upper / 2).all()
        )
        self.assertEqual(len(table(HERE / "genes.csv")), 978)
        self.assertTrue(set(counts.key) == set(clean.key) | {"control"})

    def test_independent(self):
        for name, raw in run().items():
            self.assertEqual((HERE / name).read_bytes(), raw, name)
        m = json.loads((HERE / "freeze.json").read_text())
        s = json.loads((HERE / "study.json").read_text())
        d = table(HERE / "replicates.csv")
        self.assertTrue(
            (d[["cells1", "cells2", "control1", "control2"]] >= 20).all().all()
        )
        self.assertFalse(d.duplicated(["line", "key", "level"]).any())
        self.assertEqual(len(d), sum(s[k]["conditions"] for k in d.line.unique()))
        if m["study"] == "copd":
            self.assertEqual(s["A549"]["new_pairs"], 4)
            self.assertEqual(s["A549"]["four_positive"], 1)
            self.assertEqual(s["A549"]["lincs"]["conditions"], 59)
        else:
            self.assertNotIn("prior_score", d.columns)


if __name__ == "__main__":
    unittest.main()
