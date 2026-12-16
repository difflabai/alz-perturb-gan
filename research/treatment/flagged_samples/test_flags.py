"""Regression tests for the separation of flagged plates, models and published verdicts."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from comparison import (
    COMP,
    FRACTIONS,
    SEEDS,
    STUDIES,
    chosen,
    groupings,
    identifier,
    membership,
    read,
    weights,
)
from impact_flags import pair
from validate import check_lock


class PlateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.own = Path.cwd()
        cls.q = read("predictions_100.csv.gz")
        cls.summary = read("impact_summary.csv")
        cls.ref = read("reference.csv")
        cls.scores = read("performance.csv")
        cls.features = read("flagged.csv.gz")

    def test_frozen(self):
        check_lock()
        t = read("folds.csv")
        dev = t[t.role.eq("development")]
        test = t[t.role.eq("listed")]
        self.assertFalse(set(dev.family) & set(test.family))
        self.assertEqual(dev.groupby(["study", "family"]).fold.nunique().max(), 1)
        self.assertEqual(set(test.fold), {-1})
        self.assertEqual(set(dev.fold), set(range(5)))
        self.assertTrue(self.q[COMP].apply(lambda v: v.between(-1, 1).all()).all())

    def test_flags(self):
        p = read("plates.csv.gz")
        self.assertTrue(
            p.qc_pass.eq(0).all() and p.flagged.all() and not p.overlap.any()
        )
        self.assertFalse(p.duplicated(["rna_plate", "rna_well"]).any())
        self.assertEqual(len(p), 8324)
        self.assertEqual(self.features.n_flags.sum(), len(p))
        self.assertEqual(
            self.features.groupby("study").size().to_dict(),
            {"copd": 4312, "osteo": 1450, "alz": 2},
        )

    def test_availability(self):
        self.assertEqual(
            self.ref.groupby("study").size().to_dict(),
            {"copd": 1575, "osteo": 563, "alz": 1},
        )
        self.assertTrue(self.ref.above.eq(self.ref.direct > self.ref.cutoff).all())
        self.assertTrue(self.ref.passing.eq(self.ref.available).all())
        self.assertTrue(self.ref.rest.notna().eq(self.ref.passing.ge(2)).all())
        self.assertFalse(self.q.study.eq("alz").any())
        self.assertTrue(self.q.within.eq(membership(read("peaks.csv"), self.q)).all())
        self.assertTrue(
            self.q.loc[
                ~self.q.context,
                [
                    "CellGemma",
                    "Generated context",
                    "ChemBERTa",
                    "Fingerprint",
                    "All kernels",
                ],
            ]
            .eq(self.q.loc[~self.q.context, "Ridge"], axis=0)
            .all()
            .all()
        )

    def test_partial_coverage(self):
        q = read("impact.csv")
        self.assertEqual(len(q), 711)
        self.assertEqual(q.all_pair.sum(), 71)
        self.assertEqual(q.usable_pair.sum(), 45)
        self.assertEqual(q.multiple_pair.sum(), 58)
        self.assertEqual(q.usable_repeat_pair.sum(), 0)
        self.assertTrue(q.all_gene.dropna().eq(0).all())
        self.assertEqual(q.only_flagged.sum(), 214)
        self.assertEqual(q.flagged_plates.sum(), 574)
        self.assertTrue(q.all_gene.isna().equals(q.all_pair.eq(0)))
        self.assertEqual(set(read("open.csv").result), {"Too little data"})
        current = read("../exposure_gaps/current.csv")
        local = q[q.study.eq({529: "copd", 329: "osteo", 193: "alz"}[len(current)])]
        self.assertEqual(
            set(local.key), set(current[current.result.eq("Too little data")].key)
        )

    def test_pair_rule(self):
        p = pd.DataFrame({"pert_dose": [1.0, 1.99]})
        self.assertIsNone(pair(p)[1])
        p.iloc[1, 0] = 2
        self.assertEqual(pair(p)[1].pert_dose, 1)
        p.loc[2] = [1.8]
        self.assertEqual(pair(p)[1].pert_dose, 1)
        self.assertEqual(pair(p.iloc[:0]), (None, None))

    def test_equal_drug_weight(self):
        p = read("estimates_100.csv.gz")
        self.assertTrue(p.direct.notna().equals(p.role.eq("development")))
        f = p[p.role.eq("development")].copy()
        f["wt"] = weights(f)
        total = f.groupby("study").wt.sum()
        self.assertAlmostEqual(total.iloc[0], total.iloc[1])
        self.assertLess(
            float(f.groupby(["study", "key"]).wt.sum().groupby(level=0).std().max()),
            1e-12,
        )

    def test_lists(self):
        p = read("shortlists.csv.gz")
        for d in STUDIES:
            t = self.q[self.q.available.gt(0) & self.q.study.eq(d)]
            for scope, q in groupings(t).items():
                rows = p[p.scope.eq(scope) & p.study.eq(d)]
                self.assertEqual(len(rows), min(q.key.nunique(), 10) * 49)
                self.assertFalse(rows.duplicated(["method", "key"]).any())
                for method in [
                    "Stack",
                    "Linear",
                    "Precision check",
                    "Precision check repeat",
                ]:
                    expected = [identifier(m) for m in chosen(q, method).itertuples()]
                    self.assertEqual(rows[rows.method == method].id.tolist(), expected)
        self.assertEqual(chosen(self.q, "Mean").key.nunique(), 10)

    def test_limited_power(self):
        t = self.scores[
            self.scores.scope.eq("in range")
            & self.scores.target.eq("direct")
            & self.scores.percent.eq(100)
        ]
        self.assertEqual(set(t.positive_drugs), {2, 0})
        self.assertEqual(set(t.unknown), {0})
        self.assertFalse(t.method.isin(["ParticleGAN", "ParticleGAN repeat"]).any())
        self.assertEqual(t.hits.max(), 1)
        self.assertEqual(t[t.method.eq("Stack")].hits.sum(), 0)
        self.assertEqual(len(t), 98)
        self.assertEqual(set(self.scores.percent), set(FRACTIONS))
        self.assertFalse(t[t.method.eq("Flagged")].vs_mean.ge(0).any())

    def test_numerical_failures(self):
        for f in FRACTIONS:
            for s in SEEDS:
                run = json.loads(Path(f"run_{f}_{s}.json").read_text())
                values = json.loads(Path(f"precision_{f}_{s}.json").read_text())
                self.assertEqual(bool(run["failure"]), bool(values))
                self.assertTrue(all(v["recomputed_min"] > 0 for v in values))
                if values:
                    self.assertEqual(
                        run["failure"][0],
                        f"Numerical failure at step {values[0]['step']}",
                    )
                diag = read(f"diagnostic_{f}_{s}.csv.gz")
                self.assertEqual(set(diag.step), {300, 750, 1200})
                self.assertEqual(len(diag), 72)
                self.assertTrue(np.isfinite(diag[COMP]).all().all())
                self.assertEqual(diag.selected.sum(), 3)
        prior = read("legacy.csv")
        self.assertEqual(prior[prior.scope.eq("within")].hits.tolist(), [6, 2, 6, 2])


if __name__ == "__main__":
    unittest.main()
