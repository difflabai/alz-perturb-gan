"""Synthetic measurement and decision gate checks."""

from unittest import TestCase

import numpy as np
import pandas as pd

from stimulation import (
    FP,
    MAIN,
    MIX,
    OBS,
    OBSERVED,
    PANEL,
    POS,
    compare,
    evaluate,
    measured,
    resolve,
    unit,
)


class TestContrast(TestCase):
    def test_sign(self):
        target = np.array([0.0, 2.0, -2.0, 1.0])
        x = np.outer(target, [0, 0, 0, 1, 2, 4])
        dist, abc, drop = measured(x)
        np.testing.assert_allclose(dist[-1], target * 7 / 3)
        np.testing.assert_allclose(abc[2], 4 * target)
        np.testing.assert_allclose(drop[1], 2.5 * target)
        np.testing.assert_allclose(dist + dist[::-1], 0, atol=1e-11)
        np.testing.assert_allclose(unit(target), unit(target + 5))

    def test_ties(self):
        v = np.array([1.0, 0.0, -1.0])
        z = pd.DataFrame(np.outer(v, [0.0, 0.0, 0.0, 1.0, 2.0, 4.0]))
        keys = [(k, "1", "centered", MIX) for k in (FP, MAIN, OBS)]
        stats, null, split = compare(
            z, keys, np.stack([unit(v), -unit(v), v * 0]), "full"
        )
        self.assertGreater(stats.iloc[0].at_least_observed, 1)
        self.assertAlmostEqual(stats.iloc[1].cosine, -1)
        self.assertTrue(np.isnan(stats.iloc[2].cosine))
        self.assertTrue(np.isnan(null.iloc[2]["456"]))
        self.assertTrue(np.allclose(split.agreement_with_others, 1.0))

    def test_map(self):
        keys = pd.DataFrame(
            {
                "status": "Approved",
                "symbol": ["A", "B", "C"],
                "ensembl_gene_id": ["ENSG1", "ENSG2", "ENSG2"],
            }
        )
        col, x = resolve(["ENSG1.2", "ENSG1.1", "ENSG2.1"], keys)
        self.assertEqual(col, "ensembl_gene_id")
        self.assertEqual(x.iloc[0], "A")
        self.assertTrue(pd.isna(x.iloc[2]))

    def test_decision(self):
        rows = []
        for panel in PANEL:
            for m, k in [
                (MAIN, MIX),
                (FP, MIX),
                (OBS, MIX),
                (OBSERVED, "rolipram"),
                (MAIN, "forskolin"),
                (MAIN, "rolipram"),
                (POS, POS),
            ]:
                rows.append(
                    {
                        "panel": panel,
                        "method": m,
                        "input": k,
                        "mode": "axis" if k == POS else "centered",
                        "size": "1",
                        "defined": True,
                        "cosine": 0.2 if (m, k) == (MAIN, MIX) else 0.07,
                        "omit_A": 0.1,
                        "omit_B": 0.05,
                        "omit_C": 0.07,
                        "at_least_observed": 1,
                    }
                )
        t = pd.DataFrame(rows)
        self.assertTrue(evaluate(t).passed.all())
        self.assertFalse(evaluate(t[t.method != POS]).passed.all())
        t.loc[0, "omit_C"] = 0.0
        self.assertFalse(evaluate(t).passed.all())
