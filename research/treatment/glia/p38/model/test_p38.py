"""Small deterministic fixtures for concentration, reversals and omission checks."""

import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from comparison import (
    HIGH_ROW,
    LOW_ROW,
    check_scores,
    compare,
    drug_order,
    gates,
    readout,
    references,
    score_archive,
)
from p38_inference import (
    AXES,
    FOLDS,
    MODELS,
    SEEDS,
    contrast,
    disease,
    means,
    panel,
    recovery,
    unit,
    verify,
)


def examples(genes=None):
    if genes is None:
        genes = ["MAPT", "HSPB1", *(f"x{i}" for i in range(6))]
    names = [r["name"] + "@" + r["um"] for r in panel().to_dict("records")]
    table = pd.DataFrame(np.eye(len(genes), len(names)), index=genes, columns=names)
    r = np.arange(len(genes)) + 1
    ref = pd.DataFrame({p + "-" + k: r for p in FOLDS for k in AXES}, index=genes)
    return table, ref, {p: {s: table.copy() for s in SEEDS} for p in FOLDS}


class ExposureTests(unittest.TestCase):
    def test_panel(self):
        verify()
        t = panel()
        self.assertEqual(t.groupby("name").size().tolist(), [4, 4])
        self.assertEqual(t.key.nunique(), 2)
        self.assertEqual(set(t.loc[t.role == "low", "um"]), {"0.002"})
        self.assertEqual(set(t.loc[t.role == "plasma", "um"]), {"0.034", "0.295"})

    def test_blanks(self):
        d = {
            "blank1": np.array([0.0, 0.0]),
            "blank2": np.array([3.0, 4.0]),
            "a": np.array([1.5, 3.0]),
        }
        z, gap = contrast(d, ["x", "y"])
        np.testing.assert_equal(z.a.to_numpy(), [0.0, 1.0])
        self.assertEqual(gap, 5.0)
        del d["blank2"]
        with self.assertRaises(ValueError):
            contrast(d, ["x", "y"])

    def test_retrieval_ties(self):
        t, _ref, by = examples()
        a = recovery(by)
        self.assertEqual(len(a), 9 * (8 + 4 + 4 + 2 + 2))
        self.assertEqual(a.exact.min(), 1)
        for p in FOLDS:
            for s in SEEDS:
                by[p][s][LOW_ROW] = t[HIGH_ROW]
        b = recovery(by)
        self.assertTrue(
            b.loc[b.exposure.isin([LOW_ROW, HIGH_ROW])].matched.eq("tie").all()
        )
        np.testing.assert_allclose(unit(np.zeros((8, 2))), 0)

    def test_sign_and_omissions(self):
        t, ref, by = examples()
        by["fold1"][61] *= 4.0
        layers = dict(means(by))
        self.assertEqual(len(layers), 7)
        self.assertNotIn("fold1", layers["omit_fold1"])
        pd.testing.assert_frame_equal(layers["omit_61"]["fold1"], t)
        pd.testing.assert_frame_equal(layers["all"]["fold1"], 2 * t)
        pred = references(layers["all"], ref)
        np.testing.assert_allclose(pred.direct, -np.arange(1, 9))
        detail, agg = disease(by, ref)
        self.assertTrue(detail.cosine.lt(0).all())
        self.assertTrue(drug_order(agg).rat_order.all())

    def test_interaction(self):
        t = pd.DataFrame(
            {
                "C1": [1.0, 2.0],
                "C2": [1.0, 2.0],
                "A1": [4.0, 6.0],
                "A2": [4.0, 6.0],
                "L1": [3.0, 7.0],
                "L2": [3.0, 7.0],
                "X": [1.0, 3.0],
            }
        )
        np.testing.assert_allclose(readout(t), [[-1, 0, -1, -3], [1, 1, 0, -4]])
        with self.assertRaises(ValueError):
            readout(t.drop(columns="C1"))

    def test_complete_check(self):
        t, ref, by = examples()
        rng = np.random.default_rng(29)
        raw = pd.DataFrame(
            rng.uniform(1.0, 5.0, (8, 10)),
            index=t.index,
            columns=[*(k + str(i) for k in "CAL" for i in range(1, 4)), "X"],
        )
        out = compare(raw, {"all": references(dict(means(by))["all"], ref)}).assign(
            peptides="test"
        )
        self.assertEqual(len(out), 2 * 2 * 10 * 12)
        self.assertEqual(set(out.genes), {6, 8})
        out.loc[
            out.predictor == HIGH_ROW, ["treated", "treated_control", "interaction"]
        ] = [1, -1, 0.5]
        out.loc[out.predictor == LOW_ROW, "treated"] = 0.1
        s = check_scores(out)
        self.assertTrue(s.high_pass.all())
        self.assertTrue(s.low_positive.all())
        rec = [{"exposure": k, "above_noise": int(i < 6)} for k in t for i in range(9)]
        gap = [{"name": k, "above": int(i < 6)} for k in ["a", "b"] for i in range(9)]
        gate = gates(recovery(by), rec, gap, disease(by, ref)[0], s)
        fails = gate.loc[~gate.passed, "test"].tolist()
        self.assertEqual(
            fails, ["low_toward_control_direct", "low_toward_control_conditional"]
        )
        out.loc[out.predictor == HIGH_ROW, "treated_control"] = 1.0
        self.assertFalse(check_scores(out).high_pass.any())

    @unittest.skipUnless("PROTEIN" in os.environ, "optional verified workbook")
    def test_archive_coverage(self):
        frame = pd.read_csv(MODELS / "recon_vectors.csv.gz", index_col="gene")
        g = pd.read_csv(MODELS / "profiles.csv.gz", index_col=0).index.intersection(
            frame.index
        )
        # Use synthetic exposures only, no CellGemma draws required.
        _, _, by = examples(g)
        out, s = score_archive(Path(os.environ["PROTEIN"]), by, frame)
        self.assertEqual(len(s), 560)
        self.assertGreater(s.genes.min(), 1000)
        self.assertTrue(np.isfinite(out["interaction"]).all())


if __name__ == "__main__":
    unittest.main()
