"""Reconstruct measured calls and recognition without the analysis implementations."""

import json
import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
B = HERE / "blood"
S = B / "second"


def read(path):
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=False)


def percent(lhs, rhs):
    s = cdist(lhs, rhs, metric="correlation")
    np.testing.assert_allclose(
        s.diagonal(),
        1 - np.array([np.corrcoef(x, y)[0, 1] for x, y in zip(lhs, rhs, strict=True)]),
        atol=1.0e-12,
    )
    m = s.diagonal()[:, None]
    return ((s > m).sum(1) + 0.5 * ((s == m).sum(1) - 1)) / (len(s) - 1)


class Results(unittest.TestCase):
    def test_attainable_and_rounds(self):
        decisions = read(S / "decision.csv")
        obs = read(B / "assay.csv")
        main = obs[(obs.panel == "myeloid") & obs.enough]
        self.assertEqual(len(main), 121)
        self.assertTrue(main.inchikey.is_unique)
        self.assertEqual(main.passes.sum(), 0)
        self.assertFalse(decisions.advance.any())
        self.assertFalse(read(S / "attainable.csv").possible.any())
        self.assertTrue(read(S / "totals.csv").hits.eq(0).all())
        roots = sorted((HERE.parents[1] / "rounds").glob("2026-12-20-blood-*"))
        self.assertEqual(len(roots), 3 * len(decisions.train.unique()))
        for folder in roots:
            results = read(folder / "outcomes.csv")
            self.assertTrue(results.id.is_unique)
            self.assertIn(len(results), [32, 107, 121])
            self.assertTrue(results.outcome.eq("fail").all())
            for ids in json.loads((folder / "picks.json").read_bytes()).values():
                self.assertEqual(len(ids), 10)
                self.assertEqual(len(set(ids) & set(results.id)), 10)

    def test_primary_controls_and_all_calls(self):
        controls = read(B / "vehicle_pairs.csv.gz")
        c = controls[controls.panel == "myeloid"]
        self.assertEqual(len(c), 6 * 8 * 7)
        v = c.set_index(["left", "right"]).score.sort_index()
        np.testing.assert_allclose(v, -v.swaplevel().sort_index())
        cutoff = max(v.quantile(0.95), 0)
        self.assertAlmostEqual(
            cutoff, json.loads((B / "choices.json").read_bytes())["cutoff"]
        )
        obs = read(B / "measured.csv.gz")
        test = obs[obs.kind == "test"].copy()
        test["check"] = (
            (test.opposition > cutoff)
            & (test.plate_opposition > 0)
            & (
                test.cells * test.control_total * 5
                >= 4 * test.total * test.control_cells
            )
        )
        np.testing.assert_array_equal(test.check, test.passes)
        self.assertFalse(test.duplicated(["drug", "panel", "unit"]).any())
        table = read(B / "assay.csv").set_index(["panel", "drug"])
        cnt = (
            test.groupby(["panel", "drug"])
            .check.sum()
            .reindex(table.index, fill_value=0)
        )
        np.testing.assert_array_equal(cnt.eq(3), table.passes)
        drugs = read(S / "stability.csv").set_index("drug")
        x = read(S / "solvents.csv.gz")
        self.assertEqual(len(x), 8 * 3 * 121)
        n = x.groupby(["drug", "unit"]).passes.sum().groupby("drug").min()
        np.testing.assert_array_equal(n.loc[drugs.index], drugs.min_all)
        self.assertEqual(int((drugs.paired_share != drugs.pooled_share).sum()), 24)
        self.assertFalse(drugs.all_6.any())
        self.assertTrue(
            read(B / "positive.csv").query("panel=='myeloid'").recognized.all()
        )

    @unittest.skipUnless(
        os.getenv("BLOOD_CACHE"), "Supply OP3 sums for count-level replay"
    )
    def test_counts_and_order(self):
        w = read(HERE.parent / "donor_check" / "blood_wells.csv.gz")
        v = w[w.kind == "vehicle"].set_index("batch")
        axis = read(B / "axes.csv.gz").set_index("gene")
        profile = next(c for c in axis if c.endswith("_full_complete"))
        gene = axis[[profile]].T.to_numpy()
        with np.load(
            Path(os.environ["BLOOD_CACHE"]) / "measured.npz", allow_pickle=False
        ) as raw:
            ix = pd.Index(raw["genes"]).str.upper().get_indexer(axis.index)
            self.assertTrue((ix >= 0).all())
            x = raw["values"][raw["groups"].tolist().index("myeloid")].astype(float)
            index = pd.Index(raw["ids"])

        def transform(x):
            return np.log1p(1e6 * x[:, ix] / x.sum(axis=1)[:, None])

        a = read(B / "compounds.csv")
        key = a.loc[a.eligible, "drug"]
        truth = {}
        for who, t in w[w.drug.isin(key)].groupby("unit"):
            u = t.set_index("drug", verify_integrity=True).loc[key]
            b = v.loc[u.batch]
            np.testing.assert_array_equal(u.plate, b.plate)
            y = transform(x[index.get_indexer(u.id)])
            difference = y - transform(x[index.get_indexer(b.id)])
            truth[who] = difference
            scores = cdist(difference, gene, "correlation").ravel() - 1
            r = read(B / "measured.csv.gz")
            rows = (
                r[(r.panel == "myeloid") & (r.unit == who) & r.drug.isin(key)]
                .set_index("drug")
                .loc[key]
            )
            np.testing.assert_allclose(scores, rows.opposition, atol=1.0e-12)
        data = read(B / "identity.csv.gz")
        for who, y in truth.items():
            view = data[(data.panel == "myeloid") & (data.unit == who)]
            for name, g in view.groupby("starter"):
                if name == "measured_other_two":
                    other = np.mean([z for h, z in truth.items() if h != who], axis=0)
                else:
                    with np.load(
                        B / "inference" / (name + ".npz"), allow_pickle=False
                    ) as f:
                        p = f["signed"].astype(float)
                        other = p[:-1][a.eligible] - p[-1]
                observed = g.set_index("drug").loc[key]
                np.testing.assert_array_equal(
                    observed.inchikey, a.loc[a.eligible, "inchikey"]
                )
                np.testing.assert_allclose(
                    percent(y, other), observed.identification, atol=1.0e-12
                )


if __name__ == "__main__":
    unittest.main()
