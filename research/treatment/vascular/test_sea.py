"""Test longitudinal pairing, masking and fixed-direction scoring without patient data."""

import unittest

import numpy as np
import pandas as pd

from anticipate import PANEL, TARGET
from sea_data import donor_rows
from trajectories import (
    PRIMARY,
    SIMPLE,
    paired,
    people,
    resampling,
    signatures,
    triage,
    visit_slope,
)


class Seattle(unittest.TestCase):
    def test_unique_donors(self):
        m = pd.DataFrame(
            {
                "donor_id": np.repeat(["a", "b", "c", "d", "e"], 21),
                "assay": "10x 3' v3",
                "sex": "female",
                "Age at death": "90+",
                "ADNC": "High",
                "PMI": "short",
                "Cognitive status": "Dementia",
                "Neurotypical reference": "False",
            }
        )
        m.loc[0, "assay"] = "10x multiome"
        m.loc[[21, 22], "assay"] = "10x multiome"
        m.loc[m.donor_id == "c", "Neurotypical reference"] = "True"
        x, n, keep = donor_rows(m)
        self.assertEqual(x.index.tolist(), ["a", "d", "e"])
        self.assertEqual(keep.sum(), 62)
        np.testing.assert_array_equal(n, [20, 21, 21])
        m.loc[99, "sex"] = "male"
        with self.assertRaises(ValueError):
            donor_rows(m)

    def test_score_orientation(self):
        models = pd.DataFrame({"method": ["direct", "separate"], "step": [0, 3000]})
        models[PANEL] = np.zeros((2, len(PANEL)))
        models.loc[0, TARGET] = 2
        models.loc[1, TARGET] = -3
        x = pd.DataFrame(np.eye(len(PANEL)), columns=PANEL)
        v = signatures(x, models)
        np.testing.assert_array_equal(v["direct"], x[TARGET])
        np.testing.assert_array_equal(v[PRIMARY], -x[TARGET])
        self.assertAlmostEqual(v["negative homeostatic"].sum(), -1)

    def test_no_fabricated_slope(self):
        f = pd.DataFrame(
            {
                "age_vis": [60, 65, 70, 71],
                "MEM_E": [9, 4, -1, np.nan],
                "EXF_E": [0, 1, 2, 3],
                "slope_zmem0": -0.53,
                "slope_zexf0": np.nan,
                "visit": [1, 2, 3, 4],
                "study": "ACT",
                "Donor ID": "a",
            }
        )
        self.assertAlmostEqual(visit_slope(f, "MEM_E"), -1)
        self.assertTrue(np.isnan(visit_slope(f[:2], "MEM_E")))
        d = people(f)
        self.assertEqual(len(d), 1)
        self.assertEqual(d.memory.item(), -0.53)
        self.assertTrue(np.isnan(d.executive.item()))
        with self.assertRaises(ValueError):
            people(pd.concat([f, f]))
        f.loc[0, "slope_zmem0"] = 1
        with self.assertRaises(ValueError):
            people(f)

    def test_bootstrap_labels_and_scores_together(self):
        a = np.random.default_rng(3).normal(size=(19, 2))
        z = np.column_stack([np.ones(19), np.arange(19)])
        estimate, samples = paired(a, -a, z, resampling(19, 200))
        np.testing.assert_allclose(np.diag(estimate), -1)
        np.testing.assert_allclose(samples[:, 0, 0], -1)
        np.testing.assert_array_equal(resampling(19, 200), resampling(19, 200))

    def test_decision_rules(self):
        df = pd.MultiIndex.from_product(
            [
                SIMPLE + [PRIMARY],
                ["DLPFC", "MTG"],
                ["memory", "executive"],
                ["base", "state"],
            ],
            names=["marker", "region", "domain", "adjustment"],
        ).to_frame(index=False)
        df = df.assign(r=-0.32, high=-0.1, advantage=0.08, advantage_low=0.01)
        q = df[["region", "domain"]].drop_duplicates().assign(agreement=0.95)
        self.assertTrue(triage(df, q, True)["model_priority"])
        self.assertTrue(triage(df, q, True)["tissue_priority"])
        self.assertFalse(triage(df, q, False)["tissue_priority"])
        df.loc[df.marker.eq("direct"), "advantage"] = 0.02
        self.assertFalse(triage(df, q, True)["model_priority"])
        q.loc[q.domain == "executive", "agreement"] = -0.2
        self.assertFalse(triage(df, q, True)["tissue_priority"])


if __name__ == "__main__":
    unittest.main()
