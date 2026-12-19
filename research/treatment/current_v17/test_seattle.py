"""Numerical checks using artificial donor observations and reversible cell order."""

import unittest

import numpy as np
import pandas as pd

import seattle_data as data
import seattle_score as check
from diagnose import empirical, measure, mix


class Source(unittest.TestCase):
    def test_canonical_name_and_assay_validation(self):
        t = pd.DataFrame(
            {
                "donor_id": list("abc"),
                "Subclass": data.CELL,
                "assay": [data.ASSAY, "10x multiome", data.ASSAY],
                "Neurotypical reference": ["False", "False", "True"],
                "tissue": data.REGION,
                "sex": "male",
                "Cognitive status": "Dementia",
                "Number of UMIs": [300, 500, 600],
                "Genes detected": [254, 443, 500],
                "ADNC": "High",
                "is_primary_data": False,
            }
        )
        main = t.assign(is_primary_data=True).iloc[::-1]
        x = data.reconcile(t, main)
        self.assertEqual(x.position.tolist(), [0])
        for m in [
            main.assign(donor_id="a"),
            main.iloc[1:],
            main.assign(is_primary_data=False),
            main.assign(**{"Number of UMIs": 500}),
            pd.concat([main, main.iloc[:1]]),
        ]:
            with self.assertRaises(ValueError):
                data.reconcile(t, m)

    def test_one_vote_per_donor_and_counts(self):
        x = pd.DataFrame(
            {
                "donor_id": np.repeat(list("abc"), [19, 20, 128]),
                "position": np.arange(167),
            }
        )
        chosen = data.selection(x)
        self.assertTrue(chosen.equals(data.selection(x)))
        self.assertEqual(chosen.groupby("donor").size().to_dict(), {"b": 20, "c": 64})
        self.assertTrue(chosen.position.is_unique)
        m = np.array([[7.0, 1, 1], [9.0, 7, 2]])
        z = data.pseudobulk(m, ["b", "b", "a"], list("bc"))
        expected = np.log1p(m * 10000 / m.sum(1)[:, None])
        np.testing.assert_allclose(z.b, expected[:, :2].mean(1))
        np.testing.assert_allclose(z.a, expected[:, 2])

    def test_clinical_filter_and_pathology_sensitivity(self):
        meta = pd.DataFrame(
            {
                "donor_id": list("abcde"),
                "sex": ["male", "female", "female", "male", "male"],
                "ADNC": ["High", "High", "Low", "High", "Intermediate"],
                "Cognitive status": [
                    "Dementia",
                    "Dementia",
                    "No dementia",
                    "No dementia",
                    "Dementia",
                ],
            }
        )
        sheet = meta.rename(
            columns={
                "sex": "Sex",
                "ADNC": "Overall AD neuropathological Change",
                "Cognitive status": "Cognitive Status",
            }
        ).set_index("donor_id")
        sheet[data.AD] = ["Checked", "Unchecked", "Unchecked", "Unchecked", "Checked"]
        sheet[data.CONTROL] = [
            "Unchecked",
            "Unchecked",
            "Checked",
            "Checked",
            "Unchecked",
        ]
        sheet["Age at Death"] = [78, 89, 98, 80, 79]
        q = data.groups(sheet, meta)
        self.assertEqual(q.label.tolist(), [1, -1, 0, 0, 1])
        self.assertEqual(q.pathology.sum(), 2)
        self.assertEqual(q["age 80+"].sum(), 2)
        with self.assertRaises(ValueError):
            data.groups(sheet.assign(Sex="male"), meta)


class ExternalTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(527)
        self.m = pd.DataFrame(
            {
                "sex": np.resize(["male", "female", "female"], 17),
                "label": np.repeat([0, 1], [6, 11]),
                "consensus": True,
                "age 80+": True,
            }
        )
        self.x = self.rng.normal(size=(17, 8))

    def test_sensitivity_resamples_same_people(self):
        w = check.weights(self.m, "age 80+", n=20)
        for k in (0, 1):
            np.testing.assert_allclose(w[k][:, self.m.sex.eq("male")].sum(axis=1), 0.5)
            self.assertFalse(w[k][:, self.m.label.ne(k)].any())
        for bad in (
            self.m.assign(sex="female"),
            self.m.iloc[:7],
            pd.concat([self.m, self.m]),
        ):
            with self.assertRaises(ValueError):
                check.weights(bad, "age 80+")

    def test_bootstrap_matches_direct_formula(self):
        w = check.weights(self.m, "consensus", n=13)
        per = empirical(self.x, self.m.label.to_numpy(), np.arange(len(self.x)))
        for chosen in (per, [mix(per)] * 2):
            table = check.metrics(self.x, w, chosen)
            for j in range(w.shape[1]):
                observed = [(self.x, w[k, j]) for k in (0, 1)]
                actual = measure(observed, chosen)
                for metric in check.METHODS:
                    np.testing.assert_allclose(
                        table[metric][j],
                        actual[metric],
                        rtol=0,
                        atol=1e-12,
                        equal_nan=True,
                    )
        self.assertTrue(np.isnan(table["contrast_cosine"]).all())

    def test_training_only_projection_and_missing_symbol(self):
        row = pd.DataFrame(self.rng.normal(size=(10, 256)))
        mean = self.rng.normal(size=256)
        dual = self.rng.normal(size=(256, 8))
        base, n = check.project(row.drop(columns=1), row.columns, mean, dual)
        self.assertEqual(n, 1)
        ref = row.to_numpy() - mean
        ref[:, 1] = 0.0
        np.testing.assert_allclose(base, ref @ dual)
        changed = row.drop(columns=1).copy()
        changed.iloc[:5] += 2
        other, _ = check.project(changed, row.columns, mean, dual)
        np.testing.assert_array_equal(base[5:], other[5:])
        with self.assertRaises(ValueError):
            check.project(row.iloc[:, 13:], row.columns, mean, dual)


if __name__ == "__main__":
    unittest.main()
