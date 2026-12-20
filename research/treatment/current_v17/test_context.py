"""Keep the tissue and drug comparisons independent and reproducible."""

import unittest

import numpy as np
import pandas as pd

import context_data as cd
import context_forward as cf
import context_rank as cr
import context_score as cs


class ContextTests(unittest.TestCase):
    def test_weights(self):
        class S:
            labels = np.array([0, 0, 0, 1, 1, 0, 1])
            donor = np.array([0, 0, 1, 2, 2, 3, 3])
            train = np.array([0, 1, 2])

        w = cd.donor_weights(S)
        cd.audit(w, S)
        self.assertAlmostEqual(w[0, 0], 0.25)
        self.assertAlmostEqual(w[0, 2], 0.5)
        np.testing.assert_array_equal(w[:, 5:], 0)
        w[1, 4] -= 0.5
        w[1, 6] += 0.5
        with self.assertRaises(ValueError):
            cd.audit(w, S)

    def test_older_weights(self):
        g = [np.array(x) for x in ([1, 2, 3], [0], [6], [7, 8])]
        w = cd.balanced(10, g)
        for i, ids in enumerate(g):
            self.assertAlmostEqual(w[i // 2, ids].sum(), 0.5)
        self.assertEqual(w[:, [4, 5, 9]].sum(), 0)
        with self.assertRaises(ValueError):
            cd.balanced(10, [g[0]] * 4)

    def test_rank_transfer(self):
        rng = np.random.default_rng(15)
        x = pd.DataFrame(
            rng.random((1500, 4)),
            columns=cd.CONTEXTS,
            index=["G" + str(i) for i in range(1500)],
        )
        t = cd.transfer(x, x.reference)
        expected = x.reference.sort_values().to_numpy()
        for k in cd.CONTEXTS:
            np.testing.assert_array_equal(np.sort(t[k]), expected)
            state = x.reference if k == cd.BASE else x.reference + x[k]
            self.assertListEqual(
                list(t[k].nlargest(30).index), list(state.nlargest(30).index)
            )
        with self.assertRaises(ValueError):
            cd.transfer(pd.concat([x, x]), x.reference)

    def test_whole_family_predictions(self):
        rng = np.random.default_rng(24)
        family = np.repeat(np.arange(10), 3)
        responses = rng.standard_normal((30, 2))
        features = rng.standard_normal((30, 100))
        kernel = cr.roster.kernels.cosine(features)
        train = np.arange(30)
        score = cr.fit.ridge_blocks(kernel, train, train, family, responses)
        hold = family == 5
        responses[hold] *= 500
        q = cr.fit.ridge_blocks(kernel, train, train, family, responses)
        np.testing.assert_allclose(score[hold], q[hold], atol=1e-10)
        self.assertFalse(np.allclose(score[~hold], q[~hold]))

    def test_blank_subtraction(self):
        a = pd.DataFrame({"key": ["x", "y"]})
        t = pd.DataFrame(
            [(s, k) for s in cd.CONTEXTS for k in ["blank", "x", "y"]],
            columns=["state", "key"],
        )
        rng = np.random.default_rng(5)
        bits = rng.standard_normal((12, 2, 9)).astype("float32").view("uint32")
        z = cr.drug_vectors(t, (bits >> 16).astype("uint16"), a)
        orig = cr.unpack((bits >> 16).astype("uint16")).astype("float64")
        ref = orig[1:3, 1] - orig[0, 1]
        for i, k in enumerate(cd.PAIRS):
            start = 3 * (1 + i)
            np.testing.assert_array_equal(
                z[k], orig[start + 1 : start + 3, 1] - orig[start, 1] - ref
            )

    def test_top_gene_counts(self):
        n = cr.reversal()[1]
        self.assertEqual(n, {"copd": 803, "osteo": 975, "alz": 940}[cd.D])

    def test_fixed_controls(self):
        tab = pd.DataFrame(
            [
                {
                    "rule": k,
                    "hits": 3 if k == cr.MAIN else 1,
                    "hit_families": 2,
                    "hits_total": 7,
                    "flags": 0,
                }
                for k in [cr.MAIN, *cr.COMPS]
            ]
        )
        diffs = pd.DataFrame({"reference": cr.COMPS, "low": 0.01})
        self.assertTrue(cs.decision(tab, diffs)["retest"])
        diffs.loc[0, "low"] = 0
        self.assertFalse(cs.decision(tab, diffs)["retest"])

    def test_prompt_alignment(self):
        t = cd.read(cd.OUT / cf.INDEX)
        g = cd.read(cd.OUT / "input_genes.csv")
        self.assertTrue(g.loc[g.state.eq(g.reference), "same_position"].eq(1000).all())
        self.assertEqual(t.state.unique().tolist(), list(cd.CONTEXTS))
        old = cd.read(cd.WIDE / "compounds.csv")
        for name in cd.CONTEXTS:
            self.assertEqual(t[t.state.eq(name)].key.to_list(), ["blank", *old.key])


if __name__ == "__main__":
    unittest.main()
