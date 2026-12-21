"""Numerical and family-withholding checks for the wider reverse search."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import expanded_eval as grade
    import expanded_infer as e
    import expanded_rank as r
require_local(e, r, grade)


class ExpansionTests(unittest.TestCase):
    def test_signed_zero_and_direction(self):
        x = np.array([[1.0, 2.0, -1.0], [2.0, 4.0, 3.0]])
        y = e.signed(x)
        np.testing.assert_allclose(e.signed(x[::-1]), -y)
        np.testing.assert_allclose(e.signed(x + np.array([8, -5, 45])), y)
        np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1)
        with self.assertRaises(ValueError):
            e.signed(x[:1])
        with self.assertRaises(ValueError):
            e.signed(x[[0, 0]])

    @staticmethod
    def tiny():
        w = {}
        for i in range(2):
            key = f"model.encoder.{i}."
            w[key + "0.weight"] = torch.eye(4)
            w[key + "0.bias"] = torch.zeros(4)
            for k, vec in zip(
                ["running_mean", "running_var", "weight", "bias"],
                [0, 1, 1, 0],
                strict=True,
            ):
                w[key + "1.0." + k] = torch.full((4,), float(vec))
        w["model.final_layer.weight"] = torch.eye(4)
        w["model.final_layer.bias"] = torch.ones(4)
        return w

    def test_hidden_layers_exact(self):
        w = self.tiny()
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0]])
        a, b, y = e.hidden(w, x)
        self.assertTrue(torch.equal(e.net.forward(w, x), y))
        self.assertTrue((a >= 0).all() and (b >= 0).all())
        for z in [a, b, y]:
            np.testing.assert_allclose(
                e.signed(z.numpy()), x[:1].numpy() / np.sqrt(30.0), atol=1e-6
            )

    def test_identity_panel(self):
        w = self.tiny()
        x = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]], dtype=np.float32)
        # Expand to the coverage requirement and project onto the toy model's four inputs.
        with self.assertRaises(ValueError):
            e.agreement(x, x, np.ones(4, bool), [w] * 3)
        n = 978
        y = np.random.default_rng(1040).normal(size=(4, n)).astype(np.float32)
        w["model.encoder.0.0.weight"] = torch.eye(4, n)
        z, p = e.agreement(y, y, np.ones(n, bool), [w] * 3)
        np.testing.assert_array_equal(np.sort(p), np.arange(n))
        for level in [
            "first",
            "second",
            "output",
            "landmark",
            "model1",
            "model2",
            "model3",
        ]:
            np.testing.assert_allclose(z[level].diagonal(), np.ones(4), atol=1e-6)
        left = y[:, p[:4]]
        right = y[:, :4]
        ref = (
            left
            @ right.T
            / np.outer(np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1))
        )
        np.testing.assert_allclose(z["shuffled"], ref, atol=1e-6)
        self.assertGreater(np.abs(z["shuffled"] - z["second"]).max(), 1e-3)

    def test_gene_identity(self):
        names = ["G" + str(j) for j in range(976)]
        df = pd.DataFrame(
            [np.linspace(-1, 1, 978)], columns=names + ["DMAC2L", "DIPK1A"]
        )
        order = pd.Index(names + ["FAM69A", "ATP5S"])
        a, receipt = e.profile_rows(df, order)
        b, trace = e.profile_rows(df[df.columns[::-1]], order)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(receipt["matched"], 978)
        self.assertEqual(receipt, trace)
        with self.assertRaises(ValueError):
            e.profile_rows(df.rename(columns={"DIPK1A": "UNKNOWN"}), order)

    def test_no_target_family_in_mean_or_regression(self):
        rng = np.random.default_rng(45)
        x = rng.normal(size=(9, 4))
        k = x @ x.T
        obs = rng.normal(size=(9, 3))
        t = np.arange(7)
        q = np.arange(9)
        g = np.array(list("aabbcdexb"))
        m, a = r.reference_means(obs, t, q, g)
        z = r.c.fit.ridge_blocks(k, t, q, g, obs)
        for i in q:
            good = t[g[t] != g[i]]
            naive = (
                r.c.roster.kernels.ridge(k[np.ix_(good, good)], k[np.ix_([i], good)])
                @ obs[good]
            )
            np.testing.assert_allclose(naive[0], z[i], atol=1e-10)
            np.testing.assert_allclose(m[i], obs[good].mean(0))
            self.assertEqual(a[i], len(good))
        obs[g == "b"] = np.nan
        test = r.c.fit.ridge_blocks(k, t, q[g == "b"], g, obs)
        np.testing.assert_allclose(test, z[g == "b"], atol=1e-11)

    def test_full_pipeline_fill_only_missing(self):
        v = pd.DataFrame(
            {"key": list("abcdefghij"), "family": list("abcdefghab"), "test": True}
        )
        rng = np.random.default_rng(8)
        x = pd.DataFrame(
            rng.normal(size=(9, len(r.COLUMNS))), columns=r.COLUMNS, index=v.key[:9]
        )
        ref = {mode: rng.normal(size=(10, 3)) for mode in r.MODES}
        with (
            patch.object(r.c.fit, "eligible", lambda v: np.ones(len(v), bool)),
            patch.object(r, "FRACTIONS", (1.0,)),
        ):
            (z,) = r.regression(
                v, np.eye(len(v)), ref, np.array(list("abcdefgh")), x, False
            )
        self.assertEqual(z.measured.sum(), 9)
        filled = r.fill(x, z)
        np.testing.assert_allclose(filled.loc[x.index], x)
        np.testing.assert_allclose(
            filled.loc["j"].to_numpy(), z.loc["j", r.COLUMNS].to_numpy(float)
        )
        with self.assertRaises(ValueError):
            r.fill(x.iloc[:-1], z)

    def test_paired_selection_and_shared_unknown(self):
        z = pd.DataFrame(
            {
                "key": list("acbdef"),
                "family": list("aabdef"),
                "block": "lab",
                "id": list("acbdef"),
                "name": "sample",
            }
        )
        p = r.before.selected(z, {"same": pd.Series([5, 4, 3, 2, 1, 1])}, "all", 5)
        self.assertEqual(p.sort_values("rank").key.tolist(), list("acbdef"))
        self.assertEqual(p.tied.iloc[0], 2)
        p["outcome"] = ["unknown", "fail", "fail", "fail", "pass", "unknown"]
        out = grade.source.compare(p.iloc[:5], p.iloc[[0, 1, 2, 3, 5]])
        self.assertEqual(
            (out["gain"], out["worst"], out["best"], out["shared"]), (1, 0, 1, 4)
        )

    def test_controls(self):
        ids = [r.MAIN, *r.CONTROLS]
        tab = pd.DataFrame(
            {
                "panel": "all",
                "fraction": 1,
                "k": 5,
                "method": ids,
                "families": 2,
                "adverse": 1,
            }
        )
        b = pd.DataFrame(
            {
                "panel": "all",
                "method": ids,
                "k": 5,
                "worst": 2,
                "gain": 2,
                "lower": 0.01,
            }
        )
        b.loc[len(b)] = ["near", r.EARLIER, 5, 0, 0, 0]
        self.assertTrue(grade.decision(tab, b)["retest"])
        for column, value in [("lower", 0), ("worst", 1)]:
            bad = b.copy()
            bad.loc[bad.method.eq(r.PMIX), column] = value
            self.assertFalse(grade.decision(tab, bad)["retest"])
        tab.loc[tab.method.eq(r.MAIN), "adverse"] = 2
        self.assertFalse(grade.decision(tab, b)["retest"])


if __name__ == "__main__":
    unittest.main()
