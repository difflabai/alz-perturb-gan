"""Pair choice, sign and reproducibility tests independent of the household survey."""

import itertools
import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_rank as r
require_local(r)
p = r.panel
i = r.inf


class Choices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = p.expand(r.read(r.P / "molecules.csv"))

    def test_panel(self):
        x = self.x
        self.assertEqual(len(x), 72)
        self.assertTrue(x.key.is_unique)
        self.assertEqual(len(x.smiles.unique()), 12)
        self.assertEqual(len(x.drug.unique()), 12)
        self.assertTrue((x[x.tag == "neutral"].name == "Compound").all())
        for _, g in x.groupby("parent"):
            self.assertEqual(g.smiles.nunique(), 1)
            self.assertEqual(g.name.nunique(), 2)
            self.assertEqual(set(g.um), {1, 0.1, 0.01})
            self.assertEqual(len(g), 6)
        self.assertEqual(set(p.SURVEY), set(itertools.chain(*r.PAIRS)))
        self.assertEqual(len(r.PAIRS), 15)
        self.assertEqual(set(r.PRIMARY), {p.PRIOR, "lisinopril"})

    def test_tie(self):
        for x in (r.EPS, 0, -r.EPS):
            self.assertEqual(r.winner("a", "b", x), "tie")
        self.assertEqual(r.winner("a", "b", 2 * r.EPS), "a")
        self.assertEqual(r.winner("b", "a", -2 * r.EPS), "a")
        with self.assertRaises(ValueError):
            r.winner("b", "a", np.nan)
        with self.assertRaises(ValueError):
            r.winner("a", "a", 1)

    def test_direction(self):
        g = np.random.default_rng(91)
        x = self.x
        t = {
            u: pd.DataFrame(g.normal(size=(33, len(i.PROFILES))), columns=i.PROFILES)
            for u in i.TYPES
        }

        def mock():
            x = g.exponential(size=(73, 5, 33))
            x /= x.sum(axis=-1, keepdims=True)
            return x

        v = {u: {s: mock() for s in i.STATES} for u in i.TYPES}
        out = r.scores(x, t, v)
        for profile in i.PROFILES:
            results = []
            for u in i.TYPES:
                s = t[u][profile].to_numpy()
                vec = (
                    v[u][profile][1, 0]
                    - v[u][profile][1, 1]
                    - (v[u][profile][0, 0] - v[u][profile][0, 1])
                )
                ans = (
                    vec
                    @ s
                    / np.linalg.norm(vec)
                    / np.linalg.norm(s)
                    * (1 if u == "formation" else -1)
                )
                if len(i.TYPES) > 1:
                    self.assertAlmostEqual(out.at[0, profile + "_" + u], ans)
                results.append(ans)
            self.assertAlmostEqual(
                out.at[0, profile + "_balanced"], sum(results) / len(results)
            )
        ranks = r.ranked(out)
        calls = pd.DataFrame(r.calls(ranks))
        score = pd.DataFrame(r.agreement(calls))
        n = len(r.METHODS) * len(i.PROFILES)
        self.assertEqual(len(score), n * 66)
        self.assertEqual(score.primary.sum(), n)
        self.assertEqual(score.survey.sum(), n * 15)
        self.assertTrue((score.stable == (score.agreement == 6)).all())
        with self.assertRaises(ValueError):
            r.ranked(out.iloc[:-1])
        with self.assertRaises(ValueError):
            list(r.agreement(calls.iloc[1:]))
        with self.assertRaises(ValueError):
            list(r.calls(pd.concat([ranks, ranks])))

    def test_prior_overlap(self):
        # Rebuild the available prior panel without using any trial outcomes.
        tissue, keys, v, _ = i.context()
        active = self.x[
            (self.x.level == 1000) & (self.x.tag == "named") & self.x.parent.isin(keys)
        ].reset_index(drop=True)
        self.assertEqual(len(active), {"osteo": 5, "copd": 1, "alz": 0}[i.D])
        if not len(active):
            return
        selected = [0, *[keys.index(k) for k in active.parent]]
        blocks = {k: {s: b[selected] for s, b in q.items()} for k, q in v.items()}
        z = r.scores(active, tissue, blocks)
        checks = r.verify_prior(z)
        self.assertEqual(len(checks), len(active) * len(r.METHODS) * len(i.PROFILES))
        with self.assertRaises(ValueError):
            r.verify_prior(z.assign(generated_balanced=2.0))

    @unittest.skipUnless(i.RECEIPT.exists(), "Pending all model calls")
    def test_locked(self):
        r.run(True)
        files = r.frozen()
        self.assertTrue(
            files["calls"].survey.sum()
            == len(r.PAIRS) * len(r.METHODS) * len(i.PROFILES) * 6
        )


if __name__ == "__main__":
    unittest.main()
