"""Safeguards for family splits, missing targets, estimation and complete forecasts."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import target_evaluate as e
require_local(e)
p, t, m = e.p, e.p.t, e.p.m
a, D, P = m.a, m.D, m.P


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = m.freeze()

    def test_coverage(self):
        x = self.df
        self.assertEqual(
            (len(x), x.key.nunique(), sum(x.structure), sum(x.covered & ~x.structure)),
            m.N,
        )
        self.assertEqual(
            (sum(x.covered), x[x.covered].key.nunique(), x.family.nunique()),
            {"copd": (45, 18, 10), "osteo": (14, 11, 5), "alz": (31, 22, 16)}[D],
        )
        for c in m.INPUTS:
            self.assertTrue(x[c].isna().equals(~x.covered))
        self.assertEqual(
            set(x.loc[~x.covered & ~x.structure, "drug"]),
            {
                "copd": {"benralizumab", "tezepelumab"},
                "osteo": set(),
                "alz": {"sodium_oligomannate"},
            }[D],
        )

    def test_genes(self):
        diff = a.read(m.DELTA).set_index("gene")
        for r in self.df.drop_duplicates("key").itertuples():
            sig = set(r.targets.split("|")) & set(diff.index)
            self.assertEqual(sig, set(filter(None, r.used.split("|"))))
            if sig:
                for col in m.INPUTS:
                    self.assertAlmostEqual(
                        getattr(r, col),
                        sum(abs(diff.loc[g, col]) for g in sig) / len(sig),
                        places=12,
                    )
        k, g = {
            "copd": ("dupilumab", "IL4R"),
            "osteo": ("denosumab", "TNFSF11"),
            "alz": ("donanemab", "APP"),
        }[D]
        self.assertEqual(set(self.df.loc[self.df.drug.eq(k), "used"]), {g})

    def test_group(self):
        x = self.df
        for col in ("key", "trial", "family"):
            self.assertEqual(x.groupby(col).fold.nunique().max(), 1)
        for attr in ("prior", "bone"):
            counts = x.loc[x[attr].ne("")].groupby(attr).family.nunique()
            self.assertTrue(counts.le(1).all())
        g = x.assign(gene=x.targets.str.split("|")).explode("gene")
        self.assertTrue(g[g.gene.ne("")].groupby("gene").family.nunique().eq(1).all())
        for names in m.GROUPS:
            self.assertLessEqual(x.loc[x.drug.isin(names)].family.nunique(), 1)

    def test_splits(self):
        x = self.df
        for k in range(m.K):
            tr, ho = m.split(x, k)
            self.assertNotIn("y", ho)
            for c in ("key", "family", "trial"):
                self.assertFalse(set(tr[c]) & set(ho[c]))
            small, q = m.split(x, k, True)
            pd.testing.assert_frame_equal(ho, q)
            self.assertEqual(small.key.nunique(), (tr.key.nunique() + 1) // 2)
            self.assertTrue(set(small.trial) <= set(tr.trial))
            self.assertNotIn("NCT00089674", set(tr.trial))

    def test_held_does_not_affect_fit(self):
        tr, ho = m.split(self.df, 0)
        one = t.encode(tr, ho, "generated")
        alt = ho.copy()
        alt["x"] += 410.0
        alt["generated"] *= 170
        two = t.encode(tr, alt, "generated")
        for c in ("z", "w", "sd", "center"):
            np.testing.assert_array_equal(one[c], two[c])
        self.assertFalse(np.array_equal(one["query"], two["query"]))
        with self.assertRaises(ValueError):
            t.encode(tr, ho.assign(y=0), "generated")
        with self.assertRaises(ValueError):
            t.encode(tr, ho.assign(family=tr.family.iloc[0]), "direct")

    def test_rotation(self):
        tr, ho = m.split(self.df, 0)
        source = t.encode(tr, ho, "generated")
        alt = t.encode(tr, ho, "generated", True)
        self.assertEqual(source["center"], alt["center"])
        self.assertNotEqual(source["z"].tobytes(), alt["z"].tobytes())
        np.testing.assert_allclose(
            source["query"] * source["sd"][:-1], alt["query"] * alt["sd"][:-1]
        )
        np.testing.assert_array_equal(source["z"][:, [0, -1]], alt["z"][:, [0, -1]])

    def test_equal_drug_weights(self):
        for k in range(m.K):
            tr, _, z = t.inputs(self.df, "clinical", k)
            w = pd.Series(z["w"][: len(tr)] * 2, index=tr.index)
            np.testing.assert_allclose(w.groupby(tr.key).sum(), 1 / tr.key.nunique())
            np.testing.assert_allclose(z["w"] @ z["z"] ** 2, 1)
            np.testing.assert_array_equal(z["z"][: len(tr)], -z["z"][len(tr) :])

    def test_missing(self):
        tr, ho = m.split(self.df, 0)
        tr = tr.assign(generated=np.nan, covered=False)
        z = t.encode(tr, ho, "generated")
        self.assertTrue(z["fallback"])
        np.testing.assert_array_equal(z["z"], t.encode(tr, ho, None)["z"])
        with self.assertRaises(ValueError):
            t.encode(tr.assign(covered=True), ho, "generated")

    def test_gives_zero_change_at_zero(self):
        tr, ho = m.split(self.df, 0)
        for c in (None, *m.INPUTS):
            z = t.encode(tr, ho.assign(x=0.0), c)
            np.testing.assert_array_equal(p.line(z)[0], np.zeros(len(ho)))
            if c:
                with self.assertRaises(ValueError):
                    p.line(z, z["z"])

    def test_known_formula(self):
        tr, ho = m.split(self.df, 0)
        z = t.encode(tr, ho, None)
        weights = 1 / tr.groupby("key").x.transform("size")
        slope = (weights * tr.x * tr.y).sum() / (weights * tr.x**2).sum()
        np.testing.assert_allclose(p.line(z)[0], slope * ho.x)
        z = t.encode(tr, ho, "generated")
        self.assertEqual(len(z["sd"]), 3)
        A = z["z"][:, :2] * np.sqrt(z["w"])[:, None]
        y = z["z"][:, -1] * np.sqrt(z["w"])
        b = np.linalg.lstsq(np.vstack([A, [0, 1]]), np.append(y, 0.0), rcond=None)[0]
        np.testing.assert_allclose(p.line(z)[0], (z["query"] @ b) * z["sd"][-1])

    def test_fallback_policy(self):
        q = self.df.iloc[:2][m.ID].assign(
            covered=[False, True], seed=p.SEEDS[0], step=p.FINAL
        )
        v = pd.concat(
            [q.assign(arm="clinical", raw=2.0), q.assign(arm="target", raw=9.0)]
        )
        z = p.policy(v)
        self.assertEqual(list(z.loc[z.arm.eq("target"), "value"]), [2.0, 9.0])
        self.assertTrue(p.combine(z)["mean"].isna().all())
        with self.assertRaises(ValueError):
            p.policy(pd.concat([v, v]))
        with self.assertRaises(ValueError):
            p.combine(z.assign(seed=99))

    def test_loss(self):
        x = pd.DataFrame({"key": ["x", "x", "y"], "y": [0, 2, 4], "test": [0, 0, 0]})
        self.assertAlmostEqual(e.metrics(x, ["test"])["test"], 2.5)
        x.loc[0, "test"] = np.nan
        self.assertTrue(np.isnan(e.metrics(x, ["test"])["test"]))
        errors = {k: 1.0 for k in e.ALL}
        self.assertFalse(e.better(errors))
        errors["target"] = 0.90
        self.assertTrue(e.better(errors, 0.10))
        errors["rotated"] = np.nan
        self.assertFalse(e.better(errors))

    def test_extension(self):
        all_trials = []
        for k in range(m.K):
            tr, ho = m.split(self.df, k)
            q = p.extend(ho, k)
            self.assertNotIn("y", q)
            self.assertFalse(set(q.key) & set(tr.key))
            self.assertFalse(set(q.family) & set(tr.family))
            all_trials.extend(q.trial)
        self.assertEqual(len(all_trials), len(set(all_trials)))
        self.assertEqual(
            set(all_trials) - set(self.df.trial),
            {"NCT00089674"} if D == "osteo" else set(),
        )

    @unittest.skipUnless(p.LOCK.exists(), "Before forecast lock")
    def test_seed_values_by_trial(self):
        z = p.frozen()
        z["individual"] = z["individual"].iloc[::-1].reset_index(drop=True)
        z["baselines"] = (
            z["baselines"].sample(frac=1, random_state=11).reset_index(drop=True)
        )
        wide, _ = e.predictions(z, self.df)
        final = (
            z["individual"]
            .loc[z["individual"].step.eq(p.FINAL)]
            .set_index(["trial", "arm", "seed"])
            .value
        )
        for seed in p.SEEDS:
            for arm in e.ARMS:
                expected = [
                    final.get((trial, arm, seed), np.nan) for trial in wide.trial
                ]
                np.testing.assert_array_equal(wide[f"{arm}_{seed}"], expected)
        z["individual"].loc[z["individual"].step.eq(p.FINAL), "value"] += 1
        with self.assertRaises(AssertionError):
            e.predictions(z, self.df)

    @unittest.skipUnless(p.LOCK.exists(), "Before forecast lock")
    def test_summary_follows_individual_files(self):
        z = p.frozen()
        wide, join = e.predictions(z, self.df)
        primary = wide[wide.covered & ~wide.external]
        reports, summary = e.analysis(wide, join, z["runs"])
        self.assertEqual(summary["fallback_runs"], int(z["runs"].fallback.sum()))
        seeds = reports[e.REPORT.index("by_seed")].set_index("seed")
        for seed in p.SEEDS:
            for arm in set(e.ARMS) & set(e.ALL):
                tab = z["individual"]
                test = tab[tab.step.eq(p.FINAL) & tab.seed.eq(seed) & tab.arm.eq(arm)]
                q = primary[["trial", "y", "key"]].merge(
                    test[["trial", "value"]], on="trial", how="left", validate="1:1"
                )
                expected = (
                    np.nan
                    if q.value.isna().any()
                    else (q.value - q.y).abs().groupby(q.key).mean().mean()
                )
                np.testing.assert_allclose(
                    seeds.at[seed, arm], expected, equal_nan=True
                )

    @unittest.skipUnless(e.LOCK.exists(), "Before evaluation")
    def test_records(self):
        z = p.frozen()
        for df in z.values():
            self.assertNotIn("y", df)
        self.assertEqual(len(z["runs"]), len(t.JOBS))
        n = sum(
            sum(
                i < (int(r.failed_at) if r.status != "ok" else p.FINAL + 1)
                for i in p.f.STEPS
            )
            for r in z["runs"].itertuples()
        )
        self.assertEqual(len(z["history"]), n)
        e.run(True)


if __name__ == "__main__":
    unittest.main()
