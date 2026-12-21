"""Check identity, interpretation of coverage, rank denominators and fixed preference rule."""

import unittest
from decimal import Decimal

import numpy as np

from iteration_scope import local_imports

with local_imports():
    import resveratrol_variation as audit
    from resveratrol_variation import P, panel, score


class ResveratrolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = panel.frozen()
        cls.raw = panel.read(P / "all_scores.csv")
        cls.ranks = panel.read(P / "panel_ranks.csv")
        cls.info = panel.read(P / "diagnostics.csv")
        cls.gaps = score.checks(cls.ranks)

    def test_masses(self):
        e, p = panel.exposure()
        np.testing.assert_allclose(
            e.csf_nm, [1.971548, 20.525705, 27.697337, 40.867825], atol=1e-6
        )
        x = p.set_index("key").um
        self.assertAlmostEqual(x["3S_sodium_original"], 12.6 / 330.293)
        self.assertGreater(
            x["parent_culture_original"] / x["parent_csf_original"], 6300
        )
        self.assertAlmostEqual(
            x["parent_low_original"] + x["parent_high_original"],
            2 * x["parent_csf_original"],
        )
        self.assertAlmostEqual(x["parent_model_original"], 1.0)

    def test_same_forms(self):
        a = panel.molecules()
        for i, t in enumerate(panel.FORM):
            q = self.frame[self.frame.form.eq(t)]
            self.assertEqual(set(q.inchikey), {a[i]["InChIKey"]})
            self.assertEqual(len(set(q.smiles)), 2)
            for text in set(q.smiles):
                panel.verify(text, a[i])
        with self.assertRaises(ValueError):
            panel.verify(a[1]["SMILES"], a[2])
        swapped = a[0]["SMILES"].replace("/C=C/", "/C=C" + chr(92))
        with self.assertRaises(ValueError):
            panel.verify(swapped, a[0])

    def test_duplicates_are_alternate_spellings(self):
        main = self.frame[self.frame.setting.isin(panel.MAIN)]
        for _, q in main.groupby(["setting", "form"]):
            q = q.set_index("variant")
            self.assertNotEqual(q.reported_um["original"], q.reported_um["zeros"])
            self.assertEqual(len({Decimal(s.split()[0]) for s in q.reported_um}), 1)
            for key, col in [
                ("zeros", "reported_um"),
                ("neutral", "name"),
                ("equivalent", "smiles"),
            ]:
                self.assertEqual(
                    {
                        v
                        for v in ("reported_um", "name", "smiles")
                        if q.loc[key, v] != q.loc["original", v]
                    },
                    {col},
                )

    def test_conflicts_separate(self):
        t = panel.read(P / "conflicts.csv")
        self.assertNotIn("rank_min", t)
        self.assertEqual(len(t), 12)
        self.assertEqual(len(self.ranks), 58 * 6)
        self.assertFalse(set(t.key) & set(self.ranks.key))
        self.assertEqual(set(t.form), {"parent", "3G"})

    def test_limits_use_all_variants(self):
        self.assertEqual(len(self.gaps), 36)
        self.assertTrue(self.gaps.largest_change.ge(self.gaps.pair_change).all())
        with self.assertRaises(ValueError):
            score.checks(self.ranks.iloc[:-8])
        with self.assertRaises(ValueError):
            score.decide(self.gaps[self.gaps.method != score.MAIN])
        with self.assertRaises(ValueError):
            audit.changes(self.ranks, self.info[self.info.key != "parent_csf_zeros"])

    def test_decision(self):
        z = self.gaps.copy()
        z[["exceeds", "positive"]] = True
        self.assertTrue(score.decide(z).prefer.all())
        z.loc[
            (z.form == "3G") & (z.method == "adjusted_direct") & (z.setting == "10nM"),
            "positive",
        ] = False
        self.assertEqual(list(score.decide(z).prefer), [False, True])
        z.loc[
            (z.form == "3S") & (z.method == score.MAIN) & (z.setting == "10nM"),
            "exceeds",
        ] = False
        self.assertEqual(list(score.decide(z).prefer), [False, False])

    def test_missing_panel(self):
        ref = score.reference()
        with self.assertRaises(ValueError):
            score.compare(self.frame, self.raw.iloc[1:], ref)
        v = self.raw.copy()
        v.loc[v.key == "parent_model_original", score.MAIN] += 0.01
        with self.assertRaises(AssertionError):
            score.compare(self.frame, v, ref)

    def test_ties_move_as_interval(self):
        ref = score.reference().copy()
        keys = ref.index[ref.index != "CHEMBL165"]
        ref.loc[keys, score.MAIN] = ref.loc["CHEMBL165", score.MAIN]
        t = score.compare(self.frame, self.raw, ref)
        q = t[(t.key == "parent_model_original") & (t.method == score.MAIN)].iloc[0]
        self.assertEqual((q.rank_min, q.rank_max), (1, 52))

    def test_field_counts(self):
        t = audit.summarize(audit.changes(self.ranks, self.info))
        self.assertTrue(t.pairs.eq(8).all())
        self.assertTrue((t.decreased + t.increased <= t.pairs).all())
        d = t[t.method.eq(score.MAIN) & t.variant.eq("equivalent")].iloc[0]
        self.assertEqual(
            (d.decreased, d.min_tokens, d.max_tokens, d.median_rank_shift),
            (8, 2, 8, 31),
        )

    def test_position_checks(self):
        t = audit.positions(self.frame.merge(self.raw, on="key", validate="1:1"))
        q = t[t.method.eq(score.MAIN)]
        self.assertEqual(len(q), 6)
        x = q.merge(self.gaps, on=["setting", "method", "form"], validate="1:1")
        self.assertEqual(len(x), 6)
        for k in [*panel.VARIANTS, "min_gap", "max_gap", "ahead"]:
            np.testing.assert_array_equal(x[k + "_x"], x[k + "_y"])

    def test_exact_repeat_and_reference_agreement(self):
        import json

        lock = json.loads((P / "predictions.json").read_text())
        self.assertEqual(lock["runs_per_prompt"], 2)
        self.assertEqual(len(set(self.info.prompt_hash)), 244)
        self.assertEqual(set(self.info.state), set(panel.STATES))
        changes = audit.changes(self.ranks, self.info)
        self.assertTrue(changes.rank_min.between(1, 52).all())
        self.assertTrue(changes.token_change[changes.variant == "zeros"].eq(2).all())


if __name__ == "__main__":
    unittest.main()
