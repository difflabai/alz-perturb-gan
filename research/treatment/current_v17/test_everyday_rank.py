"""Check that each list uses only the stated trials and inference."""

import json
import unittest

import numpy as np
import pandas as pd

import everyday_infer as f
import everyday_rank as r
from everyday_screen import N_KEEP, OUT, D, read


class Registered(unittest.TestCase):
    def test_sign(self):
        disease = np.array([1.0, -2.0, 1.0])
        other = np.array([1.0, 0.0, -1.0])
        y = np.stack([other, -disease, 2 * disease])
        np.testing.assert_allclose(r.cosine(y, disease), [0, 1, -1], atol=1e-12)
        np.testing.assert_allclose(
            r.cosine(y + 7, disease + 3, True), [0, 1, -1], atol=1e-12
        )
        with self.assertRaises(ValueError):
            r.cosine(np.zeros_like(y), disease)
        with self.assertRaises(ValueError):
            r.cosine(y, np.ones_like(disease), True)
        c = pd.DataFrame({"parent": ["c", "a", "b"], "p": [0, 1, 1]})
        self.assertEqual(r.ranking(c, "p"), ["a", "b", "c"])
        with self.assertRaises(ValueError):
            r.ranking(pd.concat([c, c]), "p")

    def test_trial_choice(self):
        rows = read(OUT / "protocols.csv")
        self.assertEqual(rows.trial.nunique(), N_KEEP[D])
        self.assertEqual(len(rows), N_KEEP[D])
        for col in ("active", "control"):
            self.assertTrue(rows[col].between(1, rows.arms).all())
        self.assertFalse((rows.active == rows.control).any())
        self.assertTrue(rows.protocol_sha256.str.fullmatch("[a-f0-9]{64}").all())
        rows["identity"] = rows.parent.where(
            rows.parent != "unresolved", "unknown_" + rows.drug
        )
        winners = rows.sort_values(
            ["enrolled", "trial"], ascending=[False, True]
        ).drop_duplicates("identity")
        self.assertCountEqual(winners.trial, rows.loc[rows.selected, "trial"])
        eligible = read(OUT / "targets.csv")
        self.assertEqual(
            dict(zip(eligible.drug, eligible.trial)),
            dict(zip(winners.drug, winners.trial)),
        )
        missing = eligible.parent.eq("unresolved")
        self.assertTrue(eligible.loc[~missing, "parent"].is_unique)
        self.assertFalse(
            (eligible.loc[missing, "mapped"] | eligible.loc[missing, "molecule"]).any()
        )
        self.assertTrue(
            (eligible[~eligible.mapped][["direct", "projected", "generated"]] == 0)
            .all()
            .all()
        )
        small = read(OUT / "panel.csv")
        self.assertCountEqual(small.key, eligible.loc[eligible.molecule, "parent"])
        self.assertTrue(small.key.is_unique)

    def test_frozen_inputs(self):
        panel, tissue, blood = f.tables()
        values = f.frozen()
        prev, _, old = f.bf.frozen()
        self.assertTrue(prev.equals(blood))
        for key in f.BLOOD:
            np.testing.assert_array_equal(values[key][0], old[key][-1])
        raw = read(OUT / "scores.csv").set_index("parent").loc[panel.key]
        for key in ("generated", "direct", "projected"):
            v = tissue[key].values
            for out, (a, b) in zip(
                raw["gene_" + key],
                [(row, values[key][0]) for row in values[key][1:]],
                strict=True,
            ):
                self.assertAlmostEqual(
                    out,
                    np.dot(b - a, v) / (np.linalg.norm(a - b) * np.linalg.norm(v)),
                    10,
                )

    def test_all_choices(self):
        scores = r.frozen()
        methods = read(OUT / "methods.csv")
        self.assertEqual(len(methods[methods.primary]), 2)
        for panel, group in scores.groupby("panel"):
            meta = methods[methods.panel == panel].set_index(
                "method", verify_integrity=True
            )
            roster = read(OUT / "targets.csv")
            ref = roster[roster.mapped if panel == "target" else roster.molecule]
            n = min(r.BUDGET, len(ref) // 2)
            self.assertEqual(meta[meta.primary].index.item(), r.MAIN[panel])
            self.assertFalse(meta.loc[r.MAIN[panel], "baseline"])
            self.assertCountEqual(group.method.unique(), meta.index)
            lists = json.loads((r.manifest(panel) / "picks.json").read_text())
            self.assertCountEqual(lists.keys(), meta.name)
            for key, frame in group.groupby("method"):
                self.assertCountEqual(frame.trial, ref.trial)
                self.assertCountEqual(frame.parent, ref.parent)
                self.assertEqual(meta.loc[key, "k"], n)
                self.assertEqual(frame["rank"].tolist(), list(range(1, len(ref) + 1)))
                pick = frame[frame.picked].parent.tolist()
                self.assertEqual(pick, frame.head(n).parent.tolist())
                self.assertEqual(pick, lists[meta.loc[key, "name"]])
                self.assertTrue(frame.score.is_monotonic_decreasing)


if __name__ == "__main__":
    unittest.main()
