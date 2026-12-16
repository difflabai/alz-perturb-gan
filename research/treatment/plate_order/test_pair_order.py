"""Independent checks of the two-stage rank and repeat analysis."""

import json
import unittest

import numpy as np
import pandas as pd

from compare import RECHECK, RIDGE, accuracy, main_rules, reweight, series
from fit_pairs import remove_other_cells, replace_weights, transformations
from growth_check import matches
from matched import (
    ARCHIVE,
    HERE,
    LOW,
    TENS,
    UNIT,
    common,
    e,
    inventory,
    level_weights,
    order,
    read,
    round_dir,
    source,
    tables,
)


class MatchedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u = source()
        cls.inv, cls.lay = inventory(cls.u)
        cls.selected = read(HERE / "selected.csv")
        cls.g = read(HERE / "levels.csv")
        cls.r = read(HERE / "orders.csv")
        cls.methods = read(HERE / "yield.csv")
        cls.pairs = read(HERE / "pairs.csv.gz")
        cls.t = read(HERE / "panels.csv")
        cls.ids = {
            "copd": (428, 260, 297),
            "osteo": (158, 158, 92),
            "alz": (169, 31, 93),
        }[e.STUDY]

    def test_shared_plates_only(self):
        m = pd.DataFrame(
            {
                "key": list("ABCD"),
                "level": [1] * 4,
                "plates": [2, 2, 2, 2],
                "fold": [0, 0, 1, 0],
                "cluster": ["f", "g", "h", "f"],
            }
        )
        df = pd.DataFrame(
            [
                {"key": k, "level": 1, "rna_plate": p}
                for k in m.key
                for p in "a" + ("c" if k == "D" else "b")
            ]
        )
        self.assertEqual(common(m, df), {(0, 1): tuple(sorted("ab", key=order))})
        df.loc[df.rna_plate == "c", "rna_plate"] = "b"
        self.assertEqual(set(common(m, df)), {(0, 1), (1, 3)})
        df.loc[df.key == "B", "level"] = 2
        with self.assertRaises(ValueError):
            common(m, df)
        self.assertEqual(series("PBIOA023_A549_X1"), "PBIOA")

    def test_families(self):
        for key in [TENS, LOW]:
            a, b, c, _ = tables(key, self.u, self.inv)
            self.assertFalse(set(a.cluster) & set(b.cluster))
            self.assertEqual(len(c), 16)
            self.assertEqual(a.groupby("cluster").fold.nunique().max(), 1)
            self.assertEqual(set(a.fold), set(range(5)))
            self.assertEqual(set(b.fold), {-1})
            self.assertTrue((b.plates >= 2).all())

    def test_weight_each_drug(self):
        t = pd.DataFrame({"key": ["a", "a", "b", "c", "b", "d"]})
        ix, w = level_weights(t, [(0, 2), (0, 3), (1, 4)])
        np.testing.assert_allclose(
            np.bincount(ix.ravel(), weights=w.ravel(), minlength=6),
            [1 / 6, 1 / 6, 1 / 6, 1 / 3, 1 / 6, 0],
        )
        np.testing.assert_allclose(
            w, [[1 / 12, 1 / 6], [1 / 12, 1 / 3], [1 / 6, 1 / 6]]
        )

    def test_ties_and_opposite_order(self):
        pred = np.array([[1, 4, 1], [0, 5, 1]], float)
        ix = np.array([[0, 1]] * 4)
        y = np.array([[1, 2], [-1, 2], [0, 0], [0, 1]])
        scores = accuracy(pred, ix, y)
        np.testing.assert_array_equal(
            scores,
            [
                [1, 0, 0.5, 1, 1],
                [0.5, 0.5, 0.5, 0, 0.5],
                [0.5, 0.5, 0.5, 0.5, 0.5],
                [0.75, 0.25, 0.5, 0.5, 0.75],
            ],
        )
        np.testing.assert_array_equal(scores, accuracy(pred, ix[:, ::-1], -y))

    def test_family_weights(self):
        t = pd.DataFrame({"cluster": ["A", "B", "C"]})
        ix = np.array([[0, 1], [0, 2]])
        p = np.eye(2)
        x = reweight(t, ix, np.array([0.5, 0.5]), p, n=65)
        np.testing.assert_allclose(x.sum(axis=1), 1)
        t.loc[2, "cluster"] = "B"
        np.testing.assert_allclose(reweight(t, ix, np.array([0.5, 0.5]), p, n=65), 0.5)
        t.loc[1, "cluster"] = "A"
        with self.assertRaises(ValueError):
            reweight(t, ix, np.array([0.5, 0.5]), p, n=65)

    def test_pairs_and_distinct_chemistry(self):
        for task, q in self.pairs.groupby("task"):
            fam = self.u.set_index("key").cluster.to_dict()
            self.assertTrue((q.left < q.right).all())
            self.assertFalse((q.left.map(fam) == q.right.map(fam)).any())
            self.assertFalse(q.duplicated(["left", "right", "level"]).any())
            self.assertAlmostEqual(q.mass.sum(), 1)
            t = self.t[(self.t.task == task) & (self.t.scope == "all")].iloc[0]
            self.assertEqual(len(q), t.pairs)
            self.assertEqual(len(set(q.left) | set(q.right)), t.drugs)
            self.assertAlmostEqual(
                np.sum(q.mass * (0.5 + 0.5 * np.sign(q.one) * np.sign(q.later))),
                float(t.first_agrees),
            )

    def test_all_shared_ids(self):
        known = {k: set(v.rna_plate) for k, v in self.lay.groupby(UNIT)}
        for r in self.pairs.itertuples():
            shared = known[r.left, r.level] & known[r.right, r.level]
            self.assertEqual([r.first, *r.others.split("|")], sorted(shared, key=order))
            self.assertGreater(len(shared), 1)
            self.assertEqual(r.mixed, len(set(map(series, shared))) > 1)

    def test_ten(self):
        for task, n in zip([TENS, LOW, ARCHIVE], self.ids, strict=True):
            selected = self.selected[self.selected.task == task]
            self.assertEqual(len(selected), n)
            self.assertEqual(selected.key.nunique(), n)
            p = json.loads((round_dir(task) / "picks.json").read_text())
            r = self.methods[self.methods.task == task].set_index("method")
            self.assertEqual(set(r.index), set(p))
            self.assertEqual(len(main_rules(p)), 2)
            for name, t in p.items():
                self.assertEqual(len(set(t)), 10)
                self.assertEqual(r.loc[name, "unknown"], 0)
                self.assertEqual(
                    r.loc[name, "hit"], selected[selected.key.isin(t)].hit.sum()
                )
                self.assertEqual(
                    r.loc[name, "hit"],
                    r.loc[name, ["clear", "warning", "unknown_growth"]].sum(),
                )
            self.assertEqual(
                set(read(round_dir(task) / "outcomes.csv").id), set(selected.key)
            )
            if task == LOW:
                highest = self.g[self.g.task == task].groupby("key")["level"].max()
                pd.testing.assert_series_equal(
                    highest, selected.set_index("key")["level"].sort_index()
                )

    def test_growth(self):
        audit = read(HERE / "shared_growth.csv")
        self.assertTrue((audit.high >= 2 * audit.low).all())
        self.assertTrue((audit.high <= audit.limit).all())
        self.assertTrue(
            ((audit.high_growth_uM == audit.low_growth_uM) == audit.same_growth).all()
        )
        self.assertFalse(any(audit.both_repeat & ~audit.same_growth))
        self.assertEqual(audit.both_repeat.sum(), int(e.STUDY == "osteo"))
        if e.STUDY == "osteo":
            row = audit[audit.both_repeat].iloc[0]
            self.assertEqual(
                (row["name"], row.low_growth_uM, row.high_growth_uM),
                ("pralatrexate", 0.625, 0.625),
            )
        self.assertEqual(
            len(self.g[(self.g.task == LOW) & (self.g.covered == "True")]),
            {"osteo": 346, "copd": 522, "alz": 33}[e.STUDY],
        )

    def test_close_growth(self):
        df = pd.DataFrame(
            [
                {
                    "key": "ABC",
                    "name": "test",
                    "limit": 2.0,
                    "anchor": p,
                    "level": d,
                    "hit": True,
                }
                for d, p in [(1, 0.8), (2, 2), (1.5, 1)]
            ]
        )
        checks = list(matches(df))
        self.assertEqual(len(checks), 1)
        self.assertTrue(checks[0]["both_clear_separate"])
        self.assertTrue(checks[0]["within_1.25"])

    def test_per_drug(self):
        t = read(HERE / "per_drug.csv")
        for panel, m in t.groupby("task"):
            for method in [
                RECHECK,
                RIDGE,
                *main_rules(self.r[self.r.task == panel].method.unique()),
            ]:
                observed = self.r[
                    (self.r.task == panel)
                    & (self.r.scope == "all")
                    & (self.r.method == method)
                ].iloc[0]
                self.assertAlmostEqual(
                    m[method].astype(float).mean(), observed.agreement
                )
            self.assertEqual(
                m.pairs.sum(), 2 * len(self.pairs[self.pairs.task == panel])
            )
        self.assertTrue(self.r.agreement.between(0.0, 1.0).all())
        self.assertTrue((self.r.low <= self.r.high).all())
        self.assertTrue((self.r[self.r.method == "Constant"].agreement == 0.5).all())

    def test_replacements(self):
        x = np.arange(16, dtype=float)
        w = x[::-1]
        for t in (TENS, LOW):
            self.assertAlmostEqual(transformations(t, x) @ w, x @ replace_weights(t, w))
            self.assertAlmostEqual(
                transformations(t, x)[6 if t == TENS else 14], 5 if t == TENS else 13
            )
            self.assertEqual(
                np.count_nonzero(remove_other_cells(t, x)), 8 if t == TENS else 9
            )

    def test_failures(self):
        f = json.loads((HERE / "failures.json").read_text())
        self.assertEqual(
            [r["reason"] for r in f],
            ["Numerical failure at step 10", "Numerical failure at step 121"]
            if e.STUDY == "copd"
            else [],
        )
        self.assertTrue(all(s["task"] == TENS and s["order"] == "original" for s in f))
        logs = read(HERE / "curve.csv")
        self.assertEqual(
            len(logs[logs.method.str.startswith("ParticleGAN for pairs")]), 12
        )
        self.assertEqual(len(read(HERE / "examples.csv")), 4 * 24)


if __name__ == "__main__":
    unittest.main()
