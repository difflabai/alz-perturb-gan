"""Mechanical checks for the fifth slot, independent from trial and assay labels."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import agreement_fit as f


class Selection(unittest.TestCase):
    def test_ties_and_backfill(self):
        idx = pd.Index([0, 1, 2, 3, 5, 7, 8, 10])
        stats = pd.DataFrame(
            {"votes": [6, 1, 1, 0, 1, 3, 3, 3], "points": [6, 1, 1, 0, 1, 7, 9, 9]},
            index=idx,
        )
        score = pd.Series([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 2.0], index=idx)
        base, votes, points, keep, novel = f.order(stats, score, {0, 8})
        self.assertEqual(votes[:4], [0, 8, 10, 7])
        self.assertEqual(points[:4], [8, 10, 7, 0])
        self.assertEqual(base[:5], [0, 1, 2, 3, 5])
        self.assertEqual(keep[:6], [0, 1, 2, 3, 10, 5])
        self.assertEqual(novel, [10, 7])
        self.assertEqual(f.order(stats, score, set(idx))[3:], (base, []))
        scores = f.transform(idx, keep)
        self.assertEqual(idx[np.argsort(-scores)].tolist(), keep)
        with self.assertRaises(ValueError):
            f.transform(idx, keep[:-1])

    def test_missing_or_damaged_proposals(self):
        q = pd.DataFrame(
            [
                (s, r, d, 5, 2, 4, 1, 3)
                for s in [22, 251]
                for r in range(1, 5)
                for d in range(24)
            ],
            columns=["seed", "round", "draw", *f.PICKS],
        )
        ix = pd.RangeIndex(8)
        a = f.tally(q, ix)
        self.assertEqual(tuple(a.loc[5]), (192, 960, 2, 4))
        self.assertEqual(tuple(a.loc[6]), (0, 0, 0, 0))
        for b in (q.iloc[1:], q.assign(pick2=5), q.assign(pick5=-1), q.assign(draw=2)):
            with self.assertRaises(ValueError):
                f.tally(b, ix)

    def test_one_slot(self):
        *_, _a, b = f.frozen()
        c = b[b.rule.isin([f.MAIN, f.RAW])]
        old = c[c.rule == f.RAW]
        new = c[c.rule == f.MAIN]
        self.assertEqual(len(new), 60)
        self.assertEqual(
            list(new[new.position <= 4].key), list(old[old.position <= 4].key)
        )
        g = f.table(f.P / "support.csv")
        v = f.table(f.P / "additional.csv.gz")
        keys = ["method", "fold", "fraction", "shuffled"]
        self.assertFalse(g.duplicated(keys).any())
        self.assertFalse(v.duplicated(keys + ["key"]).any())
        first = v[v.position == 1].merge(g, on=keys, validate="1:1")
        self.assertTrue((first.key == first.now).all())
        self.assertTrue((first.best_votes == first.votes).all())
        self.assertTrue((first.prior > 5).all())
        self.assertEqual(len(first), int(g.replaced.sum()))
        self.assertTrue((g.replaced == g.previous.ne(g.now)).all())
