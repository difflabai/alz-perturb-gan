"""Prevent accidental pooling of active comparisons or changes to equal budgets."""

import unittest

import numpy as np

from iteration_scope import local_imports

with local_imports():
    import comparators_rank as r


class TestRoster(unittest.TestCase):
    def test_protocol_alignment(self):
        review = r.prep.assignments()
        t, b, panel = r.prep.frozen()
        self.assertEqual(set(t.trial), set(review[review.design.ne("exclude")].trial))
        self.assertEqual(set(b.parent), set(r.prep.roster(t).parent))
        self.assertEqual(set(panel.key), set(b[b.molecule].parent))
        self.assertTrue(
            t[t.design.eq("head")].parent.ne(t[t.design.eq("head")].against).all()
        )
        self.assertFalse(
            t.trial.isin(r.read(r.prep.s.OUT / "protocols.csv").trial).any()
        )
        self.assertTrue(t.measure.str.len().gt(0).all())
        self.assertTrue(set(t.design) <= set(r.prep.DESIGNS + r.prep.OTHER))

    def test_one_per_parent(self):
        t, b, _ = r.prep.frozen()
        for panel in r.MAIN:
            for subset in r.SELECT:
                a = r.subpanel(t, b, panel, subset)
                self.assertTrue(a.parent.is_unique and a.trial.is_unique)
                self.assertTrue(set(a.trial) <= set(t[t.design.isin(r.ADDED)].trial))
                self.assertTrue(
                    a["molecule" if panel == "molecule" else "mapped"].all()
                )
                if subset == "new":
                    self.assertTrue(a.new.all())
                for v in a.itertuples():
                    g = t[
                        t.parent.eq(v.parent)
                        & t.design.isin([subset] if subset in r.ADDED else r.ADDED)
                    ]
                    best = min(zip(-g.enrolled, g.trial, strict=True))
                    self.assertEqual(best, (-v.enrolled, v.trial))

    def test_pair_equality(self):
        t, b, _ = r.prep.frozen()
        sel = t[t.design.eq("head")]
        for name in r.MOLECULE:
            b[name] = np.arange(len(b))
        a = r.pairs(t, b)
        self.assertEqual(set(a.trial), set(sel.trial))
        ok = a[a.available == True]
        self.assertTrue(ok[ok.method.eq("enrolled")].prediction.eq("tie").all())
        self.assertTrue(a[a.available == False].prediction.eq("unavailable").all())
        changed = sel.assign(parent=sel.against, against=sel.parent)
        rev = r.pairs(changed, b)
        self.assertEqual(
            list(rev.prediction),
            a.prediction.replace({"left": "right", "right": "left"}).tolist(),
        )

    def test_receipt_and_predictions(self):
        r.run(check=True)
        _arms, _pairs, lists, methods, coverage = r.frozen()
        for arm in coverage.itertuples():
            q = lists[lists.panel == arm.panel]
            if arm.k == 0:
                self.assertTrue(q.empty)
                continue
            self.assertEqual(int(methods[methods.panel == arm.panel].primary.sum()), 1)
            self.assertTrue(q.groupby("method").size().eq(arm.n).all())
            self.assertTrue(q.groupby("method").picked.sum().eq(arm.k).all())
            self.assertEqual(set(q.method), set(r.TITLES[arm.panel.split("-")[1]]))
            self.assertEqual(set(q.parent), set(arm.parents.split("|")))
