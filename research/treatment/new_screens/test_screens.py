"""Checks for chemical identity, plate independence, missingness and equal comparison."""

import json
import unittest

import numpy as np
import pandas as pd

from common import HERE, read
from design import alternatives, match_panel, proposals
from display import counts
from lookup import lookup
from measure import verify
from scores import cosine, reduce_vectors
from summary import levels


class Screens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify()
        cls.x = levels()
        cls.p = read("comparisons.csv.gz")
        cls.w = read("samples.csv.gz")

    def test_gap(self):
        tab = lookup()
        self.assertTrue(tab.key.is_unique)
        self.assertEqual(counts()[1], tab.missing_before.sum())
        self.assertFalse(self.p.loc[self.p.rule.eq("lower"), "pass_direct"].any())
        paired = self.p[self.p.panel.eq("paired") & self.p.rule.eq("lower")]
        self.assertFalse(paired.same_level.any())
        self.assertEqual(paired.complete.sum(), tab.two_levels_in_both.sum())
        self.assertFalse((tab.two_levels_in_both & ~tab.two_levels_in_one_screen).any())
        self.assertFalse((tab.two_levels_in_both & ~tab.both_if_rounding_allowed).any())

    def test_identity(self):
        self.assertFalse(self.w.duplicated(["site", "plate", "well"]).any())
        used = self.w[self.w.stage.isin(["development", "listed"])]
        self.assertFalse(used.qc.eq("caution").any())
        self.assertEqual(used.groupby(["site", "stock"]).dtxsid.nunique().max(), 1)
        self.assertFalse(
            set(self.x.family) & set(used[used.stage.eq("development")].family)
        )
        self.assertFalse(set(self.x.key) & set(self.w[self.w.stage.eq("held")].key))
        self.assertEqual(sum(self.w.role.eq("control") & self.w.reason.eq("")), 1477)
        self.assertTrue(self.w.loc[self.w.reason.eq(""), "controls"].ge(3).all())

    def test_strict_doses(self):
        m = pd.DataFrame(
            {
                "site": ["U2", "HEP"] * 2,
                "key": ["a"] * 4,
                "position": [1, 1, 2, 2],
                "stock": ["1", "2"] * 2,
                "dtxsid": ["X"] * 4,
                "dose": [0.03, 0.0299, 0.1, 0.1],
                "id": [1, 2, 3, 4],
                "series": [3] * 4,
                "specified": [True] * 4,
            }
        )
        self.assertTrue(alternatives(match_panel(m, "paired")).empty)
        self.assertEqual(len(alternatives(match_panel(m, "near"))), 1)
        for field, value in [
            ("stock", "9"),
            ("dtxsid", "other"),
            ("position", 7),
            ("dose", 0.025),
        ]:
            b = m.copy()
            b.loc[1, field] = value
            self.assertTrue(alternatives(match_panel(b, "near")).empty)
        self.assertFalse(self.p[self.p.panel.eq("T")].low1.lt(0.1).any())
        self.assertTrue((self.p.low1 * 2 <= self.p.high1).all())
        self.assertFalse(self.p.duplicated(["panel", "rule", "key"]).any())

    def test_repeat(self):
        cuts = read("cutoffs.csv")
        for a in cuts[cuts.view.eq("direct")].itertuples():
            self.assertGreaterEqual(a.drugs, 15)
            site = self.x[self.x.site.eq(a.site)]
            z = site[site.eligible]
            self.assertTrue(
                (
                    z.pass_direct
                    == ((z.direct > a.cut) & (z.min_direct.astype(float) > a.cut))
                ).all()
            )
        self.assertTrue((self.x.eligible == self.x.observed.ge(2)).all())
        self.assertFalse(self.x.loc[~self.x.eligible, "pass_direct"].any())
        self.assertFalse(
            (self.x.pass_complete & (self.x.planned != self.x.observed)).any()
        )
        self.assertFalse((self.p.pass_direct & ~self.p.complete).any())
        self.assertEqual(len(read("plates.csv.gz")), self.x.observed.sum())
        self.assertTrue((self.x[self.x.eligible].control_plates.between(0, 1)).all())

    def test_one_plate_one_vote(self):
        group = pd.DataFrame({"k": ["a"] * 3, "plate": [1, 1, 2]})
        raw = np.array([[1.0, 2.0], [3.0, 4.0], [8.0, 7.0]])
        ids, by_plate = reduce_vectors(raw, group)
        _, agg = reduce_vectors(by_plate, ids[["k"]])
        np.testing.assert_allclose(agg, [[5.0, 5.0]])
        np.testing.assert_allclose(
            cosine(np.array([[1.0, 2.0], [8.0, 7.0]]), np.array([3.0, 2.0])), [1, -1]
        )

    def test_choices(self):
        s = read("schedule.csv.gz")
        tabs = {p: match_panel(s[s.stage.eq("listed")], p) for p in ["paired", "T"]}
        roster, pick = proposals(tabs)
        self.assertEqual(pick, json.loads((HERE / "picks.json").read_text()))
        for label in tabs:
            a = roster[roster.panel.eq(label)]
            self.assertEqual(len(pick[label]), 33)
            for keys in pick[label].values():
                self.assertEqual(len(set(keys)), 10)
                self.assertTrue(set(keys) <= set(a.key))
        f = read("methods.csv")
        self.assertEqual(len(f), 132)
        self.assertTrue((f.upper >= f.confirmed).all())
        self.assertFalse(f.confirmed.any())
        contrasts = read("contrasts.csv.gz")
        self.assertEqual(len(contrasts), 1056)
        self.assertFalse(contrasts.high_hits.ne(0).any())
        self.assertTrue((contrasts.low95 <= contrasts.high95).all())
