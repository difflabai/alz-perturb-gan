"""Check the conditional decision, replay probabilities, and archive overlap."""

import unittest
from itertools import permutations

import numpy as np

from common import CELL, OPEN, inputs, lists, read, select
from fixed import cancellation, fixed
from replay import across, events


class TestPartial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.x, cls.y = inputs()
        cls.d = fixed(cls.c, cls.y)

    def test_fixed(self):
        for r in self.d.itertuples():
            q = self.y[self.y.key.eq(r.key)].sort_values("dose", ascending=False)
            selected = select(list(q.itertuples()), r.limit)
            self.assertEqual(
                r.locked,
                any(
                    s.total >= 2
                    and s.misses == s.total
                    and not s.group_hit
                    and not s.pg_group_hit
                    for s in selected
                ),
            )
            if r.projects:
                self.assertTrue(r.locked)
            if r.locked:
                self.assertEqual(r.stable, r.result == OPEN)
                self.assertTrue(r.one_miss)
            if not r.known:
                self.assertFalse(r.locked)
            self.assertEqual(r.chosen, len(selected))
            if len(selected) > 1:
                self.assertGreaterEqual(r.high_dose, r.low_dose * 2)
        self.assertFalse(self.d[self.d.active].prior_miss_in_plan.any())

    def test_cost(self):
        r = read("costs.csv")
        p = self.d[self.d.result.eq(OPEN)]
        a = r[(r.subset == "all") & (r.rule == "current fixed level")].iloc[0]
        self.assertEqual(a.ruled_out, p.locked.sum())
        self.assertEqual(a.deferred, 2 * a.single + a.two_levels)
        self.assertEqual(a.deferred + a.remaining, p.required.sum())
        self.assertEqual(a.remaining, p[~p.locked].required.sum())

    def test_probabilities(self):
        # 0 misses both, 1 clears direct only, 2 clears both.
        a = [0, 0, 0, 1, 2, 2]
        g = [0, 0, 0, 1, 1, 1]
        for m, n in [(1, 1), (1, 2), (2, 1), (2, 2)]:
            for project in [False, True]:
                v = np.zeros(4, int)
                for t in permutations(range(len(a)), m + n):
                    if tuple(sorted(t[:m])) != t[:m] or tuple(sorted(t[m:])) != t[m:]:
                        continue
                    if project and not all(g[i] != g[j] for i in t[:m] for j in t[m:]):
                        continue
                    v[0] += 1
                    if all(a[i] == 0 for i in t[:m]):
                        v[1] += 1
                        v[2] += all(a[j] == 2 for j in t[m:])
                        v[3] += all(a[j] > 0 for j in t[m:])
                actual = (
                    across([(3, 3, 0, 0), (3, 0, 2, 3)], m, n)
                    if project
                    else events(6, 3, 2, 3, m, n)
                )
                np.testing.assert_array_equal(v, actual)

    def test_methods(self):
        pairs, summary = cancellation(self.d)
        self.assertTrue(summary.contrasts.eq(528).all())
        roster = lists()
        self.assertEqual(len(roster), 33)
        left = pairs[pairs.rule.eq("none")].reset_index(drop=True)
        right = pairs[pairs.rule.eq("locked")].reset_index(drop=True)
        self.assertTrue((left.upper >= right.upper).all())
        self.assertTrue((left.lower <= right.lower).all())
        self.assertTrue(left.shared.eq(right.shared).all())
        self.assertTrue((left.tied <= right.tied).all())

    def test_legacy(self):
        f = read("legacy.csv.gz")
        a = f[f.inside & f.result.eq(OPEN)]
        self.assertTrue(a[a.same_well].same_dose.all())
        self.assertTrue(a.groupby("key").dose.nunique().le(1).all())
        z = self.y[self.y.within]
        keys = set(zip(z.key, z.dose, strict=True))
        self.assertTrue(all((s.key, s.dose) in keys for s in a.itertuples()))

    def test_external(self):
        if CELL != "A549":
            self.assertTrue(self.d.active.any())
            return
        z = read("extra.csv")
        self.assertTrue(z.new.all() and z.high_dose.ge(2 * z.low_dose).all())
        self.assertTrue(z.high_source.ne(z.low_source).all())
        self.assertFalse(z.paired.any())
        f = read("agreement.csv")
        self.assertTrue(
            (f.both + f.only_other + f.only_original + f.neither)
            .eq(f.comparisons)
            .all()
        )
