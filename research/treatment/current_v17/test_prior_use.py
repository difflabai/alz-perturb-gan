"""Regression tests for reserved substances, paired uncertainty and non-overlapping slots."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import prior_evaluate as grade
    import prior_rank as rank
    from prior_rank import PG, D, P, bank, it


def example():
    return pd.DataFrame(
        {
            "key": list("abcdefg"),
            "family": list("0123445"),
            "result": ["pass", "pass", "unknown", "fail", "unknown", "fail", "fail"],
            "first": ["pass"] * 7,
            "revised": ["unknown"] * 7,
        }
    )


class IdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u, cls.a = bank.roster.frozen()

    def test_membership(self):
        size = {"copd": (28, 25, 9), "osteo": (12, 7, 3), "alz": (20, 15, 4)}
        self.assertEqual(
            (len(self.u), self.u.earlier.sum(), self.u["product"].sum()), size[D]
        )
        self.assertTrue(self.u.key.is_unique)
        self.assertTrue(self.u.sid.is_unique)
        self.assertTrue(self.u.key.is_monotonic_increasing)
        self.assertTrue((self.u.earlier | self.u.clinical | self.u.central).all())

    def test_no_stereo_shortcut(self):
        audit = bank.read(P / "identity.csv")
        checked = bank.read(P / "structures.csv")
        self.assertTrue(
            (
                audit.qualified
                == (audit.explicit_match & audit.explicit.eq(audit.with_parity))
            ).all()
        )
        bad = audit[audit.initial_match & ~audit.qualified]
        self.assertEqual(len(bad), {"copd": 4, "osteo": 2, "alz": 2}[D])
        self.assertEqual(set(checked.key), set(audit.explicit[audit.qualified]))
        self.assertTrue(set(checked.dc).isdisjoint(bad.dc))

    def test_products(self):
        a = bank.read(P / "listing.csv")
        expected = set(a.key[a.match.eq("literal") & ~a.ambiguous])
        self.assertEqual(set(self.u.loc[self.u["product"], "key"]), expected)

    def test_nested(self):
        a = self.a
        self.assertTrue(
            a[["held", "training", "related"]].astype(int).sum(axis=1).eq(1).all()
        )
        seen = set()
        for f in (0.25, 0.5, 1.0):
            tr, te = bank.train_rows(a, f)
            self.assertTrue(seen < set(tr))
            self.assertTrue(set(a.family.iloc[tr]).isdisjoint(set(a.family.iloc[te])))
            self.assertEqual(self.u.key.tolist(), a.key.iloc[te].tolist())
            seen = set(tr)
        self.assertEqual(seen, set(a.index[a.training]))
        self.assertEqual(a.training.sum(), {"copd": 949, "osteo": 1461, "alz": 927}[D])

    def test_tie(self):
        chosen = rank.select(self.u, "all", {PG: np.zeros(len(self.u))})
        for name, q in chosen.groupby("roster"):
            self.assertTrue(q.key.is_monotonic_increasing)
            self.assertEqual(q.picked.sum(), min(len(q), 5))
            if name == "product":
                self.assertTrue(set(q.key) <= set(self.u.key[self.u["product"]]))
        with self.assertRaises(ValueError):
            rank.select(self.u, "all", {PG: np.full(len(self.u), np.inf)})

    def test_stale(self):
        with (
            patch.object(bank, "stamp", return_value="x"),
            self.assertRaises(ValueError),
        ):
            rank.learn.frozen_inputs()

    def test_previous(self):
        x = rank.earlier(bank.roster.source(), self.u)
        self.assertTrue(((x > 0) & (x <= 1)).all())

    def test_replay(self):
        if not rank.LOCK.is_file():
            self.skipTest("Pending recorded fits")
        u, r = rank.frozen()
        v = rank.choices(r)
        self.assertEqual(len(v), 48)
        self.assertTrue(all(len(set(z)) == 5 for z in v.values()))
        self.assertNotIn(rank.PAST, v)
        self.assertIn(it.SHUFFLE, v)
        self.assertEqual(set(u.key), set(self.u.key))
        self.assertEqual(
            (r.job.eq("all") & r.method.eq(PG) & r.roster.eq("reserved")).sum(), len(u)
        )


class ScoreTests(unittest.TestCase):
    def test_unknowns_cancel(self):
        t = example()
        r = grade.metrics(
            t, {PG: list("abcdefg"), "other": list("cedfabg")}, 3
        ).set_index("method")
        self.assertEqual(r.loc["other", "overlap"], 1)
        self.assertEqual(r.loc["other", "main_only_unknown"], 0)
        self.assertEqual(r.loc["other", "other_only_unknown"], 1)
        self.assertEqual(r.loc["other", "gain"], 2)
        self.assertEqual(r.loc["other", "gain_min"], 1)
        self.assertEqual(r.loc["other", "gain_max"], 2)
        self.assertEqual(r.loc[PG, "first_and_later"], 2)
        self.assertEqual(r.loc[PG, "revised_and_later"], 0)

    def test_paired_identity(self):
        r = grade.metrics(example(), {PG: list("abcdefg"), "other": list("abcdefg")}, 5)
        self.assertTrue(r[["gain", "lower", "upper"]].eq(0).all().all())
        self.assertFalse(r.passes.any())
        self.assertTrue(r.bootstrap.eq(10000).all())

    def test_joint_family_resampling(self):
        t = example()
        order = np.array([[i, 6 - i] for i in range(7)])
        h, n = grade.resample(t, order, 4)
        counts, ix = grade.fm.resamples(t, "family", False, n, grade.SEED)
        self.assertEqual(ix[4], ix[5])
        for j in range(100):
            for col in range(2):
                o = order[:, col]
                selected = np.repeat(o, counts[j, ix[o]])[:4]
                self.assertEqual(h[j, col], t.result.iloc[selected].eq("pass").sum())

    def test_small_set(self):
        f = example().iloc[:4]
        r = grade.metrics(f, {PG: list("abcd"), "other": list("dcba")}, 4)
        self.assertTrue(r.lower.isna().all())
        self.assertFalse(r.passes.any())
        self.assertTrue(r.overlap.eq(4).all())

    def test_bad_set(self):
        with self.assertRaises(ValueError):
            grade.metrics(example(), {PG: list("abcdeff")}, 5)
        with self.assertRaises(ValueError):
            grade.metrics(example().assign(result="pending"), {PG: list("abcdefg")}, 5)


if __name__ == "__main__":
    unittest.main()
