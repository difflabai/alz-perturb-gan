"""Tests on made-up assays, including ambiguous rows and information barriers."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import recheck_eval as ev
import recheck_first as read
import recheck_fit as fit
from recheck_material import allocation
from recheck_read import NO, OPEN, YES, ids
from three_search import PG


def reading(count, outcome, values, cutoff):
    r = {"PUBCHEM_ACTIVITY_OUTCOME": outcome}
    r.update(
        {
            "REPLICATE_" + str(i): str(a) if a is not None else ""
            for i, a in enumerate([*values, *([None] * (count - len(values)))])
        }
    )
    with (
        patch.object(ids, "D", "osteo"),
        patch.object(ids, "PANEL", "bone"),
        patch.object(read, "PANEL", "bone"),
        patch.object(read, "D", "osteo"),
    ):
        assert ids.calls.REQUIRED["bone"] == (count, cutoff)
        return read.single(r)


class Verification(unittest.TestCase):
    def test_only_measured(self):
        q = reading(4, "Active", [76, 75], 75)
        self.assertEqual(q["old"], OPEN)
        self.assertEqual(q["revised"], YES)
        self.assertEqual(reading(4, "Active", [90], 75)["revised"], OPEN)
        self.assertEqual(reading(4, "Inactive", [], 75)["revised"], NO)
        self.assertEqual(reading(4, "Active", [90, 90, 73], 75)["revised"], NO)
        self.assertEqual(reading(4, "Inconclusive", [80, 82], 75)["revised"], OPEN)
        self.assertEqual(reading(4, "Active", [80, 80, 77, 81], 75)["old"], YES)

    def test_failure_over_open(self):
        self.assertEqual(ids.calls.require([YES, OPEN]), OPEN)
        self.assertEqual(ids.calls.require([OPEN, NO]), NO)
        self.assertEqual(ids.calls.combine([YES, NO]), OPEN)

    def test_open_shared_has_same_outcome(self):
        a = pd.DataFrame({"result": [YES, OPEN, NO, OPEN, NO]})
        q = ev.draw_bounds(a, np.array([[0, 1, 2], [1, 3, 3], [2, 2, 0]]), 0)
        np.testing.assert_array_equal(q["hits"], [1, 0, 1])
        np.testing.assert_array_equal(q["unknown"], [1, 2, 1])
        np.testing.assert_array_equal(q["worst"], [0, 0, -1])
        np.testing.assert_array_equal(q["best"], [0, 1, 1])

    def test_families_stay_together(self):
        v = pd.Series([f"{i:02d}" for i in range(50)] + ["a"] * 60)
        g, j = allocation(v)
        self.assertEqual(g.iloc[-60:].nunique(), 1)
        self.assertGreaterEqual(g.value_counts().min(), 6)
        self.assertEqual(j.nunique(), 51)
        with self.assertRaises(ValueError):
            allocation(pd.Series(["a"] * 3))

    def test_rerank_known_hits_and_open(self):
        keys = [f"k{i:03d}" for i in range(40)]
        c = np.arange(40) % 10
        x = pd.DataFrame(
            {
                "key": keys,
                "family": keys,
                "result": np.where(c == 0, YES, np.where(c == 1, OPEN, NO)),
                "fold": np.arange(40) // 10,
                "first": YES,
                "revised": YES,
            }
        )
        s = x[["key", "fold"]].copy()
        s[PG] = -c
        s["reverse"] = c
        s["duplicate"] = s[PG]
        s["constant"] = 1.0
        v = []
        for rule in (PG, "reverse", "duplicate", "constant"):
            for fold, group in s.groupby("fold"):
                keys = group.sort_values(
                    [rule, "key"], ascending=[False, True]
                ).key.head(5)
                v.append(
                    pd.DataFrame(
                        {
                            "rule": rule,
                            "fold": fold,
                            "key": keys,
                            "position": np.arange(1, 6),
                        }
                    )
                )
        full, g = ev.evaluate(x, s, pd.concat(v, ignore_index=True), "Full", 1.0, 200)
        a = full.set_index("rule")
        self.assertEqual(a.at[PG, "hits"], 4)
        self.assertEqual(a.at[PG, "unknown"], 4)
        self.assertEqual(a.at[PG, "failed"], 12)
        self.assertEqual(a.at[PG, "pairs"], 32)
        self.assertEqual(a.at["reverse", "worst"], 4)
        self.assertEqual(a.at["constant", "groups_tied"], 4)
        self.assertEqual(a.at["duplicate", "gain_high"], 0)
        self.assertEqual(a.at["reverse", "order"], 0.0)
        self.assertAlmostEqual(a.at[PG, "expected"], 2)
        self.assertEqual(len(g), 16)

    def test_no_target_in_training_features(self):
        rng = np.random.default_rng(99)
        n = 80
        g = np.arange(n) // 20
        a = rng.normal(size=(n, 20))
        u = a @ a.T
        mat = {k: u for k in ("morgan", "maccs", "atom", "published", "tau")}
        v = fit.Design(
            g,
            np.arange(n),
            np.arange(n),
            rng.normal(size=(n, 5)),
            rng.normal(size=(n, 6)),
            rng.random((n, 1)),
            mat,
        )
        tr, te = v.split(1, 1.0)
        val = rng.integers(0, 2, size=n)
        old = v.design(tr, te, val[tr])
        val[te] = 1 - val[te]
        fresh = v.design(tr, te, val[tr])
        for left, right in zip(old, fresh, strict=True):
            np.testing.assert_array_equal(left, right)
        val[tr] = 1 - val[tr]
        self.assertFalse(np.array_equal(v.design(tr, te, val[tr])[1], old[1]))
        with self.assertRaises(ValueError):
            v.estimate(tr, tr[:2], val[tr])
        self.assertEqual(len(fit.FEATURES), 16)

    def test_assay_scaling(self):
        v = fit.assay(
            np.array([np.nan, 1, 3]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 3.0, np.nan]),
        )
        np.testing.assert_allclose(v, [1 / 6, 5 / 6, np.nan])
        self.assertTrue(
            np.isnan(fit.assay(np.ones(5), np.zeros(5), np.arange(2))).all()
        )


if __name__ == "__main__":
    unittest.main()
