"""Sensitivity tests for concentration, control identity and archive reuse."""

import unittest

import numpy as np
import pandas as pd

from more_cell import combine
from more_checks import both_checks, external_check
from more_select import DOSE, SOURCE, choose, locked, read


class ExtraTests(unittest.TestCase):
    def test_missing_repeats_cannot_win(self):
        t = pd.DataFrame(
            {
                "key": ["A"] * 6 + ["B"] * 2,
                "name": ["A"] * 6 + ["B"] * 2,
                "inchikey": ["X"] * 6 + ["Y"] * 2,
                "plates": [2, 1, 2, 2, 2, 3, 2, 2],
                "pert_dose": [16, 8, 4, 3, 2, 1, 1, 2],
                "set": ["test"] * 8,
                "peak": [8.0] * 6 + [np.nan] * 2,
            }
        )
        a = choose(t)
        self.assertEqual(a.key.unique().tolist(), ["A"])
        self.assertEqual(list(a.loc[a.high.eq(1), DOSE]), [4])
        self.assertEqual(list(a.loc[a.low.eq(1), DOSE]), [2])
        other = choose(t.assign(direct=9, generated=-8, warning=True))
        pd.testing.assert_frame_equal(a, other[a.columns])
        with self.assertRaises(ValueError):
            choose(pd.concat([t, t.iloc[:1]]))

    def test_different_doses_and_same_screen_required(self):
        t = pd.DataFrame(
            {"key": "A", "inchikey": "X", "name": "drug", "pert_dose": [1.0, 2.0]}
        )
        r = pd.DataFrame(
            {
                "key": "A",
                "inchikey": ["X"] * 6 + ["Y"],
                "source": ["one", "two", "three", "four", "four", "four", "one"],
                "test_um": [1.0, 3.0, 1.5, 1.0, 2.0, 4.0, 1.0],
                "ptc": [80, 90, 90, 81, 92, 60, 10],
                "net": np.nan,
            }
        )
        x = external_check(t, r)
        self.assertNotIn(10, x.ptc.to_list())
        self.assertTrue(x[x.source.eq("two")].pert_dose.eq(2).all())
        self.assertEqual(len(x[x.warning]), 1)
        self.assertFalse(x.loc[x.nearest, "warning"].any())
        a = pd.DataFrame(
            {
                "key": ["A"],
                "pert_dose_low": 1.0,
                "pert_dose_high": 2.0,
                "both_sources": True,
                "external_flag": True,
                "warning": False,
                "follow": True,
            }
        )
        b, v = both_checks(a, x)
        self.assertEqual(b.independent.item(), 1)
        self.assertFalse(b.supported.item())
        self.assertTrue(v[v.shared].supports.eq(False).all())
        self.assertTrue(v[v.supports].source.eq("four").all())
        self.assertEqual(
            both_checks(a.assign(external_flag=False), x[x.source.eq("three")])[
                0
            ].independent.item(),
            0,
        )

    def test_earlier_predictions_by_actual_level(self):
        t = pd.DataFrame(
            {
                "tag": ["D@low", "D@high", "Y@low"],
                "prior_tag": [None, "D@low", "Y@high"],
            }
        )
        base = pd.DataFrame([[1, 2], [3, 4]], index=["D@low", "Y@high"])
        new = np.array([[[1, 0], [6, 6]]] * 4)
        z = combine(t, new, base)
        np.testing.assert_array_equal(z.values, [[5, 6], [1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            combine(t, new[:3], base)

    def test_eligible_pairs_cannot_increase_drug_count(self):
        t = locked()
        a = read(SOURCE / "chosen.csv")
        w = read(SOURCE / "every.csv.gz")
        v = read(SOURCE / "observed.csv.gz")
        self.assertEqual(len(t), 2 * len(a))
        self.assertTrue((a.pert_dose_high >= 2 * a.pert_dose_low).all())
        self.assertEqual(w.key.nunique(), len(a))
        self.assertTrue(a.key.is_unique)
        self.assertSetEqual(set(t.key), set(a.key))
        self.assertTrue(t.plates.ge(2).all())
        self.assertTrue(w.pert_dose_high.le(w.peak).all())
        self.assertFalse((w.follow & (~w.vehicle | w.shared_anchor | w.warning)).any())
        self.assertFalse(
            (w.supported & (w.external_flag | ~w.follow | ~w.external_clear)).any()
        )
        self.assertFalse((~v.fresh_plates_at_both & ~v.shared_plate).any())
        q = w[w.selected].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, q, check_exact=True)


if __name__ == "__main__":
    unittest.main()
