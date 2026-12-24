"""Repeat the dose selection and public arithmetic without the source HDF5 files."""

import json
import unittest

import numpy as np

import levels as lev
import screen as s
from response import bootstrap, controls


class Paired(unittest.TestCase):
    def test_exposure_edges(self):
        self.assertEqual(lev.pair([3, 5, 10, 20], 10), (10, 5))
        self.assertEqual(lev.pair([1, 2, 2, 4, 8], 7), (4, 2))
        self.assertTrue(np.isnan(lev.pair([1.1, 2, 2], 2)[1]))
        self.assertTrue(np.isnan(lev.pair([1.1, 2], np.nan)).all())
        self.assertTrue(np.isnan(lev.pair([], 7)).all())
        with self.assertRaises(ValueError):
            lev.pair([0, 3], 7)

    def test_ids_and_slots(self):
        full, eligible, split = lev.library()
        self.assertEqual(len(full), lev.LIBRARY)
        self.assertEqual(len(eligible), lev.N)
        self.assertTrue(set(split["low"].sig_id).isdisjoint(split["high"].sig_id))
        for phase, data in split.items():
            self.assertTrue((data.pert_dose == data.key.map(eligible[phase])).all())
            if phase == "low" and not (lev.ROOT / "low/lock.json").exists():
                continue
            lev.verify(phase)
            lev.rank(eligible, phase, True)
        t = s.read(lev.ROOT / "high/ranks.csv")
        lists = json.loads((lev.ROOT / "high/picks.json").read_text())
        for method in lev.RANKERS:
            expected = (
                t.sort_values([method, "inchikey"], ascending=[False, True])
                .inchikey.head(lev.BUDGET)
                .tolist()
            )
            self.assertEqual(lists[s.METHODS[method]], expected)

    def test_direction(self):
        x = np.eye(3)
        pred = {"ridge": x, "nearest": x[::-1], "constant": np.ones_like(x)}
        per_drug, summary = controls(pred, x, np.array(["a", "a", "b"]))
        np.testing.assert_allclose(per_drug.vs_wrong_family, 1)
        self.assertEqual(summary.set_index("measure").loc["ridge", "mean"], 1)

    def test_families(self):
        q = bootstrap(["a", "b", "b", "c"])
        np.testing.assert_array_equal(q[:, 1], q[:, 2])
        np.testing.assert_array_equal(q[:, [0, 1, 3]].sum(axis=1), 3)


if __name__ == "__main__":
    unittest.main()
