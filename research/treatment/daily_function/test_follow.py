"""Synthetic checks independent of survey observations."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from audit import combined, crosswalk
from cohorts import ability, rosters
from compare import endpoints
from files import GROUPS, condition, decode, id_update


class FollowTests(unittest.TestCase):
    def test_fixed_width(self):
        data = b"001000125\r\n023  2.50\r\n"
        rows = decode(
            data, 11, ["a", "b"], {"a": (0, 3, True, 0), "b": (3, 6, False, 2)}
        )
        self.assertEqual(rows.a.tolist(), ["001", "023"])
        self.assertEqual(rows.b.tolist(), [1.25, 2.5])
        with self.assertRaises(ValueError):
            decode(data + b" ", 11, [], {})
        v = id_update(pd.DataFrame({"DUPERSID": ["00011234"]}), 2017)
        self.assertEqual(v.DUPERSID.str.len().iloc[0], 10)
        v = id_update(v, 2018)
        self.assertEqual(v.DUPERSID.str.len().iloc[0], 10)

    def test_usable_medicines(self):
        people = pd.DataFrame(
            {"DUPERSID": list("abcde"), "PANEL": [1] * 5, "year": [2008] * 5}
        )
        rows = pd.DataFrame(
            {
                "PANEL": 1,
                "DUPERSID": list("aabbccde"),
                "PURCHRD": [1, 1, 1, 1, 1, 2, 1, 2],
                "RXBEGYRX": [2008, 2008, 2008, 2008, -9, 2008, 2005, 2004],
                "PCIMPFLG": 1,
                "drug": [
                    "omeprazole",
                    "omeprazole",
                    "pantoprazole",
                    "omeprazole",
                    "pantoprazole",
                    "omeprazole",
                    "omeprazole-sodium bicarbonate",
                    "omeprazole",
                ],
            }
        )
        _r, out = next(rosters(people, rows, GROUPS[GROUPS.group == "ppi"]))
        self.assertEqual(out.DUPERSID.tolist(), ["a", "c"])
        self.assertEqual(out.sustained.tolist(), [True, False])
        self.assertEqual(out.orders.tolist(), [2, 1])

    def test_gate(self):
        x = pd.DataFrame({"WLKLIM1": [2, 1, 1, -8, 1], "STPDIF1": [-1, 1, 2, -1, -7]})
        v = ability(x, "STPDIF", 1)
        np.testing.assert_allclose(v, [1, 1, 2, np.nan, np.nan], equal_nan=True)
        x = x.assign(
            EMPHDXY1=1, CHBRON1=2, WLKLIM3=[1, 2, 1, -1, -1], STPDIF3=[2, -1, 4, -1, -1]
        )
        current, future = endpoints(x, "main", "copd")
        self.assertEqual(current.tolist(), [True, True, False, False, False])
        self.assertEqual(future[:2].tolist(), [True, False])
        self.assertTrue(pd.isna(future.iloc[3]))

    def test_household(self):
        v = pd.DataFrame({"COGLIM1": [1, 2, 2, 2], "COGLIM3": [2, 2, 1, -9]})
        base, score = endpoints(v, "main", "alz")
        self.assertEqual(base.tolist(), [False, True, True, True])
        self.assertEqual(score[:3].tolist(), [False, False, True])
        self.assertTrue(pd.isna(score.iloc[3]))
        v = v.assign(
            fracture=[0, 0, 1, 0], after_fracture=[1, 0, 1, 1], ALL5RDS=[1, 1, 1, 0]
        )
        base, score = endpoints(v, "main", "osteo")
        self.assertEqual(base.tolist(), [True, True, False, True])
        self.assertTrue(pd.isna(score.iloc[-1]))

    def test_fracture_codes(self):
        rows = pd.DataFrame(
            {
                "DUPERSID": list("aabccd"),
                "PANEL": 24,
                "ICD10CDX": ["M81", "S32", "S02", "S52", "S42", "-15"],
                "CCSR1X": ["MUS013", "-15", "INJ038", "-15", "-15", "INJ043"],
                "CCSR2X": "-15",
                "CCSR3X": "-15",
            }
        )
        with patch("files.fixed", return_value=rows):
            f = condition(None, 2019, 2020)
        self.assertEqual(f.bone.tolist(), [True, False, False, False])
        self.assertEqual(f.fracture.tolist(), [True, False, True, True])
        self.assertEqual(f.limb.tolist(), [False, False, True, True])
        short = rows.iloc[:4, :2].assign(
            ICD9CODX=["733", "805", "-9", "811"],
            CCCODEX=["206", "231", "-9", "229"],
            PANEL=19,
        )
        with patch("files.fixed", return_value=short):
            f = condition(None, 2014, 2015)
        self.assertEqual(f.fracture.tolist(), [True, False, True])

    def test_families(self):
        family = combined()
        self.assertEqual(len(family), 68)
        self.assertEqual(family.p.ne("").sum(), 23)
        self.assertTrue((family.holm_all.dropna() > 0.05).all())
        f = crosswalk()
        self.assertTrue((f["medicines"].added <= f["medicines"].followed).all())


if __name__ == "__main__":
    unittest.main()
