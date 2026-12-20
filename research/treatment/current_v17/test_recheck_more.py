"""Report coverage must preserve all ranks and the identity of each tested submission."""

import unittest

import numpy as np
import pandas as pd

import recheck_chart as chart
import recheck_more as more
from recheck_read import YES, D, P, table


class Repeats(unittest.TestCase):
    def test_different_submission(self):
        x = pd.DataFrame(
            {
                "sid": [1, 2],
                "cid": [3, 3],
                "key": ["k", "k"],
                "label": ["m", "m"],
                "phase4": [True] * 2,
                "result": [YES, YES],
                "include": [True, False],
                "position": [1, np.nan],
            }
        )
        raw = pd.DataFrame(
            {
                "submission": [1, 1, 2],
                "cid": [3] * 3,
                "key": ["k"] * 3,
                "aid": [41, 42, 43],
                "call": [YES] * 3,
            }
        )
        m = more.linked(x, raw)
        self.assertEqual(m.same.sum(), 3)
        checks = more.agree(m, {"second": [41, 42, 43]})
        self.assertFalse(checks.complete.any())
        self.assertFalse(checks.later.eq(YES).any())
        with self.assertRaises(ValueError):
            more.linked(x, pd.concat([raw, raw]))

    def test_figure(self):
        self.assertEqual(chart.chart(), chart.OUT.read_text())
        u = table(P / "medicines.csv")
        self.assertEqual(len(u), {"copd": 36, "osteo": 14, "alz": 30}[D])
        self.assertFalse(u.position.le(5).any())
        self.assertTrue(u.position.notna().equals(u.include))
        self.assertEqual(int(u.phase4.sum()), {"copd": 21, "osteo": 12, "alz": 21}[D])
        panel = table(P / "results.csv.gz")
        self.assertEqual(
            panel.updated_joint.eq(YES).sum(), {"copd": 54, "osteo": 73, "alz": 134}[D]
        )
        q = table(P / "additional.csv")
        self.assertFalse(q.duplicated(["aid", "sid", "submission"]).any())
        self.assertTrue(q.same.equals(q.sid == q.submission))
        if D == "copd":
            self.assertEqual(u.loc[u.label.eq("VORINOSTAT"), "position"].item(), 8)
            self.assertFalse(q.same.any())
            self.assertFalse(q.position.le(5).any())
        if D == "osteo":
            c = table(P / "additional_calls.csv")
            same = c[c.same & c.screen.eq(YES)]
            self.assertEqual(len(same), 13)
            self.assertEqual(set(same.cid[same.later.eq(YES)]), {15994066, 16746083})
            self.assertEqual(
                set(u.label[u.updated_joint.eq(YES)]),
                {"CORTISONE ACETATE", "DICLOXACILLIN SODIUM"},
            )
            self.assertFalse(c.phase4.any())
        if D == "alz":
            c = table(P / "additional_calls.csv")
            self.assertEqual(c.same.sum(), 20)
            self.assertFalse(c.later.eq(YES).any())
            n = u[u.label.eq("NIFEDIPINE")]
            self.assertEqual(n.result.eq(YES).sum(), 6)
            self.assertEqual(n[n.include].position.item(), 32)
            self.assertEqual(n.key.nunique(), 1)
            neurons = (
                table(P.parent / "first/observations.csv.gz")
                .set_index("key")
                .loc[n.key.iloc[0]]
            )
            scores = neurons[
                ["viability1", "viability2", "confirm_viability1", "confirm_viability2"]
            ].to_numpy(float)
            np.testing.assert_array_equal(
                np.round(scores, 2), [-4.73, -2.15, -0.21, -0.20]
            )
            self.assertEqual(neurons.screen_um, 5)


if __name__ == "__main__":
    unittest.main()
