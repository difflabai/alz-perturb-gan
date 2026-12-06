"""Verify physical data separation, clinical model inputs and allocation arithmetic."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from analyze import allocation, exact, losses, paired_interval
from records import FEATURES, GROUPED, participants
from train import development, prepare, query, read_inputs


class StudyTests(unittest.TestCase):
    def test_masked_inputs(self):
        d = participants()
        train = development(d)
        test = query(d)
        self.assertTrue(set(train.key).isdisjoint(test.key))
        if GROUPED:
            self.assertTrue(set(d[d.fold == 0].block).isdisjoint(d[d.fold == 1].block))
        changed = d.copy()
        changed.loc[d.fold.eq(1) | d.arm.eq(1), "event"] = -555
        pd.testing.assert_frame_equal(development(changed), train)
        pd.testing.assert_frame_equal(query(changed), test)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            prepare(folder, changed)
            a, b = read_inputs(folder)
            np.testing.assert_allclose(
                a[FEATURES + ["event"]], train[FEATURES + ["event"]]
            )
            np.testing.assert_allclose(b[FEATURES], test[FEATURES])
            self.assertTrue(set(b.columns).isdisjoint({"arm", "event", "person"}))
            b.assign(event=1).to_csv(folder / "validation.csv", index=False)
            with self.assertRaises(ValueError):
                read_inputs(folder)

    def test_allocation(self):
        frame = pd.DataFrame(
            [
                (group, arm, y)
                for group, arm, events in [
                    (True, 0, 3),
                    (True, 1, 1),
                    (False, 0, 2),
                    (False, 1, 2),
                ]
                for y in [1] * events + [0] * (4 - events)
            ],
            columns=["priority", "arm", "event"],
        )
        r = allocation(frame)
        self.assertAlmostEqual(r["gain"], 0.125)
        self.assertAlmostEqual(r["random_shortfall"] - r["targeted_shortfall"], 0.125)
        self.assertLess(r["lower"], r["gain"])
        self.assertGreater(r["upper"], r["gain"])
        swapped = allocation(frame.assign(priority=~frame.priority))
        self.assertAlmostEqual(swapped["gain"], -r["gain"])
        self.assertFalse(allocation(frame.loc[frame.arm == 0])["estimable"])

    def test_scoring(self):
        val = losses(np.array([0, 1]), np.array([0.25, 0.75]))
        np.testing.assert_allclose(val["brier"], [0.0625, 0.0625])
        np.testing.assert_allclose(val["log_loss"], -np.log([0.75, 0.75]))
        self.assertEqual(exact(0, 4, 0.05 / 8)[0], 0)
        self.assertEqual(exact(4, 4, 0.05 / 8)[1], 1)
        np.testing.assert_allclose(
            paired_interval([0.2, 0.2, 0.2], np.array([0, 1, 2]), True), [0.2] * 3
        )


if __name__ == "__main__":
    unittest.main()
