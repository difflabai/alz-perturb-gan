"""Regressions for single-dose loss, simultaneous coverage and fold isolation."""

import itertools
import json
import math
import unittest

import pandas as pd
from prefix import (
    METHODS,
    ROOT,
    SOURCE,
    assign_folds,
    freeze_fold,
    load_features,
    margin_by_method,
    prefix_end,
)


class DosePrefixTests(unittest.TestCase):
    def test_first_loss_is_inclusive_even_after_recovery(self):
        for curve in itertools.product((0, 1), repeat=7):
            expected = next((i for i, value in enumerate(curve) if value == 0), 7)
            self.assertEqual(prefix_end(curve, 0), expected - 1)

    def test_each_scaffold_counts_once_at_its_worst_dose(self):
        rows = [
            {"scaffold": str(i), "observed": 0, **dict.fromkeys(METHODS, i)}
            for i in range(9)
        ]
        n, rank, q = margin_by_method(pd.DataFrame(rows + [rows[0]] * 30))
        self.assertEqual((n, rank, q["primary"]), (9, 9, 8))
        self.assertTrue(
            math.isinf(margin_by_method(pd.DataFrame(rows[:-1]))[2]["primary"])
        )
        extreme = {**rows[0], "primary": 12}
        self.assertEqual(
            margin_by_method(pd.DataFrame(rows + [extreme]))[2]["primary"], 12
        )

    def test_test_scaffolds_cannot_enter_calibration(self):
        anchors, forecasts = load_features()
        fold = 0
        pool = pd.read_csv(ROOT / "calibration_0.csv")
        test_points = anchors.index[
            anchors.scaffold.map(assign_folds(anchors.scaffold)) == fold
        ]
        contaminated = pool.copy()
        contaminated.loc[0, "point"] = test_points[0]
        with self.assertRaisesRegex(ValueError, "Calibration membership"):
            freeze_fold(
                fold,
                anchors,
                forecasts,
                contaminated,
                json.loads((SOURCE / "design.json").read_text())["threshold"],
            )


if __name__ == "__main__":
    unittest.main()
