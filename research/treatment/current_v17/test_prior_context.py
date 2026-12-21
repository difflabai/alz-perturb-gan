"""Checks for links to other assays. Missing data never count as failures."""

import unittest

import pandas as pd

import prior_context as context


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.frame, self.counts = context.compute()

    def test_order(self):
        f = self.frame
        self.assertEqual(f[context.PG].tolist(), list(range(1, len(f) + 1)))
        self.assertEqual(f.picked.sum(), 5)
        self.assertTrue(f.key.is_unique)
        self.assertTrue(
            (
                self.counts[["passed", "failed", "unresolved"]].sum(axis=1)
                == self.counts.n
            ).all()
        )
        self.assertTrue(self.counts.loc[self.counts.rows == "five", "n"].eq(5).all())

    def test_salt_and_stereo(self):
        t = self.frame.iloc[:1][["key"]]
        other = t.assign(value=1.0)
        for bad in [pd.concat([other, other]), other.assign(key="no structure")]:
            with self.assertRaises(ValueError):
                context.join(t, bad, "value", "measured")
        different = other.assign(key=t.key.str[:15] + "AAAAAAAAAA-N")
        missing = context.join(t, different, "value", "measured")
        self.assertFalse(missing.measured.any())
        self.assertTrue(missing.value.isna().all())

    def test_findings(self):
        f = self.frame
        self.assertEqual(len(f), {"copd": 28, "osteo": 12, "alz": 20}[context.D])
        if context.D == "alz":
            self.assertEqual(
                f.ATP_readings.value_counts().to_dict(), {0: 10, 2: 7, 4: 3}
            )
            self.assertEqual(
                f.loc[f.result == "pass", "ATP_below_minus_one"].tolist(), [2, 4, 4]
            )
            self.assertTrue(f.ATP_below_minus_one[f.ATP_readings == 0].isna().all())
        elif context.D == "copd":
            self.assertEqual(f.airway.sum(), 10)
            self.assertTrue(f.growth_test[f.airway].eq("fail").all())
            self.assertEqual(f.display[f.measured_rna].tolist(), ["SEMAXANIB"])
        else:
            self.assertEqual(f.formation.sum(), 3)
            self.assertFalse(f.loc[f.formation, "reported"].eq(True).any())
            self.assertTrue(f.loc[~f.formation, "reported"].isna().all())


if __name__ == "__main__":
    unittest.main()
