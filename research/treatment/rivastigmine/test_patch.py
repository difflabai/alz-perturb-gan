import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from endpoints import BASE, FEATURES, SCORES, joint, verify
from prognosis import fit, roc, split


class Audit(unittest.TestCase):
    def test_direction(self):
        x = pd.DataFrame({"ADAScog_B": [-4, 0, -1, 1], "ADCSADL_B": [-1, 0, 1, 3]})
        self.assertEqual(joint(x).tolist(), [False, True, True, False])

    def test_bad_difference_stops(self):
        x = pd.DataFrame({"ADAScog_A": [17], "ADAScog": [18], "ADAScog_B": [1]})
        with self.assertRaisesRegex(ValueError, "delta"):
            verify(x)

    def test_pretreatment_only(self):
        self.assertEqual(len(FEATURES), 18)
        self.assertFalse(
            any(
                k.endswith(("_G", "_A", "_B")) or k in ["V12", "SubjectID", "Itch"]
                for k in FEATURES
            )
        )
        self.assertTrue(set(SCORES).issubset(FEATURES))

    def test_blocks(self):
        b = np.repeat(np.arange(20), np.arange(20) + 1)
        previous = [set()] * 20
        for n in (6, 13, 19):
            seen = []
            for i, (u, v, _) in enumerate(split(b, n)):
                self.assertFalse(set(b[u]) & set(b[v]))
                self.assertLessEqual(previous[i], set(u))
                previous[i] = set(u)
                self.assertEqual(len(set(b[u])), n)
                seen += list(v)
            self.assertEqual(sorted(seen), list(range(len(b))))

    def test_predictions_do_not_see_held_labels(self):
        b = np.repeat(np.arange(4), 20)
        x = pd.DataFrame(
            np.random.default_rng(4).normal(size=(80, len(FEATURES))), columns=FEATURES
        )
        x["ADAScog_B"] = np.tile([-1, 1], 40)
        x["ADCSADL_B"] = 2
        alt = x.copy()
        alt.loc[b == 0, "ADAScog_B"] *= 9
        alt.loc[b == 0, "ADCSADL_B"] = -4
        a = fit(x, b, 3, trees=3)
        c = fit(alt, b, 3, trees=3)
        for i in [2, 3]:
            for name in a[i]:
                np.testing.assert_allclose(a[i][name][b == 0], c[i][name][b == 0])

    def test_bootstrap_weights(self):
        y = np.array([1, 0, 1, 0])
        p = np.array([0.8, 0.2, 0.5, 0.5])
        # Duplicate one whole block. Count its within-block comparison twice.
        counts = np.array([[2, 2, 1, 1]], float)
        res = roc(y, p, np.array([0, 0, 1, 1]), counts)
        self.assertAlmostEqual(res["within_auc"], 0.75)
        self.assertAlmostEqual(res["within_low"], 2.5 / 3)
        self.assertAlmostEqual(
            res["auc_low"], roc_auc_score(y, p, sample_weight=counts[0])
        )

    def test_totals(self):
        tab = pd.read_csv(BASE / "outcomes.csv").iloc[0]
        self.assertEqual(
            tab.both + tab.only_cog + tab.only_adl + tab.neither, tab.released
        )
        self.assertEqual(tab.both + tab.only_cog, tab.cog_held)
        self.assertEqual(tab.both + tab.only_adl, tab.adl_held)
        self.assertEqual(tab.enrolled, tab.released + tab.unavailable)

    def test_rules(self):
        r = pd.read_csv(BASE / "joint.csv").query("train_blocks==19").set_index("rule")
        self.assertEqual(r.loc["fraction", "within_auc"], 0.5)
        self.assertTrue((r.flagged == r.preserved_flagged + r.loss_flagged).all())
        self.assertTrue((r.loss_missed + r.loss_flagged == 116).all())
        self.assertLess(max(r.auc), 0.70)
        self.assertLess(max(r.within_auc), 0.65)
        self.assertEqual(r.brier.idxmin(), "two_scores")


if __name__ == "__main__":
    unittest.main()
