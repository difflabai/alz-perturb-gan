"""Audit the unranked panel and the separation of measurements from proxies."""

import unittest

import numpy as np
import pandas as pd

from compare import HERE, ROOT, enroll, read

EXPECTED = {
    "copd": (4563, 440, 89, 27, 144, 385, 11, 11),
    "osteo": (1259, 186, 143, 58, 140, 188, 7, 8),
    "alz": (1583, 172, 21, 2, 8, 185, 4, 3),
}


class AdditionalMeasurements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg, cls.cfg = enroll()
        cls.which = cls.cfg["study"]
        cls.t = read(HERE / "concentrations.csv.gz")
        cls.r = read(HERE / "results.csv")
        cls.v = read(HERE / "in_range.csv")
        cls.current = read(HERE / "current.csv")
        cls.old = read(ROOT / "coverage/current.csv")
        cls.extra = cls.r[cls.r.group == "added"]
        cls.counts = EXPECTED[cls.which]

    def test_enrollment(self):
        n, old, new, *_ = self.counts
        q = self.reg
        self.assertEqual(len(q), n)
        for attr in ("key", "inchikey"):
            self.assertTrue(q[attr].is_unique and q[attr].notna().all())
        self.assertEqual(set(q.key), set(self.t.key))
        self.assertEqual(len(self.extra), new)
        self.assertEqual(len(self.old), old)
        self.assertFalse(q.loc[q.group == "added", "has_10"].any())
        self.assertFalse(self.t[self.t.key.isin(self.extra.key)].pert_dose.eq(10).any())
        self.assertEqual(set(read(HERE / "products.csv").key), set(self.current.key))
        sig = read(HERE / "signatures.csv.gz")
        self.assertTrue(sig.sig_id.is_unique)
        self.assertFalse(set(sig.sig_id) & set(read(HERE / "excluded.csv.gz").sig_id))
        self.assertEqual(len(sig), self.t.records.sum())
        self.assertTrue(self.t.records.eq(self.t.observed).all())
        self.assertTrue(self.t.pert_dose.between(0, 10, inclusive="right").all())

    def test_pairs_by_independent_sort(self):
        t = self.t.sort_values(["key", "pert_dose"])
        levels = t.groupby("key").pert_dose.agg(list).to_dict()
        for r in self.reg.itertuples():
            p = r.peak_1 if np.isfinite(r.peak_1) else r.peak_2
            high = max((a for a in levels[r.key] if a <= p), default=np.nan)
            low = max((a for a in levels[r.key] if a <= high / 2), default=np.nan)
            for x, y in [(p, r.peak), (high, r.high), (low, r.low)]:
                self.assertTrue((pd.isna(x) and pd.isna(y)) or x == y, r.key)
        self.assertEqual(self.extra.low_dose.count(), self.counts[3])
        pairs = self.extra.dropna(subset=["low_dose"])
        self.assertTrue(pairs.result.eq("RNA miss").all())
        self.assertTrue(
            (pairs[["high_score", "low_score"]].min(axis=1) <= self.cfg["cutoff"]).all()
        )
        windows = read(HERE / "windows.csv")
        self.assertFalse(
            windows[windows.key.isin(self.extra.key)].result.eq("both clear").any()
        )

    def test_previous_decisions_preserved(self):
        ids = set(self.old.key) | set(self.extra.key)
        self.assertEqual(len(ids), len(self.current))
        self.assertEqual(ids, set(self.current.key))
        pd.testing.assert_frame_equal(
            self.current[self.current.key.isin(self.old.key)].reset_index(drop=True),
            self.old,
        )
        self.assertEqual(self.current.result.eq("Fell short").sum(), self.counts[4])
        self.assertEqual(
            self.current.result.eq("Too little data").sum(), self.counts[5]
        )
        self.assertFalse(self.current.result.eq("Passed both checks").any())
        # A later exposure audit publishes current decisions separately.
        baseline = read(HERE.parent / "bounds/decisions.csv").set_index("key")
        self.assertEqual(
            baseline.previous.to_dict(), self.current.set_index("key").result.to_dict()
        )

    def test_checks_are_separate(self):
        v = self.v
        self.assertTrue(v.pert_dose.le(v.peak).all())
        self.assertEqual(v.support.sum(), self.counts[-2])
        self.assertEqual(v.pg_support.sum(), self.counts[-1])
        if self.which == "copd":
            self.assertFalse((v.consistent & v.support).any())
        elif self.which == "osteo":
            trace = read(HERE / "bortezomib.csv")
            bone = trace[trace.cell_iname == "THP1"]
            self.assertEqual(
                (len(bone), bone.qc_pass.sum(), bone.eligible.sum()), (5, 1, 1)
            )
            self.assertTrue(bone.eligible.eq(bone.qc_pass.eq(1)).all())
            self.assertEqual(
                self.current[self.current.name == "bortezomib"].result.item(),
                "Too little data",
            )
        else:
            n = read(HERE / "neurons.csv")
            self.assertEqual(len(n), 119)
            self.assertEqual(n.group.eq("added").sum(), 10)
            self.assertTrue(
                n.joint.eq(
                    (n.survival >= 0.90) & (n.ab42 <= 0.8) & (n.ratio <= 1)
                ).all()
            )
            self.assertEqual(n.loc[n.joint, "name"].tolist(), ["trifluoperazine"])


if __name__ == "__main__":
    unittest.main()
