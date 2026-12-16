"""Checks that cannot be replaced by a passing score or an extra plate."""

import contextlib
import io
import json
import unittest

import numpy as np
import pandas as pd

import agreement
import recheck
from overview import summarize
from tables import HERE, LEVEL, VIEWS, calibration, frame, rank, tables


class Individual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = json.loads((HERE.parent / "extended/summary.json").read_text())[
            "study"
        ]
        cls.overview = frame(HERE / "overview.csv").set_index("study")
        cls.plate = frame(HERE / "plates.csv.gz")
        cls.scores = frame(HERE / "well_scores.csv.gz")
        cls.levels = frame(HERE / "levels.csv.gz")
        cls.observed = frame(HERE / "review.csv")
        cls.control = frame(HERE / "solvent_wells.csv.gz")
        cls.cut = frame(HERE / "cutoffs.csv").set_index("view").cutoff

    def test_identifiers(self):
        raw = frame(HERE.parent / "quality/wells.csv.gz")
        listed = self.scores[self.scores.role.eq("listed")]
        pd.testing.assert_frame_equal(
            raw, listed[raw.columns].reset_index(drop=True), check_exact=True
        )
        self.assertEqual(len(self.observed), len(set(raw.key)))
        self.assertEqual(set(raw.key), set(self.observed.key))
        self.assertTrue(self.scores.sample_id.is_unique)
        self.assertTrue(self.scores.qc_pass.isin([0, 1]).all())
        self.assertTrue(self.scores.qc_pass.eq(1).equals(self.scores.direct.notna()))
        self.assertTrue(self.scores.qc_pass.eq(1).equals(self.scores.separate.notna()))
        self.assertEqual(
            len(self.scores.merge(self.control, on=["rna_plate", "rna_well"])), 0
        )

    def test_technical_repeats(self):
        c = self.scores[self.scores.qc_pass.eq(1)]
        count = c.groupby(LEVEL).rna_plate.nunique()
        u = self.levels.set_index(LEVEL)
        self.assertTrue(u.plates.eq(count).all())
        self.assertFalse(self.plate.duplicated([*LEVEL, "rna_plate"]).any())
        ordered = self.plate.sort_values([*LEVEL, "rank"])
        self.assertTrue(ordered.rna_plate.map(rank).eq(ordered["rank"]).all())
        for field in VIEWS:
            index = ordered.groupby(LEVEL)[field].first()
            start = "first" if field == "direct" else "first_pg"
            np.testing.assert_array_equal(index, u[start])
            self.assertTrue(u["later_" + field].notna().equals(u.plates.ge(2)))
        both = ordered.groupby(LEVEL)["direct"].last()
        use = u.plates.eq(2)
        np.testing.assert_allclose(u.loc[use, "later_direct"], both[use], atol=1e-12)
        one = u.plates.eq(1)
        np.testing.assert_allclose(
            u.loc[one, "direct"], u.loc[one, "first"], atol=1e-12
        )
        self.assertTrue(u.fewest_controls.ge(4).equals(u.adjusted_direct.notna()))

    def test_no_family_overlap(self):
        q = self.levels
        dev = q[q.role.eq("development")]
        held = q[q.role.eq("listed")]
        self.assertFalse(set(dev.family) & set(held.family))
        self.assertEqual(len(dev), {"copd": 472, "osteo": 205, "alz": 165}[self.study])
        for arm in ["direct", "separate", "combined_direct", "combined_separate"]:
            self.assertAlmostEqual(calibration(dev, arm), self.cut[arm])
        with self.assertRaises(ValueError):
            calibration(held, "direct")
        with self.assertRaises(ValueError):
            calibration(pd.concat([dev, dev.head(1)]), "direct")

    def test_must_have_both_levels(self):
        self.assertEqual(recheck.select([1, 2, 3, 4], 3), (3, 1))
        self.assertEqual(recheck.select([1, 2, 3, 4], 4), (4, 2))
        self.assertEqual(recheck.select([1, 2, 3, 4], 0), (None, None))
        yes = {"plates": 2, "lowest": 0.11, "highest": 0.135, "direct": 0.14}
        no = dict(yes, lowest=0.01, highest=0.1, direct=0.1)
        mixed = dict(yes, lowest=0.09)
        self.assertEqual(recheck.check_pair(yes, None, 0.1), recheck.EMPTY)
        self.assertEqual(
            recheck.check_pair(yes, dict(no, plates=1), 0.1), recheck.SINGLE
        )
        self.assertEqual(recheck.check_pair(yes, no, 0.1), recheck.FAIL)
        self.assertEqual(recheck.check_pair(yes, yes, 0.1), recheck.PASS)
        self.assertEqual(recheck.check_pair(yes, mixed, 0.1), recheck.MIXED)
        self.assertEqual(recheck.state(dict(no, direct=0.11), 0.1), recheck.MIXED)
        self.assertEqual(recheck.state(dict(yes, lowest=np.nan), 0.1), recheck.EMPTY)

    def test_frozen_pairs(self):
        prior = frame(HERE.parent / "exposure_gaps/pairs.csv")
        observed = frame(HERE / "original.csv")
        fields = ["key", "higher_uM", "lower_uM", "boundary_uM"]
        pd.testing.assert_frame_equal(prior[fields], observed[fields], check_exact=True)
        self.assertTrue(observed.original.eq(prior.result).all())
        self.assertTrue(
            observed.loc[observed.plates.eq("above"), "growth"].eq("warning").all()
        )
        r = self.observed
        missing = r[r.original.eq(recheck.MISSING)]
        self.assertEqual(missing.any_aggregate_pair.sum(), 0)
        self.assertEqual(missing.any_repeat_pair.sum(), 0)
        self.assertFalse(
            (r.reference.isin(["none", "total upper bound"]) & r.paired.eq(1)).any()
        )
        opened = frame(HERE / "open_levels.csv")
        self.assertTrue(opened.loc[opened.added.eq(1), "plates"].eq(1).all())
        self.assertEqual(len(opened), int(missing.in_range.sum()))
        self.assertEqual(int(missing.added.sum()), int(opened.added.sum()))
        plans = frame(HERE / "plans.csv")
        self.assertTrue(plans.groupby("key").size().eq(2).all())
        self.assertTrue(plans[plans.match.eq("exact")].new.eq(0).all())

    def test_repeat_rate(self):
        r = self.levels
        t = r[r.role.eq("listed") & r.plates.ge(2)]
        a = t["first"].gt(self.cut.direct)
        b = t.later_direct.gt(self.cut.direct)
        raw = self.overview.loc[self.study]
        self.assertEqual(
            (len(t), a.sum(), (a & b).sum()),
            (raw.tested_levels, raw.above_first, raw.repeated),
        )
        self.assertEqual((b & ~a).sum(), raw.other_only)
        self.assertTrue(self.overview.any_pair_repeated.eq(0).all())
        self.assertEqual(self.overview.questions.sum(), 711)
        self.assertEqual(self.overview.recovered_levels.sum(), 162)
        self.assertEqual(self.overview.medicines.sum(), 61)
        self.assertEqual(self.overview.pairs.sum(), 45)
        self.assertEqual(self.overview.two_levels_above.sum(), 0)
        self.assertEqual(self.overview.above_threshold.sum(), 1)
        self.assertEqual(
            self.overview.loc[self.study].to_dict(),
            {k: v for k, v in summarize(HERE, self.study).items() if k != "study"},
        )

    def test_patient_context(self):
        if self.study == "alz":
            self.assertEqual(int(self.control.direct.gt(self.cut.direct).sum()), 73)
            self.assertEqual(len(self.control), 1286)
            return
        external = frame(HERE / "other_views.csv.gz")
        a = self.levels[self.levels.role.eq("listed")].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            external[LEVEL + ["direct", "separate"]],
            a[LEVEL + ["direct", "separate"]],
            check_exact=True,
        )
        if self.study == "copd":
            b = external[external.name.eq("bupropion")].sort_values("pert_dose")
            self.assertTrue(
                b.consistent.eq(b.positive.ge(5) & b["median"].gt(0.05)).all()
            )
            first = b.iloc[0]
            self.assertEqual((first.positive, first.plates), (1, 1))
            self.assertGreater(first.direct, self.cut.direct)
            self.assertGreater(first.separate, self.cut.separate)
            self.assertGreater(first.adjusted_direct, self.cut.direct)
            self.assertLess(b.iloc[1].direct, self.cut.direct)
            self.assertTrue(pd.isna(first.score))
        else:
            self.assertTrue(external.external.gt(0.05).equals(external.consistent))
            x = external[external.name.eq("pralatrexate")].sort_values("pert_dose")
            self.assertFalse(x[x.pert_dose.between(0.35, 1.15)].consistent.any())
            s = external[external.name.eq("secnidazole")]
            self.assertTrue(s.direct.le(self.cut.direct).all())

    def test_replay(self):
        with contextlib.redirect_stdout(io.StringIO()):
            tables(HERE, True)
            agreement.run(HERE, True)
            recheck.review(HERE, True)


if __name__ == "__main__":
    unittest.main()
