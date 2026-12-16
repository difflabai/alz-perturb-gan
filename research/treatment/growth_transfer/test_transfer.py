"""Run with python -B -m unittest test_transfer from the growth_transfer folder."""

import contextlib
import io
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from assess_transfer import compare, top, weights
from impact import SITE, examine, panels, samples
from locked import verify_freeze
from register import register
from results_io import KEY, join, read
from sensitivity import closer, controls


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.observed = read(Path("observations.csv"))
        cls.predicted = read(Path("predictions_100.csv.gz"))
        cls.s = read(Path("scores.csv"))

    def test_locked_data(self):
        register(True)
        meta = verify_freeze()
        self.assertEqual(meta["release"], "0.18.1")
        self.assertTrue(
            {"answers.csv", "sanger_results.csv.gz"}.isdisjoint(meta["hashes"])
        )
        for f in ("holdout.csv", "sanger.csv", "sanger_layout.csv.gz"):
            self.assertTrue(
                {"warning", "ptc", "signal", "A549", "THP1", "below"}.isdisjoint(
                    read(Path(f))
                )
            )
        self.assertEqual(len(self.predicted), 1104)
        self.assertEqual(len(self.s), 264)
        self.assertTrue(self.s.unknown.eq(0).all())

    def test_family_exclusion(self):
        ids = read(Path("families.csv"))
        held = ids[ids.role.isin(["listed", "no features"])]
        self.assertEqual(len(held), 593)
        tr = read(Path("development.csv"))
        self.assertTrue(set(held.family).isdisjoint(tr.family))
        self.assertTrue(set(tr.family).isdisjoint(self.observed.family))
        self.assertEqual(
            (len(tr), tr.key.nunique(), tr.family.nunique()), (991, 155, 152)
        )
        folds = read(Path("folds.csv"))
        self.assertTrue(folds.groupby("family").cv.nunique().eq(1).all())
        self.assertEqual(set(folds[folds.cv.ge(0)].key), set(tr.key))
        self.assertEqual(set(folds[folds.cv.lt(0)].key), set(self.observed.key))

    def test_matches(self):
        q = pd.DataFrame(
            {
                "key": ["a"] * 4,
                "source": ["X", "Y", "X", "Z"],
                "level": [0.5, 2, 1.75, 8.01],
            }
        )
        g = pd.DataFrame({"key": ["a", "a"], "prism_level": [1, 4], "median": [80, 79]})
        joined = join(q, g)
        self.assertEqual(joined.level.to_list(), [1.75, 2])
        self.assertTrue(joined.prism_level.eq(1).all())
        o = self.observed
        self.assertTrue(o["median"].ge(80).all())
        self.assertTrue(o.warning.eq(o.ptc.lt(80)).all())
        self.assertFalse(o.duplicated(KEY).any())
        self.assertTrue(
            np.maximum(o.level / o.prism_level, o.prism_level / o.level)
            .le(2.000000001)
            .all()
        )
        self.assertTrue(np.allclose(o.assign(w=weights(o)).groupby("key").w.sum(), 1))

    def test_picks_and_missing_bounds(self):
        p = read(Path("picks.csv"))
        self.assertTrue(p.groupby(["test", "method"]).key.nunique().eq(10).all())
        self.assertTrue(p.groupby(["test", "method"]).size().eq(10).all())
        for (q, method), data in p.groupby(["test", "method"]):
            chosen = top(self.predicted[self.predicted.test.eq(q)], method)
            self.assertEqual(data.key.to_list(), chosen.key.to_list())
        self.assertTrue(self.s.min_fraction.eq(self.s.max_fraction).all())

    def test_blood_restriction(self):
        z = self.observed
        self.assertTrue(
            z.within.eq(z[["level", "prism_level"]].max(axis=1).le(z.peak)).all()
        )
        self.assertFalse((z.all_references & ~z.within).any())
        restricted = z[z.test.eq("Sanger") & z.within]
        self.assertEqual(
            (len(restricted), restricted.key.nunique(), restricted.warning.sum()),
            (68, 26, 3),
        )
        self.assertEqual(
            set(restricted[restricted.warning.eq(1)].name),
            {"bortezomib", "docetaxel anhydrous"},
        )
        for method, hits in {
            "Curve": [9, 6, 6, 7, 2, 2],
            "Median": [4, 2, 2, 3, 1, 1],
            "ParticleGAN repeat": [10, 6, 6, 8, 2, 2],
        }.items():
            self.assertEqual(self.s[self.s.method.eq(method)].hits.to_list(), hits)

    def test_control_identity_and_selection(self):
        data = read(Path("sanger_results.csv.gz"))
        d = data[data.control.eq("NC-1") & data.n.ge(100) & data.identity.eq("exact")]
        self.assertEqual(d.key.nunique(), 39)
        self.assertEqual(set(samples(data, "NC-1")), set(d.key))
        self.assertTrue(set(read(Path("sanger.csv")).key).issubset(d.key))
        paired = read(Path("paired_controls.csv"))
        self.assertEqual(len(paired), 192)
        self.assertEqual((paired.warning_solvent != paired.warning_untreated).sum(), 1)
        self.assertEqual(panels.outcome(None, 79), panels.WARNING)
        self.assertEqual(panels.outcome(None, 80), panels.MISSING_LEVEL)
        self.assertEqual(panels.outcome(80, 80), panels.KEPT)
        prev = read(Path("followups.csv"))
        self.assertEqual(len(prev), {"copd": 56, "osteo": 26, "alz": 43}[SITE])
        added = read(Path("additional_checks.csv"))
        fresh = added[added.eligible.eq(1)]
        self.assertEqual(len(fresh), 1)
        self.assertTrue((2 * fresh.low_uM <= fresh.high_uM).all())
        self.assertTrue((fresh.high_uM <= fresh.peak_low).all())
        self.assertTrue(set(prev.key).isdisjoint(fresh.key))

    def test_training_status(self):
        self.assertEqual(
            json.loads(Path("run_100_22.json").read_text())["failure"],
            ["Numerical failure at step 14"],
        )
        self.assertEqual(
            json.loads(Path("run_100_251.json").read_text())["failure"], []
        )
        self.assertEqual(
            json.loads(Path("run_50_22.json").read_text())["failure"],
            ["Numerical failure at step 20"],
        )

    def test_rebuild(self):
        with contextlib.redirect_stdout(io.StringIO()):
            compare(True, False)
            controls(True)
            closer(True)
            examine(True)


if __name__ == "__main__":
    unittest.main()
