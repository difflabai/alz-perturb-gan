"""Regression checks for the v21 study. Exercises the installed penalty and both controls."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from score_v21 import BASE, comparison
from fit_v21 import FOLDS
from v17 import STEPS, SEEDS
import torch

from balance import synthetic
from control_v21 import FILE, allowed, read, challenge
from fit_v21 import check_state
from replay_audit import verify
from v17 import VERSION, WHEEL_SHA256, build


class Upgrade(unittest.TestCase):
    def test_no_missing_seed_or_fold_and_no_ties(self):
        new = "v21 separate"
        score = pd.DataFrame(
            [
                dict(
                    cohort=c,
                    method=m,
                    updates=n,
                    fold=f,
                    seed=s,
                    energy=float(m != new),
                    contrast_error=float(m != new),
                )
                for c in ["held_out", "external"]
                for m in [*BASE, new]
                for f in FOLDS
                for n in ([0] if m in BASE[:2] else STEPS)
                for s in ([0] if m in BASE[:2] else SEEDS)
            ]
        )
        self.assertTrue(comparison(score, [new]).passes.all())
        for bad in (
            score.iloc[:-1],
            score[score.fold.ne(FOLDS[-1])],
            pd.concat([score, score.tail(1)]),
            score.assign(energy=score.energy.mask(score.index == len(score) - 1)),
        ):
            with self.assertRaises(ValueError):
                comparison(bad, [new])

        def loses(mask, val):
            table = score.copy()
            table.loc[table.method.eq(new) & mask, "energy"] = val
            self.assertFalse(comparison(table, [new]).passes.all())

        loses(score.cohort.eq("external"), 1)
        loses(score.cohort.eq("held_out") & score.fold.isin(FOLDS[:2]), 1)
        loses(score.cohort.eq("held_out") & score.fold.eq(FOLDS[1]), 4)

    def test_penalty_labels(self):
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(22)
            trainer, g, d = build(22, challenger=True)
            self.assertEqual(trainer.recipe.name, "unified_v21")
            self.assertEqual(build(22)[0].recipe.name, "unified_v17")
            kernel = trainer.penalty.regularizer
            original = kernel.penalty
            labels = []

            def inspect(*args, **kwargs):
                self.assertTrue(kwargs["is_conditioned"])
                labels.append(kwargs["cond_tensors"][0].detach().clone())
                return original(*args, **kwargs)

            kernel.penalty = inspect
            for k in (0, 1):
                g.select(k)
                d.select(k)
                trainer.step(torch.randn(64, 8))
            self.assertEqual(len(labels), 2)
            for k in (0, 1):
                torch.testing.assert_close(
                    labels[k], torch.full((64,), k, dtype=torch.long)
                )

    def test_no_donor_leakage_and_replay(self):
        sp = synthetic(1)
        a = challenge(sp, 22, "separate", [2, 4])
        sp.coord[np.isin(sp.donor, sp.test)] *= 100.0
        b = challenge(sp, 22, "separate", [2, 4])
        for k, v in a.items():
            np.testing.assert_array_equal(v, b[k])

    def test_ineligible_or_missing_controls(self):
        a = read(FILE)
        self.assertEqual(allowed(a), ["separate"])
        b = a.copy()
        b.loc[b.test.eq("null") & b.seed.eq(251) & b.updates.eq(3000), "size"] = 0.5
        self.assertEqual(allowed(b), [])
        c = a.copy()
        c.loc[c.test.eq("shift") & c.seed.eq(22) & c.updates.eq(3000), "cosine"] = (
            0.8999
        )
        self.assertEqual(allowed(c), [])
        for bad in (
            a.iloc[1:],
            a.assign(recipe="default"),
            a.assign(release="0.18.1"),
            a.assign(updates=3000),
        ):
            with self.assertRaises(ValueError):
                allowed(bad)

    def test_same_draws_are_required(self):
        a = challenge(synthetic(0), 251, "separate", [2, 4, 6])
        for k, n in zip((2, 4, 6), (750, 1500, 3000), strict=True):
            a["support_" + str(n)] = a.pop("support_" + str(k))
        a.update(
            training_sha256=np.array("test"),
            mode=np.array("separate"),
            seed=np.array(251),
            steps=np.array([750, 1500, 3000]),
            recipe=np.array("unified_v21"),
            release=np.array(VERSION),
            wheel_sha256=np.array(WHEEL_SHA256),
        )
        check_state(a, "separate", "test", 251)
        a["support_3000"][0, 2, 1] += 1
        with self.assertRaises(ValueError):
            check_state(a, "separate", "test", 251)

    def test_replay_cannot_change_a_result(self):
        with TemporaryDirectory() as tmp:
            old, new = [Path(tmp) / label for label in ("old", "new")]
            records = {}
            for root, version in [(old, b"old"), (new, b"new")]:
                root.mkdir()
                (root / "train.py").write_bytes(version)
                (root / "lock.json").write_text(
                    json.dumps({"file": sha256(version).hexdigest(), "score": 3})
                )

            def check():
                records["lock.json"] = {
                    k: sha256((p / "lock.json").read_bytes()).hexdigest()
                    for k, p in (("original", old), ("replay", new))
                }
                return verify(old, new, records)

            self.assertEqual(check(), 1)
            f = new / "lock.json"
            f.write_text(f.read_text().replace('"score": 3', '"score": 4'))
            with self.assertRaises(ValueError):
                check()


if __name__ == "__main__":
    unittest.main()
