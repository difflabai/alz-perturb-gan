"""A label stays with its original draw even when the sampled center is repeated."""

import dataclasses
import unittest
from unittest.mock import patch

import numpy as np
import torch

from balance import synthetic
from control_v21 import read
from label_control import FILE, allowed
from label_fit import MIXED, MODES, RECIPES, SINGLE, Loop, check, fit, training
from v17 import SEEDS, build


class ExplicitLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_original_initial_weights(self):
        for recipe in RECIPES:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(22)
                earlier, g, d = build(22, challenger=recipe.endswith("v21"))
                torch.random.default_generator.manual_seed(22)
                now = Loop(recipe, 22)
                for a, b in ((g, now.g), (d, now.d), (earlier.prior, now.prior)):
                    for x, y in zip(a.parameters(), b.parameters(), strict=True):
                        self.assertTrue(torch.equal(x, y))

    def test_same_observations_both_schedules(self):
        space = synthetic(1)
        for seed in SEEDS:
            a, b = [training(space, seed, k) for k in MODES]
            for _ in range(20):
                single = [next(a), next(a)]
                mixed = [next(b), next(b)]
                for mode, block in ((SINGLE, single), (MIXED, mixed)):
                    for labels, ids in block:
                        check(labels, mode)
                        np.testing.assert_array_equal(space.labels[ids], labels.numpy())
                        self.assertTrue(np.isin(space.donor[ids], space.train).all())
                self.assertCountEqual(
                    np.concatenate([x for y, x in single]),
                    np.concatenate([x for y, x in mixed]),
                )

    def test_changed_held_observations_cannot_affect_fit(self):
        a = synthetic(1)
        b = dataclasses.replace(a, coord=a.coord.copy())
        b.coord[np.isin(b.donor, b.test)] += 8
        self.assertEqual(a.signature(), b.signature())
        for mode in MODES:
            p, q = [fit(data, 22, RECIPES[-1], mode, (2,)) for data in (a, b)]
            self.assertEqual(p["status"].item(), "completed")
            for name in p:
                np.testing.assert_array_equal(p[name], q[name])

    def test_label_validation(self):
        good = torch.arange(64) % 2
        check(good, MIXED)
        for lab in (
            good.float(),
            good[:-1],
            good.reshape(64, 1),
            good + 1,
            torch.zeros_like(good),
        ):
            with self.assertRaises(ValueError):
                check(lab, MIXED)

    def test_repeated_row_both_labels_retained(self):
        space = synthetic(1)
        for recipe in RECIPES:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(22)
                loop = Loop(recipe, 22)
                lab, ids = next(training(space, 22, MIXED))
                record = []

                def capture(net, inputs, record=record):
                    record.append(tuple(t.detach().clone() for t in inputs))

                hook = loop.g.register_forward_pre_hook(capture)
                kernel = loop.penalty.regularizer
                with patch.object(kernel, "penalty", wraps=kernel.penalty) as spy:
                    where = loop.step(1, torch.from_numpy(space.coord[ids]), lab)
                hook.remove()
                self.assertEqual(spy.call_count, 1)
                call = spy.call_args.kwargs
                self.assertTrue(call["is_conditioned"])
                self.assertTrue(torch.equal(call["cond_tensors"][0], lab))
                # v21 also probes a slice during the optimizer step. Verify the
                # labels correspond to exactly those codes in every probe.
                z, passed = record[0]
                self.assertTrue(torch.equal(passed, lab))
                for codes, observed in record[1:]:
                    self.assertTrue(torch.equal(z[: len(codes)], codes))
                    self.assertTrue(torch.equal(lab[: len(codes)], observed))
                a, b = [set(where[lab == k].tolist()) for k in (0, 1)]
                self.assertTrue(a & b)
                self.assertLess(len(a | b), 64)

    def test_gate_rejects_one_failed_seed_or_missing_control(self):
        t = read(FILE)
        with self.assertRaises(ValueError):
            allowed(t.iloc[:-1])
        name = t.arm.iloc[-1]
        mask = t.arm.eq(name) & t.seed.eq(251) & t.test.eq("null")
        t.loc[mask, "size"] = 0.5
        self.assertNotIn(name, allowed(t)[0])
        t.loc[mask, "status"] = "failed"
        self.assertNotIn(name, allowed(t)[0])


if __name__ == "__main__":
    unittest.main()
