"""Test one-time interception, preservation of the current API and paired scoring."""

import unittest

import numpy as np
import torch
from particlegan import get_recipe

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_initial as model
    import linked_initial_eval as e
require_local(model, e)


class Initialization(unittest.TestCase):
    def test_single_call(self):
        distance = torch.cdist
        x = torch.tensor(
            [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]
        ).repeat_interleave(16, 0)
        for k in model.SOURCES:
            reg = get_recipe(
                "unified_" + k, batch_size=64, num_particles=64
            ).make_prior_regularizer()
            orig = type(reg).update_quantizer
            audit = model.bind(reg, k)
            reg.update_quantizer(x)
            self.assertAlmostEqual(
                audit["var"], x.var(dim=0, unbiased=False).mean().item() / 48, places=10
            )
            self.assertEqual(audit["updates"], 1)
            reg.update_quantizer(x)
            self.assertEqual(audit["updates"], 2)
            self.assertEqual(audit["corrected"], 1)
            self.assertEqual(audit["original"], 1)
            self.assertIs(type(reg).update_quantizer, orig)
            self.assertIs(distance, torch.cdist)

    def test_tiny_gap(self):
        x = torch.arange(48, dtype=torch.float32) * 2**-16 + 1
        z = torch.stack([x, x * 0 - 1], dim=1)
        f = model.InitialOnly()
        d = f.cdist(z, z)
        self.assertAlmostEqual(d[0, 1].item(), 2**-16, places=14)
        self.assertEqual(model.reference(z, z), 2**-36)
        with self.assertRaises(ValueError):
            f.cdist(z, z)
        with self.assertRaises(ValueError):
            model.InitialOnly().cdist(z, z.clone())

    def test_lock(self):
        x, f, d = model.frozen()
        self.assertEqual(len(d), len(list(model.tasks(x))) * len(model.a.STEPS))
        with self.assertRaises(ValueError):
            model.verify(f, d.assign(corrected=2))
        with self.assertRaises(ValueError):
            model.verify(f.iloc[:-1], d)
        with self.assertRaises(ValueError):
            e.make_table(x, f.iloc[1:])

    def test_paired(self):
        data = model.read(model.OUT / "initial_predictions.csv")
        data = data[data.fold != "joint"]
        baseline = model.read(model.OUT / "trials.csv")
        compared = model.read(model.OUT / "initial_paired.csv")
        self.assertEqual(len(compared), len(model.a.STEPS) * len(model.SOURCES))
        for u in compared.itertuples():
            a = u.method + "_" + str(u.step)
            b = "fix" + a
            if u.step == 3000:
                np.testing.assert_allclose(
                    data.set_index("trial").loc[baseline.trial, a], baseline[a]
                )
            np.testing.assert_allclose(
                data[b], (data[b + "_22"] + data[b + "_251"]) / 2
            )
            errors = (
                (data[[a, b]].subtract(data.y, axis=0)).abs().groupby(data.key).mean()
            )
            self.assertAlmostEqual(u.stock, errors[a].mean())
            self.assertAlmostEqual(u.patched, errors[b].mean())
            self.assertAlmostEqual(u.change, u.patched - u.stock)
            self.assertEqual(u.won, (errors[b] < errors[a]).sum())
            self.assertEqual(u.tied, (errors[b] == errors[a]).sum())
