"""Verify explicit labels through the released v17 penalty, donor sampling, and paired prediction."""

import unittest

import numpy as np
import torch

from v17 import DIM, Conditional, Space, batches, build, paired


class Conditions(unittest.TestCase):
    def test_donor_first(self):
        # A training donor with one row gets the same weight as one with 100 rows.
        donor = np.array([0] + [1] * 100 + [2, 3, 4])
        y = np.array([0] * 101 + [1, 0, 1])
        s = Space(
            "toy",
            np.zeros((104, 8), dtype=np.float32),
            y,
            donor,
            np.array([0, 1, 2]),
            np.array([3, 4]),
            np.array(list("abcdefgh")),
            np.eye(8),
        )
        s.validate()
        stream = batches(s, 22)
        counts = np.zeros(5)
        for _ in range(120):
            k, indices = next(stream)
            self.assertTrue((y[indices] == k).all())
            counts += np.bincount(donor[indices], minlength=5)
        self.assertEqual(counts[3:].sum(), 0)
        self.assertLess(abs(counts[0] / (counts[0] + counts[1]) - 0.5), 0.03)
        self.assertEqual(counts[2], 60 * 64)

    def test_explicit_and_stored_labels_agree(self):
        g = Conditional(16, DIM)
        z = torch.randn(64, 16)
        result = paired(g, z)
        self.assertFalse(np.allclose(*result))
        for k in (0, 1):
            labels = torch.full((64,), k, dtype=torch.long)
            with torch.no_grad():
                np.testing.assert_allclose(result[k], g(z, labels).numpy())

    def test_penalty_observes_each_class(self):
        torch.set_num_threads(1)
        outputs = []
        for native in (False, True):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(22)
                trainer, g, d = build(22, native)
                kernel = trainer.penalty.regularizer
                history = []
                original = kernel.penalty

                def inspect_call(*args, original=original, history=history, **kwargs):
                    ts = kwargs["cond_tensors"]
                    label = ts[0].detach().clone() if len(ts) else None
                    history.append((kwargs["is_conditioned"], label))
                    return original(*args, **kwargs)

                kernel.penalty = inspect_call
                rng = np.random.default_rng(2)
                sequence = [0, 1, 1, 0]
                for k in sequence:
                    x = torch.from_numpy(
                        rng.standard_normal((64, 8)).astype(np.float32)
                    )
                    g.select(k)
                    d.select(k)
                    trainer.step(x)
                self.assertEqual(trainer.completed_steps, len(sequence))
                self.assertEqual(len(history), len(sequence))
                for (flag, observed), expected in zip(history, sequence, strict=True):
                    self.assertEqual(flag, native)
                    if native:
                        torch.testing.assert_close(
                            observed, torch.full((64,), expected, dtype=torch.long)
                        )
                    else:
                        self.assertIsNone(observed)
                outputs.append(paired(g, trainer.prior.base.z))
        self.assertFalse(np.array_equal(outputs[0], outputs[1]))


if __name__ == "__main__":
    unittest.main()
