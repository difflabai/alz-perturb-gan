"""Exercise proposal provenance and both numerical paths."""

import unittest

import torch

import ridge_monitor as monitor
import ridge_train as proposal


class Settings(unittest.TestCase):
    def test_proposals_must_match_all_saved_steps(self):
        base = {
            "seed": 22,
            "example_hash": "a",
            "arm": "v21-linear",
            "status": "completed",
            "steps": [{"step": s, "raw": [[1.0]]} for s in (0, 300, 750, 1200)],
        }
        proposal.same(base, base)
        for change in [
            {"seed": 21},
            {"arm": "other"},
            {"example_hash": "b"},
            {"status": "nonfinite"},
            {"steps": [*base["steps"][:3], {"step": 1200, "raw": [[0.0]]}]},
        ]:
            with self.assertRaises(ValueError):
                proposal.same(base, dict(base, **change))


class Sensitivity(unittest.TestCase):
    def evaluate(self, tensor, strict, cast):
        w = tensor.clone().requires_grad_()
        eye = torch.eye(16)
        with monitor.Monitor(strict).watch() as obs:
            a, b = monitor.prior._burg_gram_cholesky(w, eye)
            with self.assertRaises(ValueError), monitor.Monitor(False).watch():
                pass
        self.assertIs(monitor.prior._burg_gram_cholesky, monitor.ORIGINAL)
        ref, g = monitor.ORIGINAL(w.double() if cast else w, eye)
        self.assertTrue(torch.equal(ref, a) and torch.equal(g, b))
        d = torch.autograd.grad(b.sum(), w)[0]
        self.assertTrue(
            torch.isfinite(d).all()
            and torch.equal(d, torch.autograd.grad(g.sum(), w)[0])
        )
        return obs

    def test_ordinary_silent_and_retry(self):
        eye = torch.eye(16)[None]
        for strict in (False, True):
            safe = self.evaluate(eye, strict, False)
            self.assertEqual((safe.silent, safe.retries, safe.changes), (0, 0, 0))
            silent = self.evaluate(eye * 256, strict, strict)
            self.assertEqual(
                (silent.lost, silent.silent, silent.retries, silent.changes),
                (16, 1, 0, int(strict)),
            )
            self.assertGreater(silent.silent_difference, 0)
            failed = eye * 256
            failed[:, 1] = failed[:, 0]
            retry = self.evaluate(failed, strict, True)
            self.assertEqual(
                (retry.calls, retry.lost, retry.retries, retry.silent, retry.changes),
                (1, 16, 1, 0, 0),
            )

    def test_watch_does_not_change_rng_and_unwinds_on_error(self):
        rng = torch.get_rng_state()
        with self.assertRaises(ValueError), monitor.Monitor(True).watch():
            monitor.prior._burg_gram_cholesky(
                torch.eye(16)[None].double(), torch.eye(16)
            )
        self.assertIs(monitor.recipe.should_use_unified_v21_pullback, monitor.DECIDE)
        self.assertIs(monitor.prior.is_singular_local_manifold_batch, monitor.SINGULAR)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))


if __name__ == "__main__":
    unittest.main()
