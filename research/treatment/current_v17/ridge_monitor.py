"""Measure retries and silent diagonal loss without editing ParticleGAN on disk."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
from particlegan import _unified_v21 as recipe
from particlegan._unified_v21 import prior

ORIGINAL = prior._burg_gram_cholesky
DECIDE = recipe.should_use_unified_v21_pullback
SINGULAR = prior.is_singular_local_manifold_batch


class Monitor:
    """One instance per training trajectory. Detached checks consume no RNG draws."""

    def __init__(self, strict):
        self.strict = strict
        self.calls = self.lost_calls = self.retries = self.lost = self.diagonals = 0
        self.max_diff = self.silent_difference = 0.0
        self.first_loss = self.first_retry = 0
        self.changes = 0
        self.routes = self.singular = self.pullbacks = self.geometric_checks = 0
        self.silent = 0

    def route(self, *args, **kwargs):
        self.routes += 1
        used = DECIDE(*args, **kwargs)
        self.pullbacks += int(used)
        return used

    def geometry(self, *args, **kwargs):
        self.geometric_checks += 1
        singular = SINGULAR(*args, **kwargs)
        self.singular += int(singular)
        return singular

    def __call__(self, w, eye):
        if w.dtype != torch.float32 or w.device.type != "cpu":
            raise ValueError("This check is for the original CPU FP32 proposal search")
        self.calls += 1
        single, chol = ORIGINAL(w, eye)
        retried = single.dtype == torch.float64
        with torch.no_grad():
            # Observe the actual FP32 product on successful calls. A failed call
            # returned only the FP64 product, so repeat its original FP32 product.
            gram = single.detach()
            if retried:
                if w.shape[-2:] != (16, 16):
                    raise ValueError("Unknown shape")
                g = torch.bmm(w, w.mT)
                gram = 0.5 * (g + g.mT)
            d = gram.diagonal(dim1=-2, dim2=-1)
            n = int(((d + 1e-3) == d).sum())
            self.diagonals += d.numel()
            self.lost += n
            self.lost_calls += int(n > 0)
            self.retries += int(retried)
            self.silent += int(n > 0 and not retried)
            if n and not self.first_loss:
                self.first_loss = self.calls
            if retried and not self.first_retry:
                self.first_retry = self.calls
            if not retried:
                _, double = ORIGINAL(w.detach().double(), eye)

                def logdet(m):
                    return 2 * m.diagonal(dim1=-2, dim2=-1).double().log().sum(dim=-1)

                gap = (logdet(chol) - logdet(double)).abs().max().item()
                if not torch.isfinite(torch.tensor(gap)):
                    raise ValueError("Nonfinite comparison")
                self.max_diff = max(self.max_diff, gap)
                if n:
                    self.silent_difference = max(self.silent_difference, gap)
        if self.strict and n and not retried:
            self.changes += 1
            # Recompute outside no_grad. Keep the model's 0.001 coefficient.
            return ORIGINAL(w.double(), eye)
        return single, chol

    @contextmanager
    def watch(self):
        if prior._burg_gram_cholesky is not ORIGINAL:
            raise ValueError("More than one precision check in this process")
        with (
            patch.object(prior, "_burg_gram_cholesky", self),
            patch.object(recipe, "should_use_unified_v21_pullback", self.route),
            patch.object(prior, "is_singular_local_manifold_batch", self.geometry),
        ):
            yield self
