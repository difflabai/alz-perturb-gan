"""Optional GPU cell sampling with CPU ParticleGAN optimization.

The generator, inputs and gradient are transferred as a single vector in each
direction to avoid per-layer synchronization on busy GPUs. Both arms must use
the same placement. Device-specific RNG and reductions can change the numeric
trajectory versus a GPU-only run. No historic weights are used here.
"""

from __future__ import annotations

import torch
from torch import nn

from model import Observations, critic_features


class RateView(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, z, c, lib, cell_gen):
        mu, theta = self.base.parameters_nb(z, c, lib.size(1), lib, cell_gen)
        # torch.distributions.Gamma's parameter validation forces two device
        # synchronizations. Check the domain on-device before using it.
        torch._assert_async(
            ((theta > 0) & torch.isfinite(theta)).all(), "Invalid dispersion"
        )
        torch._assert_async(((mu > 0) & torch.isfinite(mu)).all(), "Invalid mean")
        return torch.distributions.Gamma(
            theta, theta / mu, validate_args=False
        ).rsample()


def packed_rates(model, z, c, lib, cell_gen, accelerator):
    wrapper = RateView(model)
    named = dict(wrapper.named_parameters())
    fields = [*named.values(), z, c, lib]
    sizes = [p.numel() for p in fields]
    packed = torch.cat([p.reshape(-1) for p in fields]).to(accelerator)
    views = [x.view_as(p) for x, p in zip(packed.split(sizes), fields)]
    weights = dict(zip(named, views[:-3]))
    return torch.func.functional_call(
        wrapper, weights, (*views[-3:], cell_gen), strict=True
    )


class SplitObservations(Observations):
    def __init__(self, data, arm, device, net):
        super().__init__(data, arm, torch.device("cpu"), net)
        self.accelerator = device
        if self.net is not None:
            self.net.to(device)
        self.proj, self.center, self.scale, self.raw_mu, self.raw_sd = [
            v.to(device) for v in (self.w, self.mean, self.sd, self.mu, self.count_sd)
        ]

    def sample(self, model, z, c, lib, g):
        # Only positive observed libraries enter the registered training batches.
        rate = packed_rates(model, z, c, lib, g["cell"], self.accelerator)
        counts = torch.poisson(rate.detach(), generator=g["count"])
        if self.arm == "raw":
            x = ((counts - self.raw_mu) + (rate - rate.detach())) / self.raw_sd
        else:
            y = critic_features(counts, rate, self.center, self.scale)
            x = y @ self.proj if self.arm == "pca" else self.net(y)
        return self.pool(x).cpu()
