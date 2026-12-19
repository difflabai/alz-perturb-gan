"""Explicit per-draw labels with the release component API, no label lookup by particle."""

import copy

import numpy as np
import torch
from particlegan import (
    InputNoise,
    bind_formulation_records,
    critic_g_step_mode,
    get_recipe,
    init,
    scale_learning_rates,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward
from particlegan.training import input_noise_std, output_noise_std

from balance import balanced_batches
from v17 import DIM, HERE, SEEDS, STEPS, VERSION, Conditional, batches, configuration

ROOT = HERE / "labels"
RECIPES = ("unified_v17", "unified_v21")
MIXED = "mixed"
SINGLE = "alternating"
MODES = (SINGLE, MIXED)


def stream(seed):
    return torch.Generator().manual_seed(seed)


def training(space, seed, mode):
    if mode not in MODES:
        raise ValueError("Unknown label assignment")
    if mode == MIXED:
        yield from balanced_batches(space, seed)
    else:
        for k, ids in batches(space, seed):
            yield torch.full((len(ids),), k, dtype=torch.long), ids


def check(labels, mode):
    if labels.dtype != torch.long or labels.shape != (64,):
        raise ValueError("Expected one integer class per draw")
    n = torch.bincount(labels, minlength=2)
    if len(n) != 2 or n[0].item() not in ((32,) if mode == MIXED else (0, 64)):
        raise ValueError("Wrong batch composition")


class Loop:
    """One initialized component loop. No hooks on the generator or critic."""

    def __init__(self, name, seed):
        spec = configuration()
        if name not in RECIPES or seed not in SEEDS or VERSION != "0.19.0":
            raise ValueError("Unregistered component test")
        settings = spec["variants"]["primary"].copy()
        sigma = settings.pop("prior_sigma")
        self.recipe = r = get_recipe(name, **spec["settings"], **settings)
        self.g = Conditional(r.z_dim, DIM)
        self.d = Conditional(DIM, 1)
        init.deterministic_orthogonal_(self.g, seed=seed)
        init.deterministic_orthogonal_(self.d, seed=seed + 1)
        self.prior = r.make_prior(sigma=sigma)
        self.loss = r.make_loss()
        self.opt, self.critic_opt = r.make_optimizers(
            self.g, self.d, self.prior, ema_critic=copy.deepcopy(self.d)
        )
        self.spread = r.make_prior_regularizer(prior=self.prior)
        self.penalty = r.make_critic_penalty(self.critic_opt)
        bind_formulation_records(
            r, self.critic_opt, self.loss, self.spread, generator=self.g
        )
        self.rates = [
            [p["lr"] for p in opt.param_groups] for opt in (self.opt, self.critic_opt)
        ]
        self.latent = stream(seed + 2)
        self.random = stream(seed + 6)
        self.noise = stream(seed + 4)
        self.critic = InputNoise(self.d, generator=self.noise)

    @torch.no_grad()
    def support(self):
        z = self.prior.z
        return np.stack(
            [
                self.g(z, torch.full((len(z),), k, dtype=torch.long)).numpy()
                for k in (0, 1)
            ]
        )

    def step(self, step, real, labels):
        if len(real) != len(labels):
            raise ValueError("Label alignment")
        r = self.recipe
        scale_learning_rates(
            step - 1,
            r,
            (self.opt, self.critic_opt),
            self.rates,
            self.prior,
            penalty=self.penalty,
        )
        self.critic.std = input_noise_std(r, step - 1)
        sigma = output_noise_std(r, step - 1)
        z, where = self.prior.sample(
            len(real), generator=self.latent, noise_generator=self.random
        )
        fake = self.g(z, labels)
        if sigma:
            fake = fake + sigma * torch.randn(
                fake.shape, generator=self.noise, dtype=fake.dtype
            )
        score = self.loss.d_loss(
            self.critic(real, labels), self.critic(fake.detach(), labels)
        )
        score = score + self.penalty(self.critic, real, fake.detach(), labels)
        self.critic_opt.zero_grad(set_to_none=True)
        score.backward()
        self.critic_opt.step()
        with critic_g_step_mode(self.d):
            self.opt.zero_grad(set_to_none=True)
            adv = self.loss.g_loss(
                self.critic(fake, labels), self.critic(real, labels).detach()
            )
            # The same particle may have been drawn under both labels.
            # Do not drop a draw from the conditional calculation.
            reg = self.spread(self.prior.z[where.unique()])
            if hasattr(self.opt, "set_sampled_rows"):
                self.opt.set_sampled_rows(self.prior.z, where)
            constraint_geometry_backward(adv + reg, self.opt, (adv,))
            self.opt.step()
        if not torch.isfinite(
            torch.stack([score.detach(), adv.detach(), reg.detach()])
        ).all():
            raise FloatingPointError("Nonfinite loss")
        return where


def fit(space, seed, recipe, mode, steps=STEPS):
    space.validate()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = training(space, seed, mode)
    state = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        m = Loop(recipe, seed)
        counts = np.zeros(2, dtype=int)
        for step in range(1, max(steps) + 1):
            labels, ids = next(data)
            check(labels, mode)
            if (
                not np.array_equal(labels.numpy(), space.labels[ids])
                or not np.isin(space.donor[ids], space.train).all()
            ):
                raise ValueError("Label drift or held donor in batch")
            counts += np.bincount(labels.numpy(), minlength=2)
            try:
                where = m.step(step, torch.from_numpy(space.coord[ids]), labels)
                if step == 1:
                    a, b = [set(where[labels == k].tolist()) for k in (0, 1)]
                    state.update(
                        first_unique=np.array(len(a | b)),
                        first_shared=np.array(len(a & b)),
                    )
                if step in steps:
                    val = m.support()
                    if val.shape != (2, 64, DIM) or not np.isfinite(val).all():
                        raise FloatingPointError("Invalid support")
                    state[f"support_{step}"] = val
                    state[f"counts_{step}"] = counts.copy()
            except (torch.linalg.LinAlgError, FloatingPointError) as error:
                return dict(
                    **state,
                    status=np.array(type(error).__name__),
                    failed_at=np.array(step),
                )
        for key, value in m.g.net.state_dict().items():
            state["net." + key] = value.detach().numpy().copy()
        state["centers"] = m.prior.z.detach().numpy().copy()
        state["status"] = np.array("completed")
        return state
