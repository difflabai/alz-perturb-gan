"""Matched conditional count GANs. Only the critic's view changes within a run."""

from __future__ import annotations

import copy
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

import encoder
from prepare import ANALYSIS, HISTORICAL, PLAN, check, sha

VENDOR = ANALYSIS / "default_empf_20261117/vendored"
# These are tracked, hash-pinned project modules. No legacy working directory
# or original helper process is needed.
for fname in ("pg_model.py", "critic.py"):
    expected = json.loads((VENDOR / "SOURCES.json").read_text())["files"][fname][
        "sha256"
    ]
    check(sha(VENDOR / fname) == expected, f"Historical source changed: {fname}")
sys.path.insert(0, str(VENDOR))
from critic import VectorCritic, bag_features
from pg_model import CountGenerator, critic_features

RELEASE = importlib.metadata.version("particlegan")
ORIGINAL = "0.9.7"
CURRENT = "0.20.0"
ARMS = ("pca", "jepa", "recon", "raw")
SEEDS = range(5)
N_STEPS = {ORIGINAL: 20000, CURRENT: 3000}
BAGS = {ORIGINAL: 32, CURRENT: 64}
CELLS = {ORIGINAL: 128, CURRENT: 16}
STREAM_NAMES = (
    "generator_init",
    "critic_init",
    "prior_init",
    "policy_latent",
    "policy_penalty",
    "policy_eval",
    "policy_noise",
    "cell",
    "count",
    "gamma_global",
    "donor_sampler",
)


def streams(fold, seed):
    sampler = np.random.SeedSequence(
        [20261103, 0 if fold == HISTORICAL else int(fold) + 1, seed]
    )
    children = sampler.spawn(len(STREAM_NAMES))
    return {
        key: int(c.generate_state(1, dtype=np.uint64)[0]) % (2**63 - 16)
        for key, c in zip(STREAM_NAMES, children)
    }


class StageCritic(nn.Module):
    """Give v17 one integer label per draw, keeping the same scalar inside D."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        code = torch.zeros(4, 7)
        code[:, 3] = torch.arange(4) / 3
        self.register_buffer("code", code)

    def forward(self, x, labels):
        return self.base(x, self.code[labels])


class FullCritic(nn.Module):
    """All 2,000 raw-count means and SDs. Wider input, same depth and width."""

    def __init__(self, genes, h=128):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(2 * genes + 7, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU()
        )
        self.rho = nn.Sequential(nn.Linear(h + 7, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, x, c):
        return self.rho(torch.cat([self.phi(torch.cat([x, c], 1)), c], 1)).squeeze(1)


def moments(x):
    return torch.cat((x.mean(1), (x.var(1, unbiased=False) + 1e-6).sqrt()), 1)


class Observations:
    """Encoders and train-fitted statistics are external to both optimizers."""

    def __init__(self, data, arm, device, net=None):
        self.arm, self.device, self.net = arm, device, net
        self.size = CELLS[RELEASE]
        self.batch_size = BAGS[RELEASE]
        self.x, self.mean, self.sd, w, pc_sd = (
            torch.from_numpy(data[k]).to(device)
            for k in ("counts", "mean", "sd", "W", "pc_sd")
        )
        self.w = w / pc_sd
        self.mu = self.x.mean(0)
        v = self.x.var(0, unbiased=False)
        self.theta = (self.mu.square() / (v - self.mu).clamp_min(1e-4)).clamp(
            0.1, 10000
        )
        self.count_sd = v.sqrt().clamp_min(1e-4)
        self.by = [
            np.flatnonzero(data["donor"] == d) for d in range(len(data["stage"]))
        ]
        self.groups = [np.flatnonzero(data["stage"] == s) for s in range(4)]
        self.condition = torch.zeros(len(self.by), 7, device=device)
        self.condition[:, 3] = torch.as_tensor(
            data["stage"] / 3, device=device, dtype=torch.float32
        )
        self.lib = self.x.sum(-1)
        if net is not None:
            self.net = net.to(device)
            check(
                not net.training and not any(p.requires_grad for p in net.parameters()),
                "Unfrozen encoder",
            )
        with torch.no_grad():
            if arm == "raw":
                self.real = (self.x - self.mu) / self.count_sd
            else:
                self.real = self.features(
                    encoder.coordinates(self.x, self.mean, self.sd)
                )

    def features(self, x):
        return x @ self.w if self.arm == "pca" else self.net(x)

    def pool(self, x):
        return moments(x) if self.arm == "raw" else bag_features(x)

    def batch(self, rng):
        if RELEASE == ORIGINAL:
            ds = rng.integers(len(self.by), size=self.batch_size)
        else:
            ds = np.concatenate(
                [rng.choice(g, size=self.batch_size // 4) for g in self.groups]
            )
            rng.shuffle(ds)
        idx = np.stack([rng.choice(self.by[i], self.size, replace=True) for i in ds])
        ids = torch.as_tensor(idx, device=self.device)
        condition = self.condition[torch.as_tensor(ds, device=self.device)]
        return self.pool(self.real[ids]), condition, self.lib[ids]

    def sample(self, model, z, c, lib, g):
        rate = model.rates(z, c, self.size, lib, g["cell"])
        counts = torch.poisson(rate.detach(), generator=g["count"])
        if self.arm == "raw":
            x = ((counts - self.mu) + (rate - rate.detach())) / self.count_sd
        else:
            x = self.features(critic_features(counts, rate, self.mean, self.sd))
        return self.pool(x)


class Conditional(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base, self.c = base, None

    def forward(self, x):
        return self.base(x, self.c)


def make_recipe(release):
    from particlegan import get_recipe

    if release == ORIGINAL:
        hp = json.loads(PLAN.read_text())["hyperparameters"]
        check(
            hp
            == {
                "generator_lr": 0.012,
                "critic_lr": 0.018,
                "particle_lr": 0.06,
                "reg_coeff": 1.0,
                "reg_kappa": 1.0,
                "prior_reg": 0.01,
            },
            "Historical settings",
        )
        return get_recipe(
            "gan",
            trainer="bispf_optimized",
            total_steps=20000,
            batch_size=32,
            num_particles=512,
            z_dim=8,
            lr=0.012,
            d_lr_mult=1.5,
            prior_lr_mult=5.0,
            reg_coeff=1.0,
            reg_kappa=1.0,
            prior_reg=0.01,
        ), {}
    check(release == CURRENT, "Unsupported ParticleGAN")
    cfg = json.loads(
        (Path(__file__).parent.parent / "formulation.active.json").read_text()
    )
    opts = cfg["variants"]["primary"].copy()
    sigma = opts.pop("prior_sigma")
    return get_recipe("unified_v17", **cfg["settings"], **opts), {"sigma": sigma}


class Fit:
    def __init__(self, obs, fold, seed):
        self.obs, self.device = obs, obs.device
        self.keys = keys = streams(fold, seed)
        self.rec, options = make_recipe(RELEASE)
        self.seed = seed
        torch.manual_seed(keys["generator_init"])
        self.g = CountGenerator(
            obs.mu.cpu(), obs.theta.cpu(), zd=self.rec.z_dim, zc=8
        ).to(self.device)
        torch.manual_seed(keys["critic_init"])
        self.d = (FullCritic(len(obs.mu)) if obs.arm == "raw" else VectorCritic()).to(
            self.device
        )
        if RELEASE == CURRENT:
            self.d = StageCritic(self.d).to(self.device)
        torch.manual_seed(keys["prior_init"])
        self.prior = self.rec.make_prior(
            generator=torch.Generator().manual_seed(keys["prior_init"]), **options
        ).to(self.device)
        self.gen = {
            k: torch.Generator(
                device=(
                    getattr(obs, "accelerator", self.device)
                    if k in ("cell", "count")
                    else self.device
                )
            ).manual_seed(keys[k])
            for k in (
                "cell",
                "count",
                "policy_latent",
                "policy_noise",
                "policy_penalty",
                "policy_eval",
            )
        }
        self.rng = np.random.default_rng(keys["donor_sampler"])
        self.iteration = 0
        if RELEASE == ORIGINAL:
            self.historical()
        else:
            self.current()
        self.initial = {
            "g": encoder.fingerprint(self.g),
            "d": encoder.fingerprint(self.d),
            "prior": encoder.fingerprint(self.prior),
        }
        torch.manual_seed(keys["gamma_global"])

    def historical(self):
        # Historical trainer parity was established in analysis/faithful097/native_trainer_parity.py.
        from particlegan.training import GANTrainer

        self.facade = Conditional(self.d)
        self.trainer = GANTrainer(
            self.rec,
            self.g,
            self.facade,
            prior=self.prior,
            seed=self.seed,
            max_steps=20000,
            serve_after_step=False,
            penalty_options={"input_domain": "continuous"},
            **{
                k + "_generator": self.gen["policy_" + k]
                for k in ("latent", "penalty", "eval", "noise")
            },
        )
        self.trainer.policy.generation = self.generate
        self.calls = 0

    def new_batch(self):
        self.real, self.facade.c, self.lib = self.obs.batch(self.rng)

    def generate(self, model, z):
        if self.calls % 2:
            self.new_batch()
        self.calls += 1
        return self.obs.sample(model, z, self.facade.c, self.lib, self.gen)

    def step(self):
        if RELEASE == ORIGINAL:
            self.new_batch()
            vals = self.trainer.step(
                self.real,
                generator_real=lambda: self.real,
                collect_stats=self.iteration % 250 == 0,
            )
            self.iteration += 1
            check(self.calls == 2 * self.iteration, "Unexpected generation count")
            return vals["loss_d"], vals["loss_g"]
        return self.current_step()

    def current(self):
        from particlegan import InputNoise, bind_formulation_records

        r = self.rec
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
        self.critic = InputNoise(self.d, generator=self.gen["policy_noise"])

    def current_step(self):
        # Same explicit label-per-draw pattern as current_v17/label_fit.py.
        from particlegan import critic_g_step_mode, scale_learning_rates
        from particlegan.optim.constraint_geometry import constraint_geometry_backward
        from particlegan.training import input_noise_std, output_noise_std

        step, r = self.iteration, self.rec
        real, c, lib = self.obs.batch(self.rng)
        scale_learning_rates(
            step,
            r,
            (self.opt, self.critic_opt),
            self.rates,
            self.prior,
            penalty=self.penalty,
        )
        self.critic.std = input_noise_std(r, step)
        z, where = self.prior.sample(
            len(real),
            generator=self.gen["policy_latent"],
            noise_generator=self.gen["policy_eval"],
        )
        fake = self.obs.sample(self.g, z, c, lib, self.gen)
        sigma = output_noise_std(r, step)
        if sigma:
            fake = fake + sigma * torch.randn(
                fake.shape,
                generator=self.gen["policy_noise"],
                dtype=fake.dtype,
                device=fake.device,
            )
        labels = (3 * c[:, 3]).round().long()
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
            reg = self.spread(self.prior.z[where.unique()])
            if hasattr(self.opt, "set_sampled_rows"):
                self.opt.set_sampled_rows(self.prior.z, where)
            total = adv + reg
            constraint_geometry_backward(total, self.opt, (adv,))
            self.opt.step()
        self.iteration += 1
        return score.detach(), total.detach()

    def state(self):
        return {
            name: {
                k: (v.detach().cpu() if torch.is_tensor(v) else copy.deepcopy(v))
                for k, v in obj.state_dict().items()
            }
            for name, obj in (("g", self.g), ("d", self.d), ("prior", self.prior))
        }

    def gradients(self):
        out = {}
        for name, p in [
            ("generator", self.g.out[-1].weight),
            ("theta", self.g.log_theta),
            ("prior", self.prior.z),
        ]:
            check(p.grad is not None, f"Missing {name} gradient")
            out[name] = float(p.grad.norm().detach())
            check(np.isfinite(out[name]) and out[name] > 0, f"Bad gradient: {name}")
        return out
