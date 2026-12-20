"""Use the v0.19.0 release update, including the E22 policy's candidate and serving logic."""

import hashlib
import importlib.util
import math
import os
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import particlegan as pg
import torch
from torch import nn

SEEDS = (22, 251)
STEPS = (100, 400)
VERSION = "0.19.0"
FILE = "examples/e22_routed_paired.py"
SHA = "5d997d2a9fb8d64c1c6d73fa87f14edfac03617cd6f62a31796fe6d47f362a46"


def original(source):
    if (
        version("particlegan") != VERSION
        or hashlib.sha256(source.read_bytes()).hexdigest() != SHA
    ):
        raise ValueError("Use the exact ParticleGAN 0.19.0 release and example")
    spec = importlib.util.spec_from_file_location("release_paired", source)
    q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    return q


def examples():
    return original(Path(os.environ["PG"]) / FILE)


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device="cpu")


class Correct(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.residual = nn.Linear(width + 2, 2)
        with torch.no_grad():
            self.residual.weight.zero_()
            self.residual.weight[:, width:] = 0.025
            self.residual.bias.zero_()

    def forward(self, context, encoded, codes):
        return context[:, -2:] + self.residual(torch.cat((encoded, codes), -1))


class Features(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layer = nn.Linear(width, width)
        with torch.no_grad():
            self.layer.weight.copy_(torch.eye(width))
            self.layer.bias.zero_()

    def forward(self, context):
        return self.layer(context[:, :-2]).tanh()


class Routing(nn.Module):
    def __init__(self, width, n):
        super().__init__()
        self.query = nn.Linear(width, 2)
        with torch.no_grad():
            self.query.weight.fill_(0.025)
            self.query.bias.fill_(0.1)
        self.register_buffer("log_mass", torch.zeros(n))
        self.log_mass[-1] = -1.5


def loop(example, x, y, g, h, seed):
    # A frozen initial prediction travels in the last two coordinates.
    # The trainable context encoder only sees the original input scores.
    n = 16
    width = x.shape[1] - 2
    if (
        width < 1
        or y.shape != (len(x), 2)
        or h.shape != (len(g), 2)
        or len(g) == 0
        or len(x) < 2
    ):
        raise ValueError("Invalid fit or guard partition")
    spread = (y - x[:, -2:]).std(0).clamp_min(0.04)
    recipe = pg.get_recipe(
        "e22_routed", num_particles=n, z_dim=2, batch_size=32, output_noise_std=0.125
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Correct(width)
        encode = Features(width)
        router = Routing(width, n)
        critic = example.PairedErrorCritic(spread)
    pg.init.deterministic_orthogonal_(critic.features, seed=seed + 5)
    pg.init.deterministic_orthogonal_(critic.score, seed=seed + 6)
    a = torch.linspace(0, 2 * math.pi, n)
    start = torch.stack([1 + 0.1 * a.sin(), 1 + 0.1 * a.cos()], dim=1)
    start[-1] = -2
    table = nn.Parameter(start)
    groups = [{"params": list(mod.parameters())} for mod in [model, encode, router]]
    groups.append({"params": [table], "lr": recipe.lr * recipe.prior_lr_mult})
    opt_g = recipe.make_generator_optimizer(groups, latent_table=table, foreach=False)
    opt_d = recipe.make_critic_optimizer(
        critic, ema_critic=deepcopy(critic), foreach=False
    )
    spec = pg.RoutedRows(
        route=example.route,
        generate=example.generate,
        features=example.paired_features,
        probe_budget=8,
        reservoir_size=64,
        min_observations=8,
        min_effect=1e-8,
        improvement_margin=1e-10,
        max_context_harm=1e-4,
        persistence_threshold=0.75,
        split_scale=0.1,
    )
    policy = pg.E22Policy(
        recipe,
        model,
        critic,
        table=table,
        encoder=encode,
        router=router,
        generator_optimizer=opt_g,
        critic_optimizer=opt_d,
        roles=[["generator", "encoder", "router", "table"], ["critic"]],
        routed_rows=spec,
        seed=seed + 7,
    )
    return SimpleNamespace(
        policy=policy,
        fit_context=x,
        fit_targets=y,
        guard_context=g,
        guard_targets=h,
        data_rng=torch.Generator().manual_seed(seed + 11),
    )


def run(example, fit, y, guard, gy, query, seed, steps=STEPS):
    configure()
    if any(not np.isfinite(a).all() for a in (fit, y, guard, gy, query)):
        raise ValueError("Nonfinite inputs")
    q = tensor(query)
    trained = loop(example, *map(tensor, [fit, y, guard, gy]), seed)
    model = trained.policy
    results = []
    dense = 0
    moves = 0
    with torch.autograd.set_multithreading_enabled(False):
        for j in range(1, max(steps) + 1):
            rec = example.update(trained)
            dense += rec["dense_gradient_rows"] == model.recipe.num_particles
            if rec["move"]:
                moves += int(rec["move"].get("moves", 0))
            if (
                model.completed_steps != j
                or not np.isfinite([rec["loss_d"], rec["loss_g"]]).all()
            ):
                raise ValueError("Unfinished update")
            if j in steps:
                with torch.no_grad():
                    serving = model.served_model()
                    out = serving.routed_forward(q)
                    if out.shape != (len(q), 2) or not torch.isfinite(out).all():
                        raise ValueError("Invalid serving predictions")
                    results.append(
                        {
                            "steps": j,
                            "seed": seed,
                            "dense": int(dense),
                            "moves": moves,
                            "g": rec["loss_g"],
                            "d": rec["loss_d"],
                            "sigma": float(model.output_sigma()),
                            "selected": serving.source,
                            "values": out.double().tolist(),
                        }
                    )
    return results


def square(fit, y, query, seed, steps=STEPS):
    configure()
    # Same trainable encoder and adapter, two code dimensions and 16 rows. Ordinary squared error.
    x, t, q = map(tensor, [fit, y, query])
    w = x.shape[1] - 2
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = Correct(w)
        features = Features(w)
        router = Routing(w, 16)
    a = torch.linspace(0, 2 * math.pi, 16)
    start = torch.stack([1 + 0.1 * a.sin(), 1 + 0.1 * a.cos()], dim=1)
    start[-1] = -2
    table = nn.Parameter(start)
    opt = torch.optim.Adam(
        [*head.parameters(), *features.parameters(), *router.parameters(), table],
        lr=0.00425,
        foreach=False,
    )
    rng = torch.Generator().manual_seed(seed + 11)

    def forward(context):
        z = features(context)
        weights = torch.softmax(
            router.query(z) @ table.T / math.sqrt(2) + router.log_mass, dim=-1
        )
        return head(context, z, weights @ table)

    out = []
    for j in range(1, max(steps) + 1):
        ix = torch.randint(len(x), (32,), generator=rng)
        loss = (forward(x[ix]) - t[ix]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if j in steps:
            with torch.no_grad():
                pred = forward(q)
                if not torch.isfinite(pred).all():
                    raise ValueError("Invalid learner")
                out.append({"steps": j, "seed": seed, "values": pred.double().tolist()})
    return out


def calibration(seed, n=256):
    rng = np.random.default_rng(20122026)
    v = rng.uniform(-1, 1, (n + 32 + 128, 16))
    y = np.column_stack([v[:, :6:2].mean(1), -v[:, 1:6:2].mean(1)])
    x = np.column_stack([v, np.zeros_like(y)])
    ix = n + 32
    out = []
    sample = examples()
    for label in ["known", "shuffle"]:
        fit_y = y[:n].copy()
        guard = y[n:ix].copy()
        if label == "shuffle":
            rng.shuffle(fit_y)
            rng.shuffle(guard)
        for record in run(sample, x[:n], fit_y, x[n:ix], guard, x[ix:], seed):
            estimate = np.asarray(record.pop("values"))
            ref = y[ix:]
            ratio = float(np.linalg.norm(estimate - ref) / np.linalg.norm(ref))
            out.append({**record, "task": label, "ratio": ratio})
            print(
                seed,
                label,
                record["steps"],
                round(ratio, 5),
                record["selected"],
                record["dense"],
                flush=True,
            )
    return out
