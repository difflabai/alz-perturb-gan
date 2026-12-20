"""A fixed-capacity comparison of v21 with and without the ALZ overrides."""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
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

from balance import assess, balanced_batches, synthetic
from control_v21 import read, serialized
from label_fit import MIXED, check, stream
from v17 import (
    DIM,
    HERE,
    SEEDS,
    STEPS,
    VERSION,
    WHEEL_SHA256,
    Conditional,
    configuration,
)

ROOT = HERE / "defaults"
ARMS = ("geometry", "plain", "default", "example")
ORIGINAL = "v21-mixed"


def recipe(arm):
    if arm not in (*ARMS, ORIGINAL):
        raise ValueError("Unknown settings")
    spec = configuration()
    common = spec["settings"]
    old = spec["variants"]["primary"]
    geometry = (
        {k: old[k] for k in ("rhbi_eps", "rhbi_rho")}
        if arm in (ORIGINAL, "plain")
        else {}
    )
    r = get_recipe(**common, **geometry)
    if (
        r.name,
        r.total_steps,
        r.lr,
        r.d_lr_mult,
        r.prior_lr_mult,
        r.prior_reg,
        r.prior_kind,
        r.ema_decay,
    ) != ("unified_v21", 7000, 0.014, 1.5, 2.9, 0.02, "particles", 0):
        raise ValueError("Changed recipe")
    if (r.rhbi_eps, r.rhbi_rho) != ((0.35, 6.0) if geometry else (0.10, 3.0)):
        raise ValueError("Changed geometry")
    return r, old["prior_sigma"] if arm in (ORIGINAL, "geometry") else 0.0


def initialize(arm, seed):
    r, sigma = recipe(arm)
    g = Conditional(r.z_dim, DIM)
    d = Conditional(DIM, 1)
    init.deterministic_orthogonal_(g, seed=seed)
    init.deterministic_orthogonal_(d, seed=seed + 1)
    prior = r.make_prior(sigma=sigma) if sigma else r.make_prior()
    if arm == "example":
        init.deterministic_orthogonal_(prior)
    return r, sigma, g, d, prior


@torch.no_grad()
def support(g, prior):
    return np.stack(
        [
            g(prior.z, torch.full((len(prior.z),), k, dtype=torch.long)).numpy()
            for k in (0, 1)
        ]
    )


def fit(space, arm, seed, steps=STEPS):
    space.validate()
    if seed not in SEEDS:
        raise ValueError("Unknown seed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        r, sigma, g, d, prior = initialize(arm, seed)
        loss = r.make_loss()
        opt, judge = r.make_optimizers(g, d, prior, ema_critic=copy.deepcopy(d))
        spread = r.make_prior_regularizer(prior=prior)
        penalty = r.make_critic_penalty(judge)
        bind_formulation_records(r, judge, loss, spread, generator=g)
        rates = [[p["lr"] for p in o.param_groups] for o in (opt, judge)]
        sample = {"generator": stream(seed + 2)}
        # Unmodified particle tables reject a noise_generator. Keep the
        # row draw stream identical across the two public sampling APIs.
        if sigma:
            sample["noise_generator"] = stream(seed + 6)
        noise = stream(seed + 4)
        critic = InputNoise(d, generator=noise)
        data = balanced_batches(space, seed)
        state = {}
        counts = np.zeros(2, dtype=int)
        for step in range(1, max(steps) + 1):
            labels, ids = next(data)
            check(labels, MIXED)
            if (
                not np.array_equal(labels.numpy(), space.labels[ids])
                or not np.isin(space.donor[ids], space.train).all()
            ):
                raise ValueError("Misassigned group or held donor in training")
            counts += np.bincount(labels.numpy(), minlength=2)
            real = torch.from_numpy(space.coord[ids])
            try:
                scale_learning_rates(
                    step - 1, r, (opt, judge), rates, prior, penalty=penalty
                )
                critic.std = input_noise_std(r, step - 1)
                if output_noise_std(r, step - 1):
                    raise ValueError("Unexpected output noise")
                z, rows = prior.sample(len(real), **sample)
                if step == 1:
                    a, b = [set(rows[labels == k].tolist()) for k in (0, 1)]
                    state.update(
                        first_unique=np.array(len(a | b)),
                        first_shared=np.array(len(a & b)),
                    )
                fake = g(z, labels)
                score = loss.d_loss(critic(real, labels), critic(fake.detach(), labels))
                score = score + penalty(critic, real, fake.detach(), labels)
                judge.zero_grad(set_to_none=True)
                score.backward()
                judge.step()
                with critic_g_step_mode(d):
                    opt.zero_grad(set_to_none=True)
                    adv = loss.g_loss(
                        critic(fake, labels), critic(real, labels).detach()
                    )
                    reg = spread(prior.z[rows.unique()])
                    if hasattr(opt, "set_sampled_rows"):
                        opt.set_sampled_rows(prior.z, rows)
                    constraint_geometry_backward(adv + reg, opt, (adv,))
                    opt.step()
                if not torch.isfinite(
                    torch.stack([score.detach(), adv.detach(), reg.detach()])
                ).all():
                    raise FloatingPointError("Nonfinite update")
                if step in steps:
                    points = support(g, prior)
                    if points.shape != (2, 64, DIM) or not np.isfinite(points).all():
                        raise FloatingPointError("Invalid support")
                    state[f"support_{step}"] = points
                    state[f"counts_{step}"] = counts.copy()
            except (torch.linalg.LinAlgError, FloatingPointError) as error:
                return dict(
                    **state,
                    status=np.array(type(error).__name__),
                    failed_at=np.array(step),
                )
        for key, value in g.net.state_dict().items():
            state["net." + key] = value.detach().numpy().copy()
        state.update(
            centers=prior.z.detach().numpy().copy(), status=np.array("completed")
        )
        return state


def controls(arm, seed, test):
    if test not in ("shift", "null"):
        raise ValueError("Unknown control")
    space = synthetic(test == "shift")
    mask = np.isin(space.donor, space.test)
    held = np.stack([space.coord[mask & (space.labels == k)] for k in (0, 1)])
    state = fit(space, arm, seed)
    base = {
        "arm": arm,
        "seed": seed,
        "test": test,
        "release": VERSION,
        "wheel": WHEEL_SHA256,
        "first_unique": int(state.get("first_unique", 0)),
        "first_shared": int(state.get("first_shared", 0)),
    }
    records = []
    for n in STEPS:
        if f"support_{n}" not in state:
            records.append(
                dict(
                    **base,
                    status=state["status"].item(),
                    updates=int(state["failed_at"]),
                )
            )
            break
        if not np.all(state[f"counts_{n}"] == 32 * n):
            raise ValueError("Unequal groups")
        records.append(
            dict(
                **base,
                status="completed",
                updates=n,
                **assess(state[f"support_{n}"], held),
            )
        )
    df = pd.DataFrame(records)
    if arm == ORIGINAL:
        old = read(HERE / "labels" / "controls.csv")
        ref = old[(old.arm == arm) & (old.seed == seed) & (old.test == test)]
        if serialized(df) != serialized(ref):
            raise ValueError("Existing mixed v21 control changed")
    return df


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("arm", choices=(*ARMS, ORIGINAL))
    cli.add_argument("seed", type=int, choices=SEEDS)
    cli.add_argument("test", choices=("shift", "null"))
    a = cli.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    out = a.folder / f"{a.arm}-{a.seed}-{a.test}.csv"
    if out.exists():
        raise FileExistsError(out)
    rows = controls(a.arm, a.seed, a.test)
    with out.open("xb") as fp:
        fp.write(serialized(rows))
    print(a.arm, a.seed, a.test, rows.iloc[-1].status, flush=True)
