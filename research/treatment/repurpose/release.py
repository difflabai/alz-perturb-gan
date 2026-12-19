"""Use the ALZ primary recipe on a pinned wheel without changing any historical runs."""

import argparse
import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from particlegan import GANTrainer, get_recipe, init

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "current_v17"))
from balance import separate_batches
from v17 import DIM, SEEDS, SPEC_HASH, STEPS, Conditional, PassLabels, condition_call

RELEASE = "0.19.0"
WHEEL = "c2e5b72b48c23f96ed63e1dff03a1dbc17fe6a707843c09b1b2050c4cb0727a4"


def spec():
    raw = (HERE.parent / "formulation.source.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPEC_HASH:
        raise ValueError("Archived ALZ formulation mismatch")
    if version("particlegan") != RELEASE:
        raise RuntimeError("Install ParticleGAN " + RELEASE)
    config = json.loads(raw)
    config.update(release=RELEASE, wheel_sha256=WHEEL)
    return config


def recipe():
    cfg = spec()
    settings = cfg["variants"]["primary"].copy()
    sigma = settings.pop("prior_sigma")
    rule = get_recipe(cfg["recipe"], **cfg["settings"], **settings)
    return rule, sigma


def network(seed, generator, critic, setup, labelled=False):
    rule, sigma = setup
    if labelled:
        critic.register_forward_pre_hook(condition_call)
    init.deterministic_orthogonal_(generator, seed=seed)
    init.deterministic_orthogonal_(critic, seed=seed + 1)
    prior = rule.make_prior(sigma=sigma)
    tr = GANTrainer(
        rule, generator, critic, prior=prior, seed=seed, serial_backward=True
    )
    if labelled:
        tr.penalty = PassLabels(tr.penalty)
    return tr


def refit_arm(space, seed, arm):
    """Reproduce balance.one_model with its separate, donor-balanced sampling."""
    out = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        setup = recipe()
        g, d = Conditional(setup[0].z_dim, DIM), Conditional(DIM, 1)
        tr = network(seed, g, d, setup, labelled=True)
        stream = separate_batches(space, seed, arm)
        g.select(arm)
        d.select(arm)
        for step in range(1, STEPS[-1] // 2 + 1):
            _, idx = next(stream)
            tr.step(torch.from_numpy(space.coord[idx]))
            if 2 * step in STEPS:
                with torch.no_grad():
                    out[2 * step] = g(tr.prior.base.z).numpy().copy()
        if tr.completed_steps != STEPS[-1] // 2:
            raise ValueError("Incomplete optimization")
    return out


def rebuild(source, cache):
    from reconstruction_data import BASE, setups

    cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for space, *_ in setups(source):
        for seed in SEEDS:
            name = f"{space.name}-{seed}.npz"
            path = cache / name
            with np.load(BASE / "independent" / name, allow_pickle=False) as reference:
                if reference["training_sha256"].item() != space.signature():
                    raise ValueError("Different donor space")
                if not path.is_file():
                    print("Refitting", name, flush=True)
                    arms = [refit_arm(space, seed, k) for k in (0, 1)]
                    supports = {
                        f"support_{n}": np.stack([a[n] for a in arms]) for n in STEPS
                    }
                    np.savez_compressed(
                        path,
                        **supports,
                        version=RELEASE,
                        seed=seed,
                        spec=SPEC_HASH,
                        signature=space.signature(),
                    )
                with np.load(path, allow_pickle=False) as a:
                    for key, val in {
                        "version": RELEASE,
                        "seed": seed,
                        "spec": SPEC_HASH,
                        "signature": space.signature(),
                    }.items():
                        if a[key].item() != val:
                            raise ValueError("Stale fit cache")
                    for n in STEPS:
                        val = a[f"support_{n}"]
                        ref = reference[f"support_{n}"]
                        if val.shape != (2, 64, DIM) or not np.isfinite(val).all():
                            raise ValueError("Generator output")
                        delta = np.max(np.abs(val - ref))
                        print(space.name, seed, n, delta, flush=True)
                        yield {
                            "fold": space.name,
                            "seed": seed,
                            "updates": n,
                            "train_sha256": space.signature(),
                            "support_sha256": hashlib.sha256(val.tobytes()).hexdigest(),
                            "max_change": float(delta),
                        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = list(rebuild(args.source, args.cache))
    with args.output.open("w") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(r["max_change"] for r in rows):
        raise ValueError("Refresh the CellGemma inputs before using changed profiles")
