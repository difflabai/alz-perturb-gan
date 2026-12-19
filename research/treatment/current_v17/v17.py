"""Fit the primary ALZ Unified v17 model with explicit categorical labels on the current release."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from particlegan import (
    GANTrainer,
    UnifiedV17CriticPenalty,
    UnifiedV21CriticPenalty,
    get_recipe,
)
from particlegan.init import deterministic_orthogonal_
from torch import nn

HERE = Path(__file__).resolve().parent
SPEC_HASH = "d05242cc708831f50e7d6fca2f3166ab557727e630f03ba25b063b502716a12a"
VERSION = "0.19.0"
STEPS = (750, 1500, 3000)
DIM = 8
SEEDS = (22, 251)


# Saved models bind the exact archived ALZ settings and their own actual
# training release. The active file differs only in release metadata.
WHEEL_SHA256 = "c2e5b72b48c23f96ed63e1dff03a1dbc17fe6a707843c09b1b2050c4cb0727a4"


def configuration(root=HERE.parent):
    source = (root / "formulation.source.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != SPEC_HASH:
        raise ValueError("Expected the archived ALZ v17 formulation")
    spec = (root / "formulation.json").read_bytes()
    expected = json.loads(source)
    expected.update(release=VERSION, wheel_sha256=WHEEL_SHA256)
    if spec != (json.dumps(expected, indent=2) + "\n").encode():
        raise ValueError("Active settings must match ALZ v17 and the pinned PyPI wheel")
    if version("particlegan") != VERSION:
        raise RuntimeError("Install ParticleGAN " + VERSION)
    config = json.loads(spec)
    assert config["recipe"] == "unified_v17"
    assert config["settings"] == {"z_dim": 16, "num_particles": 64, "batch_size": 64}
    assert config["updates"] == STEPS[-1] and tuple(config["seeds"]) == SEEDS
    return config


class Conditional(nn.Module):
    def __init__(self, dim, out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 2, 96),
            nn.Tanh(),
            nn.Linear(96, 96),
            nn.Tanh(),
            nn.Linear(96, out),
        )
        self.register_buffer("condition", torch.zeros(2))

    def select(self, group):
        self.condition.zero_()
        self.condition[group] = 1.0

    def labels(self, x):
        return self.condition.argmax().expand(len(x))

    def forward(self, x, labels=None):
        c = (
            self.condition.expand(len(x), -1)
            if labels is None
            else nn.functional.one_hot(labels, 2).to(x)
        )
        return self.net(torch.cat([x, c], dim=1))


def condition_call(module, args):
    if len(args) == 1:
        return args[0], module.labels(args[0])


class PassLabels:
    """Keep the trainer's original optimizer, penalty kernel, record and hook."""

    def __init__(self, penalty):
        if not isinstance(penalty, (UnifiedV17CriticPenalty, UnifiedV21CriticPenalty)):
            raise TypeError("Unsupported penalty")
        self.base = penalty

    def __call__(self, critic, real, fake):
        return self.base(critic, real, fake, self.base.critic.labels(real))

    @property
    def collect_stats(self):
        return self.base.collect_stats

    @collect_stats.setter
    def collect_stats(self, value):
        self.base.collect_stats = value

    def __getattr__(self, key):
        return getattr(self.base, key)


def build(seed, native=True, *, challenger=False):
    """The saved recipe remains v17. Only the explicit challenger uses v21."""
    spec = configuration()
    settings = spec["variants"]["primary"].copy()
    sigma = settings.pop("prior_sigma")
    name = "unified_v21" if challenger else spec["recipe"]
    recipe = get_recipe(name, **spec["settings"], **settings)
    generator, critic = Conditional(recipe.z_dim, DIM), Conditional(DIM, 1)
    if native:
        critic.register_forward_pre_hook(condition_call)
    deterministic_orthogonal_(generator, seed=seed)
    deterministic_orthogonal_(critic, seed=seed + 1)
    prior = recipe.make_prior(sigma=sigma)
    trainer = GANTrainer(
        recipe, generator, critic, prior=prior, seed=seed, serial_backward=True
    )
    if native:
        trainer.penalty = PassLabels(trainer.penalty)
    return trainer, generator, critic


@dataclass
class Space:
    """One training-defined projection. A row is not necessarily an independent donor."""

    name: str
    coord: np.ndarray
    labels: np.ndarray
    donor: np.ndarray
    train: np.ndarray
    test: np.ndarray
    genes: np.ndarray
    dual: np.ndarray

    def validate(self):
        assert self.coord.shape == (len(self.donor), DIM)
        assert self.dual.shape == (len(self.genes), DIM)
        assert len(self.labels) == len(self.coord) and set(self.labels) == {0, 1}
        assert len(set(self.genes)) == len(self.genes)
        assert self.coord.dtype == np.float32 and np.isfinite(self.coord).all()
        assert set(self.train).isdisjoint(self.test)
        assert set(self.train) | set(self.test) == set(self.donor)
        assert np.isfinite(self.dual).all()
        for group in [0, 1]:
            for part in [self.train, self.test]:
                assert np.any(np.isin(self.donor, part) & (self.labels == group))

    def signature(self):
        # Only training observations enter the model and its cache key.
        h = hashlib.sha256()
        idx = np.isin(self.donor, self.train)
        for arr in (
            self.coord[idx],
            self.labels[idx],
            self.donor[idx],
            self.dual,
            self.genes,
        ):
            assert arr.dtype.kind != "O"
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()


def batches(space, seed):
    schedule = np.random.default_rng(seed)
    draw = np.random.default_rng([seed, 4187])
    groups = []
    for k in (0, 1):
        rows = [
            np.flatnonzero((space.donor == d) & (space.labels == k))
            for d in np.sort(space.train)
        ]
        rows = [r for r in rows if len(r)]
        counts = np.array([len(r) for r in rows])
        groups.append((np.concatenate(rows), np.cumsum(counts) - counts, counts))
    labels = [0, 1]
    while True:
        schedule.shuffle(labels)
        for k in labels:
            indices, offsets, counts = groups[k]
            # Preserve the historical ALZ/COPD order of class draws. The discarded draw
            # corresponds to the fixed 64-row pool per donor in the original lung run.
            schedule.choice(len(counts) * 64, 64, replace=False)
            ids = draw.integers(len(counts), size=64)
            ix = indices[offsets[ids] + draw.integers(counts[ids])]
            yield k, ix


@torch.no_grad()
def paired(generator, centers):
    # The same complete learned prior support for both conditions. No sampling variance.
    draws = []
    for k in (0, 1):
        generator.select(k)
        draws.append(generator(centers).cpu().numpy().copy())
    return np.stack(draws)


def fit(space, seed, native=True, steps=STEPS):
    torch.set_num_threads(1)
    space.validate()
    result = {
        "training_sha256": np.array(space.signature()),
        "spec_sha256": np.array(SPEC_HASH),
        "release": np.array(VERSION),
        "native": np.array(native),
        "seed": np.array(seed),
        "steps": np.array(steps),
    }
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        trainer, g, d = build(seed, native)
        stream = batches(space, seed)
        for step in range(1, max(steps) + 1):
            k, idx = next(stream)
            g.select(k)
            d.select(k)
            trainer.step(torch.from_numpy(space.coord[idx]))
            if step in steps:
                projected = paired(g, trainer.prior.base.z)
                assert projected.shape == (2, 64, DIM) and np.isfinite(projected).all()
                result[f"support_{step}"] = projected
                print(space.name, seed, "step", step, flush=True)
        assert trainer.completed_steps == max(steps)
        for key, t in g.net.state_dict().items():
            result["net." + key] = t.detach().cpu().numpy().copy()
        result["centers"] = trainer.prior.base.z.detach().cpu().numpy().copy()
    return result


def replay(state):
    assert (
        state["spec_sha256"].item() == SPEC_HASH and state["release"].item() == VERSION
    )
    assert state["native"].item() and tuple(state["steps"]) == STEPS
    g = Conditional(16, DIM)
    g.net.load_state_dict(
        {key: torch.from_numpy(state["net." + key]) for key in g.net.state_dict()}
    )
    y = paired(g.eval(), torch.from_numpy(state["centers"]))
    np.testing.assert_allclose(y, state[f"support_{STEPS[-1]}"], rtol=1e-6, atol=1e-6)
    return y


def output(space, seed):
    return HERE / "fit" / f"{space.name}-{seed}.npz"


def run(spaces, force=False):
    configuration()
    for space in spaces:
        for seed in SEEDS:
            dest = output(space, seed)
            if dest.exists() and not force:
                with np.load(dest) as data:
                    assert data["training_sha256"].item() == space.signature()
                    replay(data)
                continue
            data = fit(space, seed)
            replay(data)
            dest.parent.mkdir(exist_ok=True)
            temp = dest.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(f, **data)
            temp.replace(dest)


if __name__ == "__main__":
    from inputs import spaces

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(spaces(args.data), args.force)
