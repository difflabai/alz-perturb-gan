"""Check the size of the learned contrast before normalizing any drug score."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from diagnose import centers, empirical, report
from inputs import spaces
from v17 import (
    DIM,
    HERE,
    SEEDS,
    SPEC_HASH,
    STEPS,
    Conditional,
    configuration,
    output,
    paired,
    replay,
)


def contrast(x):
    return x[1] - x[0]


def observed(space, ids):
    use = np.isin(space.donor, ids)
    return contrast(
        centers(empirical(space.coord[use], space.labels[use], space.donor[use]))
    )


def particles(state, legacy):
    if legacy:
        assert state["formulation_sha256"].item() == SPEC_HASH
        net = Conditional(16, DIM)
        net.net.load_state_dict(
            {
                k: torch.from_numpy(state["generator.net." + k])
                for k in net.net.state_dict()
            }
        )
        z = state["prior.base.z"]
    else:
        replay(state)
        net = Conditional(16, DIM)
        net.net.load_state_dict(
            {k: torch.from_numpy(state["net." + k]) for k in net.net.state_dict()}
        )
        z = state["centers"]
    return net.eval(), torch.from_numpy(z)


def size(x):
    return np.linalg.norm(x)


def sensitivity(folder, historical=False):
    torch.set_num_threads(1)
    spec = configuration()
    out = []
    align = []
    for space in spaces(folder):
        training = observed(space, space.train)
        test = observed(space, space.test)
        by_seed = []
        for seed in SEEDS:
            path = (
                HERE.parent / "weights" / f"{space.name}-primary-{seed}.npz"
                if historical
                else output(space, seed)
            )
            with np.load(path) as saved:
                if not historical:
                    assert saved["training_sha256"].item() == space.signature()
                model, z = particles(saved, historical)
                support = paired(model, z).astype(float)
                if not historical:
                    np.testing.assert_allclose(support, saved[f"support_{STEPS[-1]}"])
            delta = contrast(support.mean(axis=1))
            by_seed.append(delta)
            # Jitter each stored particle 64 times. Use identical latent inputs in both groups.
            rng = torch.Generator().manual_seed(8003 + seed)
            noise = torch.randn((64 * 64, 16), generator=rng)
            smooth = paired(
                model, z.repeat(64, 1) + noise * spec["draw_jitter"]
            ).astype(float)
            smooth_delta = contrast(smooth.mean(axis=1))
            out.append(
                {
                    "fold": space.name,
                    "seed": seed,
                    "training_gap": size(training),
                    "test_gap": size(test),
                    "generator_gap": size(delta),
                    "fraction_of_training": size(delta) / size(training),
                    "jittered_gap": size(smooth_delta),
                    "jittered_fraction": size(smooth_delta) / size(training),
                    "per_particle_rms": np.sqrt(
                        np.mean(np.sum(contrast(support) ** 2, axis=1))
                    ),
                    "prior_norm_mean": np.mean(z.norm(dim=1).numpy()),
                    "cosine_training": delta
                    @ training
                    / (size(delta) * size(training)),
                    "cosine_test": delta @ test / (size(delta) * size(test)),
                }
            )
        a, b = by_seed
        align.append(
            {
                "fold": space.name,
                "cosine_between_seeds": a @ b / (size(a) * size(b)),
                "cosine_empirical_vs_test": training
                @ test
                / (size(training) * size(test)),
            }
        )
    return {"separation": pd.DataFrame(out), "agreement": pd.DataFrame(align)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    history = (HERE.parent / "weights").is_dir()
    bundle = sensitivity(args.data)
    if history:
        bundle.update(
            {"archived_" + k: v for k, v in sensitivity(args.data, True).items()}
        )
    report(bundle, args.write)
