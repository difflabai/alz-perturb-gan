"""Use the original trainer and observe its input and output variation without changing training."""

import argparse
import sys

import numpy as np
import pandas as pd

from image_common import ROOT, SEEDS, save
from rank_images import examples_for, fit_features, materialize


def inspect(seed, examples):
    sys.path.insert(0, str(ROOT / "repurpose"))
    import torch
    from release import network, recipe, spec
    from search import stream
    from torch import nn

    cfg = spec()
    if cfg["release"] != "0.19.0" or cfg["recipe"] != "unified_v17":
        raise ValueError("Changed trainer")

    def net(n, m):
        return nn.Sequential(nn.Linear(n, 64), nn.LeakyReLU(0.2), nn.Linear(64, m))

    tensor = torch.tensor(examples, dtype=torch.float32)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    log = []
    banks = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        setup = recipe()
        rule = setup[0]
        g = nn.Sequential(net(rule.z_dim, 16), nn.Tanh())
        d = net(16, 1)
        tr = network(seed, g, d, setup)
        rng = stream(seed + 11)
        fixed = torch.randn((64, rule.z_dim), generator=stream(seed + 51))
        for step in range(1201):
            if step:
                ix = torch.randint(24, (rule.batch_size,), generator=rng)
                try:
                    tr.step(tensor.index_select(0, ix))
                except torch.linalg.LinAlgError as exc:
                    raise RuntimeError(f"Numerical failure at step {step}") from exc
            if step not in (0, 1, 10, 30, 100, 300, 750, 1200):
                continue
            if step != tr.completed_steps:
                raise ValueError("Incomplete trainer update")
            with torch.no_grad():
                draws = tr.sample(24, generator=stream(seed + 12))
                z, ids = tr.prior.sample(24, generator=stream(seed + 12))
                centers = tr.prior.base.z
                vals = {
                    "particles": centers,
                    "draw inputs": z,
                    "random": fixed,
                    "center outputs": g(centers),
                    "random outputs": g(fixed),
                    "draws": draws,
                }
                for label, matrix in vals.items():
                    x = matrix.cpu().numpy().astype(float)
                    if not np.isfinite(x).all():
                        raise ValueError("Nonfinite proposal")
                    log.append(
                        {
                            "seed": seed,
                            "step": step,
                            "source": label,
                            "points": len(x),
                            "unique": len(np.unique(x, axis=0)),
                            "sampled_indices": len(torch.unique(ids)),
                            "sd": x.std(0).mean(),
                            "magnitude": np.abs(x).mean(),
                            "at_limit": float(np.mean(np.abs(x) > 0.99)),
                        }
                    )
                if step in (300, 750, 1200):
                    banks.append(
                        materialize("ParticleGAN", step, draws.numpy().astype(float))
                    )
                print(seed, step, "output SD", log[-1]["sd"], flush=True)
    return pd.concat(banks, ignore_index=True), pd.DataFrame(log)


def main(seed, check):
    raw, x = fit_features(100)
    examples = examples_for(raw, x, seed)
    bank, log = inspect(seed, examples)
    save(f"draws_{seed}.csv", bank, check)
    save(f"spread_{seed}.csv", log, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    main(args.seed, args.check)
