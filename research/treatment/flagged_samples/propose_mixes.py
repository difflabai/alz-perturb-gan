"""Run the released ParticleGAN preference search on cross-fitted development scores."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from comparison import COMP, FRACTIONS, SEEDS, STEPS, output, read, verify, weights

sys.path.insert(0, str(Path(os.environ["LUNG"]) / "research/treatment/repurpose"))
from release import spec
from search import propose


def train(frac, seed, check):
    if os.environ.get("MKL_CBWR") != "COMPATIBLE":
        raise ValueError("Set MKL_CBWR=COMPATIBLE")
    engine = spec()
    if (engine["release"], engine["recipe"]) != ("0.19.0", "unified_v17"):
        raise ValueError("Wrong engine")
    t = read(f"estimates_{frac}.csv.gz")
    if not t.direct.notna().equals(t.role.eq("development")):
        raise ValueError("Reserved outcomes")
    g = t[t.role.eq("development")]
    x, y, w = g[COMP].to_numpy(), g.direct.to_numpy(), weights(g)
    log = []
    rng = np.random.default_rng(seed)

    def score(method, step, vs):
        ratios = softmax(4 * vs, axis=1)
        err = np.average((x @ ratios.T - y[:, None]) ** 2, axis=0, weights=w)
        ranking = np.argsort(err, kind="stable")
        for i, v in enumerate(vs):
            log.append(
                dict(
                    seed=seed,
                    percent=frac,
                    method=method,
                    step=step,
                    index=i,
                    selected=int(i == ranking[0]),
                    error=err[i],
                    **dict(zip(COMP, v, strict=True)),
                )
            )
        return vs[ranking[:24]]

    top = score("Initial", 0, rng.uniform(-1, 1, (64, 16)))
    center = top.mean(axis=0, keepdims=True)
    score("Example mean", 0, center)
    for step in STEPS:
        score("Random", step, rng.uniform(-1, 1, (24, 16)))
        score(
            "Gaussian",
            step,
            np.clip(
                center + rng.normal(size=(24, 24)) @ (top - center) / np.sqrt(23), -1, 1
            ),
        )
    failure = []
    for attempt in range(2):
        try:
            examples = top if attempt == 0 else top[::-1].copy()
            for step, vs in propose(examples, seed):
                if step not in STEPS:
                    raise ValueError("Changed checkpoint")
                score("ParticleGAN" if not attempt else "Reordered", step, vs)
            break
        except RuntimeError as exc:
            if "Numerical failure" not in str(exc):
                raise
            failure.append(str(exc))
    file = Path(f"run_{frac}_{seed}.json")
    msg = (
        json.dumps({"seed": seed, "percent": frac, "failure": failure}, indent=2) + "\n"
    )
    if check:
        if file.read_text() != msg:
            raise ValueError("Run changed")
    else:
        file.write_text(msg)
    output(f"proposals_{frac}_{seed}.csv.gz", pd.DataFrame(log), check)
    print(frac, seed, len(log), failure, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--percent", type=int, choices=FRACTIONS)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    verify("TRAINING.sha256")
    for f in reversed(FRACTIONS) if a.percent is None else [a.percent]:
        for seed in SEEDS if a.seed is None else [a.seed]:
            train(f, seed, a.check)
