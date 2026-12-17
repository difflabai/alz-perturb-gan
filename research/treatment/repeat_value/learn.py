"""Optimize 16 forecast weights using development drugs only."""

import argparse
import sys
from contextlib import nullcontext

import numpy as np
import pandas as pd

from roster import GEN, ROOT, SEEDS, SLOTS, STUDY, SUB, UNIT, development, dump, mass


def scale(a, q):
    center = np.average(a, axis=0, weights=q)
    sd = np.sqrt(np.average((a - center) ** 2, axis=0, weights=q))
    return center, np.where(sd > 1e-12, sd, 1.0)


def measured(x):
    z = x.copy()
    z[:, GEN] = x[:, SUB]
    return z


def fit_line(x, y, q, w):
    a = x @ w.T
    u = np.average(a, axis=0, weights=q)
    v = np.average(y, weights=q)
    b = a - u
    var = q @ (b * b)
    cov = (q * (y - v)) @ b
    slope = np.maximum(
        0, np.divide(cov, var, out=np.zeros_like(var), where=var > 1e-12)
    )
    return v - slope * u, slope


def generator():
    sys.path[:0] = [str(ROOT / "repurpose"), str(ROOT / "target_check")]
    from diagnostic import repair
    from search import propose, spec

    cfg = spec()
    if cfg["release"] != "0.18.1" or cfg["recipe"] != "unified_v17":
        raise ValueError("proposal settings")
    return propose, repair


def generate(examples, seed):
    propose, repair = generator()
    logs = []
    for mode in ["released", "reversed", "diagnostic"]:
        center = examples[::-1].copy() if mode == "reversed" else examples
        steps = {}
        with repair() if mode == "diagnostic" else nullcontext() as monitor:
            try:
                for step, w in propose(center, seed):
                    steps[step] = w
            except RuntimeError as e:
                if mode == "diagnostic" or "Numerical failure at step" not in str(e):
                    raise
                logs.append({"mode": mode, "failure": str(e), "steps": list(steps)})
                continue
            if list(steps) != [300, 750, 1200]:
                raise ValueError("unfinished training")
            logs.append(
                {
                    "mode": mode,
                    "failure": "",
                    "steps": list(steps),
                    "repairs": monitor.log if monitor else [],
                }
            )
            return {f"ParticleGAN {step}": w for step, w in steps.items()}, logs
    raise ValueError("no usable proposals")


def matrix(tr):
    q = mass(tr)
    base = tr.fold.lt(3).to_numpy()
    a = tr[SLOTS].to_numpy()
    mu, sd = scale(a[base], q[base])
    x = np.tanh((a - mu) / sd)
    y = tr.target.to_numpy()
    v = (
        (tr.direct**2).groupby([tr[k] for k in UNIT]).transform("sum") - tr.direct**2
    ) / (tr.plates - 1) - tr.target**2
    return x, y, v.clip(lower=0).to_numpy(), q, base, mu, sd


def train(seed, check):
    tr = development()
    x, y, v, q, base, mu, sd = matrix(tr)

    def evaluate(w, which):
        b, k = fit_line(x[base], y[base], q[base], w)
        err = (b + (x[which] @ w.T) * k - y[which, None]) ** 2 + v[which, None]
        return np.average(err, axis=0, weights=q[which])

    initial = np.random.default_rng(seed).uniform(-1, 1, (64, 16))
    first = np.argsort(evaluate(initial, base), kind="stable")[:24]
    examples = initial[first]
    avg = examples.mean(0)
    g = np.random.default_rng(seed + 13).standard_normal((24, 24))
    banks = {
        "Initial": initial,
        "Mean": avg[None, :],
        "Random": np.random.default_rng(seed + 14).uniform(-1, 1, (24, 16)),
        "Gaussian": np.clip(avg + g @ (examples - avg) / np.sqrt(23), -1, 1),
    }
    new, logs = generate(examples, seed)
    banks.update(new)
    allrows = []
    choices = []
    for label, w in banks.items():
        if w.shape[1] != 16 or not np.isfinite(w).all():
            raise ValueError("weights")
        errors = [
            evaluate(w, f)
            for f in [base, tr.fold.eq(3).to_numpy(), tr.fold.eq(4).to_numpy()]
        ]
        short = np.argsort(errors[1], kind="stable")[:6]
        chosen = short[np.argmin(errors[2][short])]
        table = pd.DataFrame(w, columns=SLOTS)
        table.insert(0, "method", label)
        table.insert(1, "index", np.arange(len(w)))
        for tag, r in zip(["train", "fold3", "fold4"], errors, strict=True):
            table[tag] = r
        table["example"] = (label == "Initial") & table.index.isin(first)
        table["shortlist"] = table.index.isin(short)
        table["chosen"] = table.index == chosen
        allrows.append(table)
        for swap in [0, 1] if label.startswith("ParticleGAN") else [0]:
            z = measured(x) if swap else x
            b, k = fit_line(z[base], y[base], q[base], w[[chosen]])
            choices.append(
                dict(
                    method=label,
                    measured=swap,
                    mode=logs[-1]["mode"]
                    if label.startswith("ParticleGAN")
                    else "baseline",
                    seed=seed,
                    index=chosen,
                    intercept=b.item(),
                    slope=k.item(),
                    **dict(zip(SLOTS, w[chosen], strict=True)),
                )
            )
    dump(f"banks_{seed}.csv.gz", pd.concat(allrows, ignore_index=True), check)
    dump(f"chosen_{seed}.csv", pd.DataFrame(choices), check)
    dump(
        f"search_{seed}.json",
        {
            "study": STUDY,
            "seed": seed,
            "log": logs,
            "examples": first.tolist(),
            "center": mu.tolist(),
            "sd": sd.tolist(),
            "training_drugs": tr[base].key.nunique(),
        },
        check,
    )
    print(STUDY, seed, len(choices), logs[-1]["mode"], len(logs[-1]["repairs"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    train(args.seed, not args.write)
