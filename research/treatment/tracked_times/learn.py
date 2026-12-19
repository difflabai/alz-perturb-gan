"""Optimize 16 forecast weights using development drugs only."""

import argparse
import sys
from contextlib import nullcontext

import numpy as np
import pandas as pd

from features import from_values, task
from panels import CODE, ROOT, SEEDS, SLOTS, dump, mass, read, verify


def scale(a, q):
    center = np.average(a, axis=0, weights=q)
    sd = np.sqrt(np.average((a - center) ** 2, axis=0, weights=q))
    return center, np.where(sd > 1e-12, sd, 1.0)


def ablate(t, variant):
    a = t[SLOTS].to_numpy().copy()
    if variant == 1:
        a[:, -2] = t["CellGemma measured"]
        a[:, -1] = t["Measured mix"]
    return a


def transform(t, variant, mu, sd):
    x = np.tanh((ablate(t, variant) - mu) / sd)
    if variant == 2:
        x[:, -2:] = 0
    return x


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
    if cfg["release"] != "0.19.0" or cfg["recipe"] != "unified_v17":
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
    base = tr.fold.between(0, 2).to_numpy()
    if len(tr) != 2697 or not tr.role.eq("development").all():
        raise ValueError("training membership")
    mu, sd = scale(ablate(tr, 0)[base], q[base])
    x = transform(tr, 0, mu, sd)
    y = tr.target.to_numpy()
    return x, y, q, base, mu, sd


def train(code, seed, check):
    verify()
    frame = from_values(read("components_tune.csv.gz"))
    tr = task(frame[frame.role.eq("development")], code)
    x, y, q, base, mu, sd = matrix(tr)

    def evaluate(w, which):
        b, k = fit_line(x[base], y[base], q[base], w)
        err = (b + (x[which] @ w.T) * k - y[which, None]) ** 2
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
        for swap in [0, 1, 2] if label.startswith("ParticleGAN") else [0]:
            z = transform(tr, swap, mu, sd)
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
    dump(f"banks_{code}_{seed}.csv.gz", pd.concat(allrows, ignore_index=True), check)
    dump(f"chosen_{code}_{seed}.csv", pd.DataFrame(choices), check)
    dump(
        f"search_{code}_{seed}.json",
        {
            "endpoint": code,
            "seed": seed,
            "log": logs,
            "examples": first.tolist(),
            "center": mu.tolist(),
            "sd": sd.tolist(),
            "training_drugs": tr[base].key.nunique(),
        },
        check,
    )
    print(code, seed, len(choices), logs[-1]["mode"], len(logs[-1]["repairs"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("code", choices=CODE)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    train(args.code, args.seed, not args.write)
