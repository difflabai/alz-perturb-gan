"""ParticleGAN proposes forecast weights using the development side only."""

import argparse
import sys

import numpy as np
import pandas as pd

from data import (
    BANKS,
    KEY,
    ROOT,
    SEEDS,
    STUDY,
    fit_line,
    mass,
    read,
    roster,
    scale,
    target,
    write,
)

CHECKPOINTS = [300, 750, 1200]


def inputs(df, filename):
    f = read(filename + ".csv.gz")
    if list(f.columns) != [*KEY, *BANKS] or f.duplicated(KEY).any():
        raise ValueError("Changed forecasts")
    matrix = df[KEY].merge(f, on=KEY, how="left", validate="1:1", sort=False)
    if not matrix[KEY].equals(df[KEY].reset_index(drop=True)):
        raise ValueError("reordered")
    a = matrix[BANKS].to_numpy()
    if not np.isfinite(a).all():
        raise ValueError(filename)
    return a


def propose_weights(examples, order, seed):
    sys.path.insert(0, str(ROOT / "repurpose"))
    from search import propose, spec

    cfg = spec()
    if cfg["release"] != "0.18.1" or cfg["recipe"] != "unified_v17":
        raise ValueError("Check the archived release")
    logs = []
    for label, ix in [
        ("original", np.arange(24)),
        ("reversed", np.arange(23, -1, -1)),
        ("draw order", np.argsort(order)),
    ]:
        steps = {}
        try:
            for k, w in propose(examples[ix], seed):
                if not np.isfinite(w).all():
                    raise RuntimeError("Numerical failure at step " + str(k))
                steps[k] = w
        except RuntimeError as e:
            if "Numerical failure at step" not in str(e):
                raise
            logs.append({"order": label, "failure": str(e), "steps": list(steps)})
            continue
        if list(steps) != CHECKPOINTS:
            raise ValueError("unfinished")
        logs.append({"order": label, "failure": "", "steps": list(steps)})
        return {"ParticleGAN " + str(k): w for k, w in steps.items()}, logs
    return {}, logs


def score_function(tr):
    x = inputs(tr, "propose")
    q = mass(tr)
    y = target(tr)
    a = tr.fold.lt(3).to_numpy()
    mu, sd = scale(x[a], q[a])
    members = np.tanh((x - mu) / sd)

    def score(w):
        b, s = fit_line(members[a], y[a], q[a], w)
        errors = ((members @ w.T) * s + b - y[:, None]) ** 2
        return np.array(
            [
                np.average(errors[f], axis=0, weights=q[f])
                for f in [a, tr.fold.eq(3).to_numpy(), tr.fold.eq(4).to_numpy()]
            ]
        )

    return score


def choose(w, label, score):
    loss = score(w)
    if not np.isfinite(loss).all():
        raise ValueError(label)
    top = np.argsort(loss[1], kind="stable")[:4]
    best = top[np.argmin(loss[2, top])]
    df = pd.DataFrame(w, columns=BANKS)
    df["method"] = label
    df["id"] = np.arange(len(w))
    df["shortlisted"] = df.id.isin(top)
    df["selected"] = df.id.eq(best)
    for i, n in enumerate(["train", "fold3", "fold4"]):
        df[n] = loss[i]
    return df


def run(held_side, seed, check):
    tr, _ = roster()
    tr = tr[tr.side.ne(held_side)]
    score = score_function(tr)
    init = np.random.default_rng(seed).uniform(-1, 1, (64, 16))
    order = np.argsort(score(init)[0], kind="stable")[:24]
    examples = init[order]
    avg = examples.mean(0)
    g = np.random.default_rng(seed + 13).standard_normal((24, 24))
    values = {
        "Initial": init,
        "Example average": avg[None, :],
        "Gaussian": np.clip(avg + g @ (examples - avg) / np.sqrt(23), -1, 1),
        "Uniform": np.random.default_rng(seed + 14).uniform(-1, 1, (24, 16)),
    }
    proposals, logs = propose_weights(examples, order, seed)
    values.update(proposals)
    log = {
        "study": STUDY,
        "held_side": held_side,
        "seed": seed,
        "release": "0.18.1",
        "recipe": "unified_v17",
        "example_ids": order.tolist(),
        "attempts": logs,
    }
    runs = pd.concat(
        [choose(w, label, score) for label, w in values.items()], ignore_index=True
    )
    path = f"search_{held_side}_{seed}"
    write(path + ".csv.gz", runs, check)
    write(path + ".json", log, check)
    print(STUDY, held_side, seed, logs, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("side", type=int, choices=(0, 1))
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.side, a.seed, a.check)
