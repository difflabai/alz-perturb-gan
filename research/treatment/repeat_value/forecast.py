"""Lock each forecast before scoring a next reading."""

import argparse
import json
import math

import numpy as np
import pandas as pd

from learn import measured, scale
from roster import (
    HERE,
    ROW,
    SEEDS,
    SLOTS,
    STUDY,
    UNIT,
    development,
    digest,
    dump,
    mass,
    read,
    sha,
    testing,
)

SIMPLE = "First and level"
FULL = "Combined ridge"
PG = "ParticleGAN 1200"
EARLY = "Prior and level"
SHUFFLE = "Shuffled first"
DIRECT = "First unchanged"
ADJ = "First adjusted"
SUB = "Measured ridge"
COLUMNS = {
    "Level": [12],
    "First linear": [13],
    SIMPLE: [12, 13],
    EARLY: list(range(13)),
    FULL: list(range(16)),
    SUB: list(range(16)),
    "First ridge": [12, 13],
}


def model(tr, a, method):
    base = method in [SIMPLE, "Level", "First linear"]
    x = tr[SLOTS].to_numpy()
    w = mass(tr)
    center, sd = scale(x, w)
    y = tr.target.to_numpy()
    avg = np.average(y, weights=w)
    c = COLUMNS[method]

    def transform(x):
        z = (x - center) / sd
        if not base:
            z = np.tanh(z)
        if method == SUB:
            z = measured(z)
        return z[:, c]

    x = transform(x)
    mu = np.average(x, axis=0, weights=w)
    x = x - mu
    gram = (x.T * w) @ x
    coef = np.linalg.solve(
        gram + (0 if base else 10) * np.eye(len(c)), (x.T * w) @ (y - avg)
    )
    return avg + (transform(a) - mu) @ coef


def permuted(x):
    # Match on level, count and ordinal place. A shuffled score never borrows
    # another measurement from the same drug. Singletons remain in place.
    k = x[["pert_dose", "plates"]].copy()
    k["turn"] = x.groupby(UNIT).cumcount()
    rng = np.random.default_rng(6217)
    ix = np.arange(len(x))
    for _, g in k.groupby(["pert_dose", "plates", "turn"]):
        p = rng.permutation(g.index)
        ix[p] = np.roll(p, 1)
    return ix


def fitted(tr, te):
    a = te[SLOTS].to_numpy()
    estimates = {}
    info = []

    def keep(col, p, t, rule, mode="", seed=0, subset=100):
        if col in estimates or not np.isfinite(p).all():
            raise ValueError(col)
        estimates[col] = p
        info.append(
            {
                "method": col,
                "rule": rule,
                "mode": mode,
                "seed": seed,
                "subset": subset,
                "training_drugs": t.key.nunique(),
                "training_families": t.family.nunique(),
            }
        )

    empty = tr.iloc[:0]
    keep(DIRECT, te.direct.to_numpy(), empty, DIRECT)
    keep(ADJ, te.adjusted.to_numpy(), empty, ADJ)
    keep(
        "Training mean",
        np.full(len(a), np.average(tr.target, weights=mass(tr))),
        tr,
        "Training mean",
    )
    for method in COLUMNS:
        keep(method, model(tr, a, method), tr, method)
    p = permuted(te)
    fake = a.copy()
    fake[:, 13:] = a[p, 13:]
    keep(SHUFFLE, model(tr, fake, SIMPLE), tr, SHUFFLE)
    order = sorted(set(tr.family), key=lambda f: digest("repeat-study-17|" + f))
    for pct in [25, 50, 75]:
        t = tr[tr.family.isin(order[: math.ceil(len(order) * pct / 100)])]
        for method in [SIMPLE, EARLY, FULL, SUB, "First ridge"]:
            keep(
                method + " " + str(pct) + "%",
                model(t, a, method),
                t,
                method,
                subset=pct,
            )
    t = tr[tr.fold.lt(3)]
    for method in [FULL, SIMPLE, "First ridge"]:
        keep(method + " fit folds", model(t, a, method), t, method, "fit folds")
    for seed in SEEDS:
        lock = json.loads((HERE / f"search_{seed}.json").read_text())
        center = np.asarray(lock["center"])
        sd = np.asarray(lock["sd"])
        z = np.tanh((a - center) / sd)
        for _, row in read(f"chosen_{seed}.csv").iterrows():
            v = measured(z) if row.measured else z
            y = row.intercept + row.slope * (v @ row[SLOTS].to_numpy(dtype=float))
            name = row.method + (" measured" if row.measured else "")
            keep(name + " / " + str(seed), y, t, name, row["mode"], seed)
    header = te[ROW].copy()
    header["shuffled_key"] = te.key.to_numpy()[p]
    out = pd.concat([header, pd.DataFrame(estimates)], axis=1)
    return out, pd.DataFrame(info)


def run(check):
    tr = development()
    entire = testing()
    te = entire[entire.common].reset_index(drop=True)
    raw, info = fitted(tr, te)
    dump("models.csv", info, check)
    dump("forecasts.csv.gz", raw, check)
    inputs = [
        "../equal_repeats/plates.csv.gz",
        "../equal_repeats/levels.csv.gz",
        "../growth_transfer/families.csv",
        "../repurpose/rankings.csv",
        "../target_check/train.csv",
        "../target_check/inputs.csv",
        "../wider_plates/levels.csv.gz",
        "../wider_plates/plates.csv.gz",
        "../individual_wells/cutoffs.csv",
        "../repurpose/search.py",
        "../target_check/diagnostic.py",
        "PLAN.md",
        "roster.py",
        "learn.py",
        "forecast.py",
        "models.csv",
        "forecasts.csv.gz",
    ]
    for s in SEEDS:
        inputs.extend([f"banks_{s}.csv.gz", f"chosen_{s}.csv", f"search_{s}.json"])
    record = {
        "study": STUDY,
        "hashes": {file: sha(file) for file in inputs},
        "counts": {
            k: [x.key.nunique(), x.family.nunique(), x.groupby(UNIT).ngroups, len(x)]
            for k, x in [("train", tr), ("all", entire), ("common", te)]
        },
    }
    dump("lock.json", record, check)
    print(STUDY, record["counts"], len(info), "rules")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
