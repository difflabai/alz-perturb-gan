"""Select decision weights using only matched development pairs, with full replay."""

import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fixed import (
    FEATURES,
    HERE,
    LABELS,
    LINE,
    ROOT,
    ROUND,
    SEEDS,
    STUDY,
    emit,
    frame,
    stamp,
)

K = 10
RIDGE = ["Old ridge", "New ridge", "Combined ridge"]
FINAL = ["ParticleGAN 22", "ParticleGAN 251"]
CHECKPOINTS = (300, 750, 1200)


def inputs():
    a = frame(HERE / "features.csv")
    if (
        not a.label.isna().equals(a.fold.eq(-1))
        or a.groupby("family").fold.nunique().max() != 1
    ):
        raise ValueError("Labels or fold leak")
    if not (
        a.key.is_unique
        and a.key.is_monotonic_increasing
        and (a.n >= 3).all()
        and (a.low * 2 <= a.high).all()
    ):
        raise ValueError("Incorrect order")
    if set(a.fold) != set(range(-1, 5)) or a.groupby("fold").size().min() < 4:
        raise ValueError("Undersized fold")
    if not np.isfinite(a[FEATURES]).all().all():
        raise ValueError("Nonfinite predictors")
    return a


def normalize(x, train):
    mu = x[train].mean(0)
    sd = x[train].std(0)
    sd[sd == 0] = 1
    return (x - mu) / sd, mu, sd


def centered_rank(x):
    val = rankdata(x, axis=0, method="average")
    val -= val.mean(axis=0)
    norm = np.linalg.norm(val, axis=0)
    return val / np.where(norm == 0, 1, norm)


def correlations(v, y):
    if not np.isfinite(v).all() or not np.isfinite(y).all() or len(y) != len(v):
        raise ValueError("Invalid rankings")
    return centered_rank(v).T @ centered_rank(y)


def candidates(dataset, seed, check=False, replay=False):
    dev = dataset[dataset.fold.ge(0)].reset_index(drop=True)
    fold = dev.fold.to_numpy()
    y = dev.label.to_numpy()
    raw = dev[FEATURES].to_numpy()
    if not np.isfinite(y).all():
        raise ValueError("Missing development label")
    scores = []

    def order(title, w, train, test, n):
        base = np.isin(fold, train)
        use = np.isin(fold, test)
        z, _, _ = normalize(raw, base)
        val = z[use] @ w.T
        c = correlations(val, y[use])
        order = np.argsort(-c, kind="stable")
        scores.append(
            {
                "seed": seed,
                "model": title,
                "folds": ",".join(map(str, test)),
                "drugs": int(use.sum()),
                "vectors": len(w),
                "unique_vectors": len(np.unique(w, axis=0)),
                "unique_picks": len(
                    {
                        tuple(sorted(items))
                        for items in np.argsort(-val, axis=0, kind="stable")[:K].T
                    }
                ),
                "best_index": int(order[0]),
                "best": float(c[order[0]]),
                "mean": float(c.mean()),
                "spread": float(np.ascontiguousarray(w).std(0).mean()),
            }
        )
        return w[order[:n]]

    draws = np.random.default_rng(seed).uniform(-1, 1, (64, 16))
    ex = order("initial", draws, [0, 1, 2], [0, 1, 2], 24)
    mu = ex.mean(axis=0)
    choices = {
        "starting examples": ex,
        "Gaussian": (
            mu
            + np.random.default_rng(seed + 13).standard_normal((24, 24))
            @ (ex - mu)
            / np.sqrt(23)
        ).clip(-1, 1),
        "uniform": np.random.default_rng(seed + 14).uniform(-1, 1, (24, 16)),
    }
    file = HERE / f"proposals_{seed}.csv.gz"
    if replay:
        allw = frame(file)
        audit = json.loads((HERE / f"training_{seed}.json").read_text())
        if (
            audit["seed"] != seed
            or audit["input"] != stamp(HERE / "features.csv")
            or audit["attempts"][-1]["result"] != "completed"
            or audit["recipe"] != "unified_v17"
            or (audit["release"], audit["wheel_sha256"])
            not in {
                (
                    "0.18.1",
                    "6376c5f4698f4a7979edca83673beae8c64060eb024c1145489747b0e6128385",
                ),
                (
                    "0.19.0",
                    "c2e5b72b48c23f96ed63e1dff03a1dbc17fe6a707843c09b1b2050c4cb0727a4",
                ),
            }
        ):
            raise ValueError("Wrong run")
        for step in CHECKPOINTS:
            value = allw[allw.source.eq(str(step))][FEATURES].to_numpy()
            if (
                value.shape != (24, 16)
                or not np.isfinite(value).all()
                or np.abs(value).max() > 1
            ):
                raise ValueError("Bad proposals")
            choices[str(step)] = value
    else:
        sys.path.insert(0, str(ROOT / "repurpose"))
        from search import propose, spec

        cfg = spec()
        if (
            cfg["recipe"] != "unified_v17"
            or cfg["release"] != "0.19.0"
            or tuple(cfg["seeds"]) != SEEDS
        ):
            raise ValueError("Wrong formulation")
        audit = {
            "seed": seed,
            "recipe": cfg["recipe"],
            "release": cfg["release"],
            "wheel_sha256": cfg["wheel_sha256"],
            "input": stamp(HERE / "features.csv"),
            "attempts": [],
        }
        keys = {tuple(t) for t in ex}
        draworder = np.stack([r for r in draws if tuple(r) in keys])
        for name, w in [
            ("original", ex),
            ("reverse", ex[::-1].copy()),
            ("draw", draworder),
        ]:
            steps = {}
            try:
                for step, v in propose(w, seed):
                    steps[step] = v
            except RuntimeError as e:
                if not str(e).startswith("Numerical failure at step "):
                    raise
                audit["attempts"].append(
                    {
                        "order": name,
                        "result": str(e),
                        "completed": list(steps),
                        "weights": {str(s): v.tolist() for s, v in steps.items()},
                    }
                )
            else:
                if tuple(steps) != CHECKPOINTS:
                    raise ValueError("Incomplete run")
                audit["attempts"].append({"order": name, "result": "completed"})
                choices.update({str(s): v for s, v in steps.items()})
                break
        else:
            emit(f"training_{seed}.json", audit, check)
            raise RuntimeError("No complete proposal run")
    emit(f"training_{seed}.json", audit, check)
    allw = pd.concat(
        [
            pd.DataFrame(w, columns=FEATURES).assign(source=k, draw=range(len(w)))
            for k, w in {"initial": draws, **choices}.items()
        ],
        ignore_index=True,
    )
    emit(file, allw, check)
    vectors = {f"Example mean {seed}": mu}
    for title, w in choices.items():
        shortlist = order(title, w, [0, 1, 2], [3], 4)
        best = order(title, shortlist, [0, 1, 2, 3], [4], 1)[0]
        name = (
            "ParticleGAN"
            if title == "1200"
            else ("Step " + title if title.isdigit() else title.capitalize())
        ) + f" {seed}"
        vectors[name] = best
    best = vectors[f"ParticleGAN {seed}"]
    old = best.copy()
    old[10:] = 0
    vectors[f"Remove new {seed}"] = old
    swap = best.copy()
    for src, dst in [(6, 5), (8, 7), (14, 11)]:
        swap[dst] += swap[src]
        swap[src] = 0
    vectors[f"Measured {seed}"] = swap
    return vectors, scores


def regression(X, y, which, keep):
    x, mu, sd = normalize(X, keep)
    v = x[keep][:, which]
    coeff = np.zeros(16)
    bias = y[keep].mean()
    coeff[which] = np.linalg.solve(v.T @ v + np.eye(v.shape[1]), v.T @ (y[keep] - bias))
    raw = coeff / sd
    return raw, bias - mu @ raw


def smaller(a, frac):
    families = sorted(
        a.loc[a.fold.ge(0), "family"].unique(),
        key=lambda f: hashlib.sha256(("matched-cells-20261217|" + f).encode()).digest(),
    )
    chosen = families[: int(np.ceil(len(families) * frac / 100))]
    return a.family.isin(chosen).to_numpy()


def arrange(a, check=False, replay=False):
    train = a.fold.ge(0).to_numpy()
    raw = a[FEATURES].to_numpy()
    y = a.label.to_numpy()
    x, mu, sd = normalize(raw, train)
    vectors = {}
    traces = []
    for seed in SEEDS:
        v, q = candidates(a, seed, check, replay)
        vectors.update(v)
        traces.extend(q)
    emit("search.csv", pd.DataFrame(traces), check)
    emit(
        "transforms.csv",
        pd.DataFrame({"feature": FEATURES, "mean": mu, "scale": sd}),
        check,
    )
    emit(
        "weights.csv",
        pd.DataFrame(vectors, index=FEATURES).T.rename_axis("method").reset_index(),
        check,
    )
    predictors = {k: x @ v for k, v in vectors.items()}
    out = []
    for frac in [25, 50, 75, 100]:
        keep = smaller(a, frac)
        for method, which in zip(
            RIDGE, [slice(0, 10), slice(10, 16), slice(0, 16)], strict=True
        ):
            v, b = regression(raw, y, which, keep)
            name = method + (f" {frac}%" if frac < 100 else "")
            predictors[name] = raw @ v + b
            out.append(
                dict(
                    method=name,
                    percent=frac,
                    drugs=int(keep.sum()),
                    families=a[keep].family.nunique(),
                    intercept=b,
                    **dict(zip(FEATURES, v, strict=True)),
                )
            )
    emit("ridge.csv", pd.DataFrame(out), check)
    predictors.update(
        {
            "Average old": x[:, :10].mean(1),
            "Average new": x[:, 10:].mean(1),
            "Average all": x.mean(1),
            "High level": a.high.to_numpy(),
            "Available lines": a.n.to_numpy(),
            "Best line": a.Max.to_numpy(),
        }
    )
    predictors.update({k: a[k].to_numpy() for k in FEATURES})
    result = pd.DataFrame(predictors)
    if not np.isfinite(result).all().all():
        raise ValueError("Missing predictions")
    result.insert(0, "key", a.key)
    emit("predictions.csv.gz", result, check)
    return result[~train].reset_index(drop=True)


def picks(x):
    if not x.key.is_unique or not x.key.is_monotonic_increasing or len(x) < K:
        raise ValueError("Cannot select ten")
    return {
        k: x.key.iloc[np.argsort(-x[k].to_numpy(), kind="stable")[:K]].tolist()
        for k in x.columns[1:]
    }


def freeze(check=False, replay=False):
    a = inputs()
    x = arrange(a, check, replay)
    if len(x) >= K:
        emit(ROUND / "picks.json", picks(x), check)
        emit(
            ROUND / "round.json",
            {
                "title": LABELS[STUDY] + " · repeated changes at two lower levels",
                "endpoint": f"At two exact concentrations no higher than 1.25 µM in {LINE} at 24 hours, the first plate and the remaining plates together must each clear the direct gene threshold at both levels.",
                "design": f"Retrospective. Ten picks among {len(x)} listed drugs with two repeated levels in at least three other cell lines. Listed families withheld. Blood estimates, growth and patient benefit are separate questions.",
                "source": "research/treatment/matched_cells/PLAN.md",
            },
            check,
        )
    print(STUDY, len(x), len(x.columns) - 1, "methods")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--replay", action="store_true", help="Use retained proposals")
    freeze(**vars(p.parse_args()))
