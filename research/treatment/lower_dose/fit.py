"""Fit high to low concentration transfer without using any external lower-dose values."""

import argparse
import hashlib
import math
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from source_panel import (
    CUT,
    GENERATED,
    HERE,
    MEASURED,
    ROOT,
    SEEDS,
    SLOTS,
    STUDY,
    e,
    emit,
    read,
)

PRIMARY = "Dose ParticleGAN"
SUB = "Dose measured substitute"
MEAN = "Training mean"
LINE = "High regression"
COPY = "Copy high"
SHRINK = "Divide high by ten"
SEEDTAG = {22: "", 251: " repeat"}
CD = "High plus solvent"
RIDGE = "Ridge"
PURE = "Ridge measured inputs"
NOHIGH = "Earlier views alone"
TREES = "Extra trees"
FRACS = [25, 50, 75, 100]


def transform(x, a):
    if not np.isfinite(x[:, :14]).all() or np.isinf(a).any():
        raise ValueError("inputs")
    mean = np.array(
        [np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.0 for c in x.T]
    )
    scale = (np.where(np.isnan(x), mean, x) - mean).std(axis=0)
    return np.tanh(
        (np.where(np.isnan(a), mean, a) - mean) / np.where(scale > 1e-12, scale, 1)
    )


def ridge(x, y, z, penalty=10.0):
    avg = x.mean(0)
    centered = x - avg
    coef = np.linalg.solve(
        centered.T @ centered + np.eye(x.shape[1]) * penalty,
        centered.T @ (y - y.mean()),
    )
    return (z - avg) @ coef + y.mean()


def linear(x, y, z):
    return (
        ridge(x[:, None], y, z[:, None], 0.0)
        if np.std(x) > 1e-12
        else np.full(len(z), y.mean())
    )


def at_fraction(tr, pct):
    families = sorted(
        set(tr.family),
        key=lambda f: hashlib.sha256(("lower.20261216:" + f).encode()).hexdigest(),
    )
    return tr[tr.family.isin(families[: math.ceil(pct * len(families) / 100)])].copy()


def basic(tr, te):
    x = tr[SLOTS].to_numpy()
    z = te[SLOTS].to_numpy()
    y = tr.target.to_numpy()
    dx, dz = transform(x, x), transform(x, z)
    keep = [i for i in range(16) if i not in GENERATED]
    return {
        MEAN: np.full(len(z), y.mean()),
        COPY: z[:, 12],
        SHRINK: z[:, 12] / 10,
        LINE: linear(x[:, 12], y, z[:, 12]),
        CD: ridge(dx[:, [12, 14]], y, dz[:, [12, 14]]),
        RIDGE: ridge(dx, y, dz),
        PURE: ridge(dx[:, keep], y, dz[:, keep]),
        NOHIGH: ridge(dx[:, :12], y, dz[:, :12]),
        TREES: ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=243, n_jobs=1
        )
        .fit(dx, y)
        .predict(dz),
    }


def calibrate(x, y, z, w):
    a = x @ w.T
    b = z @ w.T
    m = a.mean(0)
    var = ((a - m) ** 2).sum(0)
    cov = (a - m).T @ (y - y.mean())
    slope = np.maximum(
        0, np.divide(cov, var, out=np.zeros_like(cov), where=var > 1e-15)
    )
    return y.mean() + (b - m) * slope, y.mean() - m * slope, slope


def proposal_sets(tr, seed):
    from search import propose, spec

    meta = spec()
    if meta["recipe"] != "unified_v17" or meta["release"] != "0.19.0":
        raise ValueError("ParticleGAN settings")
    x = tr[SLOTS].to_numpy()
    y = tr.target.to_numpy()
    fold = tr.fold.to_numpy()
    base = fold < 3
    x = transform(x[base], x)
    initial = np.random.default_rng(seed).uniform(-1, 1, (64, 16))
    log = []

    def select(w, split, count, name):
        mask = base if split == 0 else fold == split
        if not mask.any():
            raise ValueError("empty fold")
        pred, _, slope = calibrate(x[base], y[base], x[mask], w)
        err = ((pred - y[mask, None]) ** 2).mean(axis=0)
        idx = np.argsort(err, kind="stable")
        log.append(
            {
                "seed": seed,
                "method": name,
                "fold": "0-2" if split == 0 else str(split),
                "drugs": int(mask.sum()),
                "proposals": len(w),
                "distinct": len(np.unique(w, axis=0)),
                "flat": int((slope == 0).sum()),
                "best_mse": err[idx[0]],
                "keep": count,
                "failure": "",
            }
        )
        return w[idx[:count]]

    examples = select(initial, 0, 24, "Initial")
    avg = examples.mean(0)
    g = np.random.default_rng(seed + 13).standard_normal((24, 24))
    banks = {
        "Dose Gaussian": np.clip(avg + g @ (examples - avg) / np.sqrt(23), -1, 1),
        "Dose random": np.random.default_rng(seed + 14).uniform(-1, 1, (24, 16)),
    }
    for retry in (False, True):
        prefix = PRIMARY + (" retry" if retry else "")
        try:
            for step, w in propose(examples[::-1].copy() if retry else examples, seed):
                banks[prefix + (" " + str(step) if step != 1200 else "")] = w
            break
        except RuntimeError as err:
            if "Numerical failure at step" not in str(err):
                raise
            log.append(
                {"seed": seed, "method": prefix, "fold": "0-2", "failure": str(err)}
            )
    ordered = {"Initial": initial, "Selected examples": examples, **banks}
    trajectory = [
        dict(seed=seed, method=k, index=i, **dict(zip(SLOTS, row)))
        for k, w in ordered.items()
        for i, row in enumerate(w)
    ]
    selected = {"Dose example mean": avg}
    for name, w in banks.items():
        shortlist = select(w, 3, 4, name)
        selected[name] = select(shortlist, 4, 1, name)[0]
    return selected, trajectory, log


def swapped(x):
    alt = x.copy()
    alt[:, GENERATED] = alt[:, MEASURED]
    return alt


def calibration(tr, te):
    left = tr[tr.fold < 4]
    right = tr[tr.fold == 4]
    if set(left.family) & set(right.family):
        raise ValueError("calibration split")

    def predict(z):
        return linear(
            left.direct.to_numpy(), left.target.to_numpy(), z.direct.to_numpy()
        )

    dist = abs(predict(right) - right.target)
    maxerr = dist.groupby(right.family).max().sort_values()
    rank = math.ceil(0.9 * (len(maxerr) + 1))
    q = float(maxerr.iloc[rank - 1]) if rank <= len(maxerr) else float("inf")
    out = te[
        ["key", "name", "family", "high_plates", "low_uM", "low_plates", "direct"]
    ].copy()
    out["predicted"] = predict(te)
    out["low"] = out.predicted - q
    out["high"] = out.predicted + q
    out["below"] = (out.high <= CUT).astype(int)
    out["above"] = (out.low > CUT).astype(int)
    return out, {
        "calibration_drugs": len(right),
        "calibration_families": len(maxerr),
        "rank": rank,
        "radius": q if np.isfinite(q) else None,
    }


def reference(tr):
    errors = {MEAN: [], LINE: []}
    for j in range(5):
        a, b = tr[tr.fold != j], tr[tr.fold == j]
        if set(a.family) & set(b.family):
            raise ValueError("shared family")
        if not len(b):
            raise ValueError("empty fold")
        y = b.target.to_numpy()
        for k, p in [
            (MEAN, a.target.mean()),
            (
                LINE,
                linear(a.direct.to_numpy(), a.target.to_numpy(), b.direct.to_numpy()),
            ),
        ]:
            errors[k].extend((p - y) ** 2)
    return {k: float(np.mean(v)) for k, v in errors.items()}


def fit(check, refit):
    tr = read("train.csv")
    te = read("inputs.csv")
    if set(tr.family) & set(te.family) or "target" in te or "later_direct" in te:
        raise ValueError("bad input table")
    if len(te.columns[11:]) != 33:
        raise ValueError("original ranking count")
    test = te[te.low_plates.gt(0)]
    sys.path.insert(0, str(ROOT / "repurpose"))
    meta = reference(tr)
    ref = min(meta, key=meta.get)
    intervals, params = calibration(tr, te)
    emit("intervals.csv", intervals, check)
    models = {}
    curve = []
    for p in FRACS:
        a = at_fraction(tr, p)
        vals = basic(a, te)
        for m, x in vals.items():
            curve.append(
                pd.DataFrame(
                    {
                        "percent": p,
                        "drugs": len(a),
                        "families": a.family.nunique(),
                        "method": m,
                        "key": te.key,
                        "forecast": x,
                    }
                )
            )
        if p == 100:
            models.update(vals)
    emit("learning.csv.gz", pd.concat(curve, ignore_index=True), check)
    x = tr[SLOTS].to_numpy()
    z = te[SLOTS].to_numpy()
    xt, zt = transform(x, x), transform(x, z)
    y = tr.target.to_numpy()
    weights = []

    def save(name, vector, replace=False):
        a, b = (swapped(xt), swapped(zt)) if replace else (xt, zt)
        pred, intercept, slope = calibrate(a, y, b, vector[None, :])
        models[name] = pred[:, 0]
        weights.append(
            dict(
                model=name,
                substituted=int(replace),
                intercept=intercept[0],
                slope=slope[0],
                **dict(zip(SLOTS, vector)),
            )
        )

    save("Dose uniform", np.ones(16) / 16)
    attempts = []
    trajectory = []
    if refit:
        for seed in SEEDS:
            chosen, trace, logs = proposal_sets(tr, seed)
            attempts.extend(logs)
            trajectory.extend(trace)
            for method, w in chosen.items():
                save(method + SEEDTAG[seed], w)
                if method.startswith(PRIMARY):
                    save(method.replace(PRIMARY, SUB) + SEEDTAG[seed], w, True)
        emit("attempts.csv", pd.DataFrame(attempts), check)
        emit("proposals.csv.gz", pd.DataFrame(trajectory), check)
    else:
        if not check:
            raise ValueError("require full fit before saving")
        for r in read("weights.csv").to_dict("records")[1:]:
            save(r["model"], np.array([r[k] for k in SLOTS]), bool(r["substituted"]))
    emit("weights.csv", pd.DataFrame(weights), check)
    if not all(np.isfinite(t).all() for t in models.values()):
        raise ValueError("nonfinite forecast")
    preds = pd.concat([te[["key", "name", "family"]], pd.DataFrame(models)], axis=1)
    emit("predictions.csv", preds, check)
    compare = {**models, **{"Original " + m: te[m].to_numpy() for m in te.columns[11:]}}
    order = {
        m: list(test.key.iloc[np.argsort(-z[test.index], kind="stable")])
        for m, z in compare.items()
    }
    top = {m: v[:10] for m, v in order.items()}
    if len(top) < 45 or len({tuple(sorted(v)) for v in top.values()}) < 2:
        raise ValueError("no distinct selections")
    e.public(HERE / "orders.json", order, check)
    e.public(
        HERE / "lock.json",
        dict(
            study=STUDY,
            training=len(tr),
            eligible=len(te),
            test=len(test),
            threshold=CUT,
            alternative=float(max(0.05, tr.target.quantile(0.9))),
            cross_validation=meta,
            reference=ref,
            **params,
            files={
                f: e.digest(HERE / f)
                for f in [
                    "PLAN.md",
                    "MODELS.md",
                    "train.csv",
                    "inputs.csv",
                    "predictions.csv",
                    "intervals.csv",
                    "weights.csv",
                    "proposals.csv.gz",
                    "learning.csv.gz",
                    "attempts.csv",
                    "orders.json",
                ]
            },
        ),
        check,
    )
    print(STUDY, len(models), ref, params, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--refit", action="store_true")
    a = p.parse_args()
    fit(not a.write, a.refit)
