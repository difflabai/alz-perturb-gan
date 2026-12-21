"""Give both group means to the same ParticleGAN, without sharing a trial across splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import isotonic_regression

from iteration_scope import local_imports, require_local

with local_imports():
    import responder_fit as previous
    import responder_models as shapes
    from responder_fit import (
        ARMS,
        GROUP,
        HERE,
        STEPS,
        TABLES,
        a,
        paired,
        publish,
        read,
        smooth,
        stamp,
    )
require_local(previous, shapes, a, smooth, paired)
KEYS = ["trial", "key", "drug", "x", "left_mean", "right_mean"]
SIDES = ("left", "right")


def out():
    return previous.OUT / "arms"


def provenance():
    return {
        "original": previous.provenance(),
        "inputs": {
            file: stamp(HERE / file)
            for file in (
                "responder_arms.py",
                "RESPONDERS_ARMS_PLAN.md",
                "responder_models.py",
            )
        },
        "pairs": stamp(previous.OUT / "pairs.csv"),
    }


def separate(t, scope):
    train, kept = previous.folds(t, scope)
    q = t.loc[t.key == scope, KEYS].reset_index(drop=True)
    if not kept.equals(q[previous.KEYS]):
        raise ValueError("Different test trials")
    # Two linked observations, never two trials. The arm means are known at inference.
    rows = pd.concat(
        [
            train[["key", "trial"]].assign(x=train[s + "_mean"], y=train[s + "_pct"])
            for s in SIDES
        ],
        ignore_index=True,
    )
    z, mu, sd, w = a.standardize(rows)
    n = len(train)
    np.testing.assert_allclose(w[:n], w[n:], rtol=0, atol=0)
    if len(q) + len(train) != len(t):
        raise ValueError("Incomplete split")
    return train, q, mu, z, sd, w


def training(scope):
    return separate(previous.panel(), scope)


def tasks():
    return previous.tasks()


def isotonic(x, y, z, w):
    # Pool duplicate inputs before fitting the constrained least squares curve.
    grid, ix = np.unique(x, return_inverse=True)
    mass = np.bincount(ix, weights=w)
    values = np.bincount(ix, weights=w * y) / mass
    if not np.all(mass > 0) or len(grid) < 2:
        raise ValueError("Need varying means")
    fit = isotonic_regression(values, weights=mass, increasing=True)
    return np.interp(z, grid, fit.x)


def estimates(q, g, mu, sd, w=None, monotone=False):
    if list(q.columns) != KEYS:
        raise ValueError("Only observed means at prediction time")
    if w is None:
        w = np.full(len(g), 1 / len(g))
    ans = q[["trial"]].copy()
    uq = []
    for side in SIDES:
        vals = q[side + "_mean"].to_numpy(dtype=float)
        u = (vals - mu[0]) / sd[0]
        base, count = a.local(u, g, w)
        uq.append(count)
        cols = {"pred": base, "line": a.slopes(u, g, w)}
        if monotone:
            cols["monotone"] = isotonic(g[:, 0], g[:, 1], u, w)
        for tag, v in cols.items():
            ans[side + "_" + tag] = np.clip(mu[1] + sd[1] * v, 0, 100)
    for tag in cols:
        ans[tag] = ans["left_" + tag] - ans["right_" + tag]
    ans["minimum_support"] = np.minimum(*uq)
    return ans


def baseline(scope):
    train, q, mu, z, sd, w = training(scope)
    raw = estimates(q, z, mu, sd, w, monotone=True).drop(columns="trial")
    vals = train[["left_mean", "right_mean"]].to_numpy()
    q = q.copy()
    q["scope"] = scope
    q["minimum"] = vals.min()
    q["maximum"] = vals.max()
    q["within"] = q.left_mean.between(q.minimum, q.maximum) & q.right_mean.between(
        q.minimum, q.maximum
    )
    return pd.concat([q, raw], axis=1)


def fit(scope, arm, seed, path):
    u, q, mu, z, sd, w = training(scope)
    if arm not in ARMS:
        raise ValueError("Unknown model")
    batches = (
        a.batches(z, w, "v17", seed)
        if arm == "plain"
        else smooth.train_batches(
            z, w, "unpaired" if arm == "unpaired" else "smooth", seed
        )
    )
    forecasts = []
    diagnostics = []
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = a.model(seed, "v17")
        for step in range(1, max(STEPS) + 1):
            net.step(next(batches))
            if step not in STEPS:
                continue
            g = a.draw(net, seed)
            forecasts.append(estimates(q, g, mu, sd).assign(step=step))
            diagnostics.append(
                {
                    "step": step,
                    "draw_sha256": a.digest(g.tobytes()),
                    "params_sha256": paired.archive(path / f"{step}.npz", net),
                    "x_sd": g[:, 0].std(),
                    "y_sd": g[:, 1].std(),
                    "rho": np.corrcoef(g.T)[0, 1],
                    "target_rho": w @ (z[:, 0] * z[:, 1]),
                    "trials": len(u),
                    "drugs": u.key.nunique(),
                }
            )
        if net.completed_steps != max(STEPS):
            raise ValueError("Incomplete training")
    return pd.concat(forecasts, ignore_index=True), pd.DataFrame(diagnostics)


def train(cache, i):
    job = tasks()[i]
    path = cache / f"net-{i}"
    path.mkdir(parents=True, exist_ok=True)
    f, m = fit(*job, path)
    for row in m.itertuples():
        paired.reproduce(
            path / f"{row.step}.npz", job[-1], row.params_sha256, row.draw_sha256
        )
    publish(
        cache / f"fit-{i}.json",
        {
            "job": list(job),
            "source": provenance(),
            "f": f.to_dict("records"),
            "m": m.to_dict("records"),
        },
        False,
    )
    print(i, job, "done", flush=True)


def verify(f, m, b):
    order = tasks()
    baseline_table = pd.concat(
        [baseline(k) for k in dict.fromkeys(x[0] for x in order)], ignore_index=True
    )
    pd.testing.assert_frame_equal(
        b.astype({k: v for k, v in baseline_table.dtypes.items() if v.kind == "f"}),
        baseline_table,
        check_exact=True,
    )
    for table in [f, m]:
        if (
            set(table[GROUP].itertuples(index=False, name=None)) != set(order)
            or not np.isfinite(table.select_dtypes("number").to_numpy()).all()
        ):
            raise ValueError("Missing run")
    for scope, arm, seed in order:
        t, q, *_ = training(scope)

        def take(df, scope=scope, arm=arm, seed=seed):
            return df[(df.scope == scope) & (df.method == arm) & (df.seed == seed)]

        d = take(m).set_index("step", verify_integrity=True)
        p = take(f).pivot(index="trial", columns="step", values="pred")
        if (
            not d.trials.eq(len(t)).all()
            or not d.drugs.eq(t.key.nunique()).all()
            or set(d.index) != set(STEPS)
        ):
            raise ValueError("Wrong training set")
        if (
            set(p.index) != set(q.trial)
            or set(p.columns) != set(STEPS)
            or p.isna().any().any()
        ):
            raise ValueError("Missing trial")
    for method in ("pred", "line"):
        np.testing.assert_allclose(
            f[method], f["left_" + method] - f["right_" + method], atol=1e-13
        )
        if not all(f[s + "_" + method].between(0, 100).all() for s in SIDES):
            raise ValueError("Invalid rate")
    if not f.minimum_support.between(1 - 1e-7, a.N + 1e-7).all():
        raise ValueError("Bad kernel weights")
    if not f[f.trial.isin(b.loc[b.x == 0, "trial"])].pred.eq(0).all():
        raise ValueError("Tie changed")


def receipt():
    return {
        "source": provenance(),
        "outputs": {n: stamp(out() / (n + ".csv")) for n in TABLES},
    }


def locked():
    if json.loads((out() / "lock.json").read_text()) != receipt():
        raise ValueError("Changed fit")
    data = [read(out() / (n + ".csv")) for n in TABLES]
    verify(*data)
    return data


def assemble(cache, check):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw = [[], []]
    source = provenance()
    for i, job in enumerate(tasks()):
        info = json.loads((cache / f"fit-{i}.json").read_text())
        if info["source"] != source or info["job"] != list(job):
            raise ValueError("Wrong run")
        for item in info["m"]:
            paired.reproduce(
                cache / f"net-{i}" / f"{item['step']}.npz",
                job[-1],
                item["params_sha256"],
                item["draw_sha256"],
            )
        for rows, k in zip(raw, ["f", "m"], strict=True):
            rows.append(
                pd.DataFrame(info[k]).assign(**dict(zip(GROUP, job, strict=True)))
            )
    results = [pd.concat(v, ignore_index=True) for v in raw]
    results.append(
        pd.concat(
            [baseline(s) for s in dict.fromkeys(v[0] for v in tasks())],
            ignore_index=True,
        )
    )
    verify(*results)
    for k, v in zip(TABLES, results, strict=True):
        publish(out() / (k + ".csv"), v, check)
    publish(out() / "lock.json", receipt(), check)
    locked()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", nargs="?", type=Path)
    cli.add_argument("--index", nargs="+", type=int)
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.index:
        if (
            args.check
            or not (args.wheel and args.cache)
            or not set(args.index) <= set(range(len(tasks())))
        ):
            cli.error("Cache, wheel and valid jobs required")
        a.release.audit(args.wheel)
        for ix in args.index:
            train(args.cache, ix)
    elif args.cache:
        assemble(args.cache, args.check)
    elif args.check:
        locked()
    else:
        cli.error("Provide cache or --check")
