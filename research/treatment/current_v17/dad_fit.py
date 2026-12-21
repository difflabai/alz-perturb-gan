"""Fit only on the earlier trials and forecast the signed treatment differences."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import dad_data as sources
    import linked_distance as smooth
    import linked_fit as a
    import other_trials_fit as prev
    from dad_data import OUT
    from linked_fit import HERE, SEEDS, STEPS, publish, read, stamp
require_local(a, smooth, sources, prev)
ARMS = ("smooth", "plain", "unpaired", "smooth21")
GROUP = ["scope", "method", "seed"]
TABLES = ("forecasts", "runs", "baselines")
KEYS = ["trial", "key", "drug", "x"]


def provenance():
    files = [
        HERE / "dad_fit.py",
        HERE / "linked_distance.py",
        HERE / "linked_repair.py",
        HERE / "other_trials_fit.py",
        OUT / "selection.json",
    ]
    return {"original": a.fingerprint(), "inputs": {k.name: stamp(k) for k in files}}


def sources_for_test():
    q = read(OUT / "query.csv")
    if (
        list(q.columns) != KEYS
        or not q.trial.is_unique
        or not np.isfinite(q.x).all()
        or len(q) != 23
    ):
        raise ValueError("Check query")
    if json.loads((OUT / "selection.json").read_bytes()) != sources.receipt():
        raise ValueError("Unverified query")
    t = a.panel()
    mark = read(OUT / "training.csv")
    pd.testing.assert_frame_equal(
        t[["trial", "key", "drug"]].assign(included=True), mark, check_exact=True
    )
    if (
        set(t.key) & set(q.key)
        or set(t.drug) & set(q.drug)
        or set(t.trial) & set(q.trial.str[:11])
        or len(t) != 41
        or t.key.nunique() != 32
    ):
        raise ValueError("Unexpected training overlap")
    return t, q


def training(scope):
    t, q = sources_for_test()
    if scope != "full":
        raise ValueError("Unexpected subset")
    u = t[["trial", "key", "drug", "x", "y"]]
    m = pd.concat([u, u.assign(x=-u.x, y=-u.y)], ignore_index=True)
    z, mu, sd, w = a.standardize(m)
    np.testing.assert_allclose(mu, 0, atol=1e-12)
    n = len(u)
    np.testing.assert_allclose(w[:n], w[n:], atol=0)
    np.testing.assert_allclose(z[:n], -z[n:], atol=1e-12)
    return u, q, m, z, sd, w


def tasks():
    scopes = ["full"]
    return list(product(scopes, ARMS, SEEDS))


def baseline(scope):
    _, q, m, _, _, _ = training(scope)

    def scored(x):
        return a.simple(m, x)[["zero", "local", "origin"]]

    y = (scored(q) - scored(q.assign(x=-q.x))) / 2
    return pd.concat([q, y], axis=1).assign(scope=scope)


def predict(q, g, sd):
    return prev.predict(q, g, sd)


def fit(scope, arm, seed):
    u, q, _, z, sd, w = training(scope)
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
        net = a.model(seed, "v21" if arm == "smooth21" else "v17")
        for step in range(1, max(STEPS) + 1):
            net.step(next(batches))
            if step not in STEPS:
                continue
            g = a.draw(net, seed)
            forecasts.append(predict(q, g, sd).assign(step=step))
            diagnostics.append(
                {
                    "step": step,
                    "draw_sha256": a.digest(g.tobytes()),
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
    f, m = fit(*job)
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
    if (
        len(f) != 23 * len(STEPS) * len(order)
        or len(m) != len(order) * len(STEPS)
        or f.duplicated([*GROUP, "step", "trial"]).any()
    ):
        raise ValueError("Incomplete simulation")
    baseline_table = pd.concat(
        [baseline(k) for k in dict.fromkeys(x[0] for x in order)], ignore_index=True
    )
    pd.testing.assert_frame_equal(
        b.astype({"zero": "float64"}), baseline_table, check_exact=True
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
    np.testing.assert_allclose(f.pred, (f.forward - f.reverse) / 2, atol=1e-13)
    if not f.minimum_support.between(1 - 1e-7, a.N + 1e-7).all():
        raise ValueError("Bad kernel weights")
    if not f[f.trial.isin(b.loc[b.x == 0, "trial"])].pred.eq(0).all():
        raise ValueError("Tie changed")


def receipt():
    return {
        "source": provenance(),
        "outputs": {n: stamp(OUT / (n + ".csv")) for n in TABLES},
    }


def locked():
    if json.loads((OUT / "lock.json").read_text()) != receipt():
        raise ValueError("Changed fit")
    data = [read(OUT / (n + ".csv")) for n in TABLES]
    verify(*data)
    return data


def assemble(cache, check):
    raw = [[], []]
    source = provenance()
    for i, job in enumerate(tasks()):
        info = json.loads((cache / f"fit-{i}.json").read_text())
        if info["source"] != source or info["job"] != list(job):
            raise ValueError("Wrong run")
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
        publish(OUT / (k + ".csv"), v, check)
    publish(OUT / "lock.json", receipt(), check)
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
