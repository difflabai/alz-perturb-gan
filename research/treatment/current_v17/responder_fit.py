"""Predict an unseen drug's response difference with training groups kept intact."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_distance as smooth
    import linked_fit as a
    import outside_fit as paired
    import responder_data as sources
    from linked_fit import HERE, SEEDS, STEPS, publish, read, stamp
    from responder_screen import OUT
require_local(a, smooth, sources, paired)
ARMS = paired.ARMS
KEYS = paired.KEYS
GROUP = paired.GROUP
TABLES = paired.TABLES


def provenance():
    files = [
        "outside_fit.py",
        "responder_fit.py",
        "responders/inputs.json",
        "linked_distance.py",
        "linked_repair.py",
    ]
    return {
        "original": a.fingerprint(),
        "inputs": {k: stamp(HERE / k) for k in files},
        "selection": sources.manifest(),
    }


def panel():
    sources.locked()
    a.release.configuration()
    t = read(OUT / "pairs.csv")
    if (
        not t.trial.is_unique
        or not np.isfinite(
            t[["x", "y", "left_mean", "right_mean", "left_pct", "right_pct"]]
        )
        .all()
        .all()
    ):
        raise ValueError("Incomplete panel")
    return t


def folds(t, scope):
    u = t[t.key != scope].reset_index(drop=True)
    held = t[t.key == scope]
    if (
        held.empty
        or u.key.nunique() < 3
        or set(u.trial) & set(held.trial)
        or set("|".join(u.ingredients).split("|"))
        & set("|".join(held.ingredients).split("|"))
    ):
        raise ValueError("Overlap or too few groups")
    return u, held[KEYS].reset_index(drop=True)


def training(scope):
    t, q = folds(panel(), scope)
    u = t[["trial", "key", "drug", "x", "y"]]
    m = pd.concat([u, u.assign(x=-u.x, y=-u.y)], ignore_index=True)
    z, mu, sd, w = a.standardize(m)
    np.testing.assert_allclose(mu, 0, atol=1e-12)
    n = len(u)
    np.testing.assert_allclose(w[:n], w[n:], atol=0)
    np.testing.assert_allclose(z[:n], -z[n:], atol=1e-12)
    return u, q, m, z, sd, w


def tasks():
    return list(product(sorted(panel().key.unique()), ARMS, SEEDS))


def baseline(scope):
    train, q, m, _, _, _ = training(scope)

    def scored(x):
        return a.simple(m, x)[["zero", "local", "origin"]]

    y = (scored(q) - scored(q.assign(x=-q.x))) / 2
    return pd.concat([q, y], axis=1).assign(
        scope=scope,
        within=q.x.abs() <= train.x.abs().max(),
        max_abs_x=train.x.abs().max(),
        minimum_abs_x=train.x.abs().min(),
    )


def fit(scope, arm, seed, path):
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
        net = a.model(seed, "v17")
        for step in range(1, max(STEPS) + 1):
            net.step(next(batches))
            if step not in STEPS:
                continue
            g = a.draw(net, seed)
            forecasts.append(paired.predict(q, g, sd).assign(step=step))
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
