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
    import linked_distance as smooth
    import linked_fit as a
    import outside_design as sources
    from linked_fit import HERE, SEEDS, STEPS, publish, read, stamp
    from outside_search import OUT
require_local(a, smooth, sources)
ARMS = ("smooth", "plain", "unpaired")
GROUP = ["scope", "method", "seed"]
TABLES = ("forecasts", "runs", "baselines")
KEYS = ["trial", "key", "drug", "x"]


def provenance():
    files = [
        "outside_fit.py",
        "outside/inputs.json",
        "linked_distance.py",
        "linked_repair.py",
    ]
    return {
        "original": a.fingerprint(),
        "inputs": {k: stamp(HERE / k) for k in files},
        "selection": sources.manifest(),
    }


def sources_for_test():
    sources.locked()
    q = read(OUT / "query.csv")
    if (
        list(q.columns) != KEYS + ["scope"]
        or not q.trial.is_unique
        or not np.isfinite(q.x).all()
    ):
        raise ValueError("Bad test query")
    if list(zip(q.trial, q.scope)) != [
        (r["trial"], scope) for r, scope in sources.splits()
    ]:
        raise ValueError("Check exclusions")
    return q


def training(scope):
    x = sources_for_test()
    q = x.loc[x.scope == scope, KEYS].reset_index(drop=True)
    t = a.panel()
    t = t[~t.drug.isin(scope.split("|"))]
    if (
        q.empty
        or t.key.nunique() < 8
        or set(q.trial) & set(t.trial)
        or set(t.drug) & set(q.drug)
    ):
        raise ValueError("Ill-defined split")
    u = t[["trial", "key", "drug", "x", "y"]]
    m = pd.concat([u, u.assign(x=-u.x, y=-u.y)], ignore_index=True)
    z, mu, sd, w = a.standardize(m)
    np.testing.assert_allclose(mu, 0, atol=1e-12)
    n = len(u)
    np.testing.assert_allclose(w[:n], w[n:], atol=0)
    np.testing.assert_allclose(z[:n], -z[n:], atol=1e-12)
    return u, q, m, z, sd, w


def tasks():
    scopes = sorted(sources_for_test().scope.unique())
    return list(product(scopes, ARMS, SEEDS))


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


def predict(q, g, sd):
    if list(q.columns) != KEYS:
        raise ValueError("Expected test inputs only")
    u = q.x.to_numpy() / sd[0]
    w = np.full(len(g), 1 / len(g))
    v, n = a.local(u, g, w)
    reverse, m = a.local(-u, g, w)
    line = (a.slopes(u, g, w) - a.slopes(-u, g, w)) / 2
    return q[["trial"]].assign(
        forward=sd[1] * v,
        reverse=sd[1] * reverse,
        pred=sd[1] * (v - reverse) / 2,
        line=sd[1] * line,
        minimum_support=np.minimum(n, m),
    )


def archive(path, net):
    params = {
        prefix + "." + k: (
            v.detach().cpu().numpy().copy()
            if torch.is_tensor(v)
            else np.array(json.dumps(v, allow_nan=False, sort_keys=True))
        )
        for prefix, block in (("G", net.G), ("prior", net.prior))
        for k, v in block.state_dict().items()
    }
    if not params or any(
        v.dtype.hasobject or (v.dtype.kind != "U" and not np.isfinite(v).all())
        for v in params.values()
    ):
        raise ValueError("Invalid generator")
    np.savez(path, **params)
    return stamp(path)


def reproduce(path, seed, expected, digest):
    if stamp(path) != expected:
        raise ValueError("Wrong archived weights")
    net = a.model(seed, "v17")
    with np.load(path, allow_pickle=False) as checkpoint:
        for prefix, block in (("G", net.G), ("prior", net.prior)):
            block.load_state_dict(
                {
                    k: (
                        torch.from_numpy(checkpoint[prefix + "." + k])
                        if torch.is_tensor(v)
                        else json.loads(str(checkpoint[prefix + "." + k]))
                    )
                    for k, v in block.state_dict().items()
                },
                strict=True,
            )
    if a.digest(a.draw(net, seed).tobytes()) != digest:
        raise ValueError("Generator did not reproduce")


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
            forecasts.append(predict(q, g, sd).assign(step=step))
            diagnostics.append(
                {
                    "step": step,
                    "draw_sha256": a.digest(g.tobytes()),
                    "params_sha256": archive(path / f"{step}.npz", net),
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
        reproduce(path / f"{row.step}.npz", job[-1], row.params_sha256, row.draw_sha256)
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
        b.astype(
            {"zero": "float64", "minimum_abs_x": "float64", "max_abs_x": "float64"}
        ),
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
            reproduce(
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
