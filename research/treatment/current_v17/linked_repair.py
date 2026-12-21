"""Search for lost variation using training distributions only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_exclude as extra
    import linked_fit as a
    from linked_fit import HERE, OUT, SEEDS, STEPS, N, publish, read, stamp
require_local(extra)
require_local(a)
TIMES = (25, 50, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000)
ARMS = ("v17", "broken", "leaky")
AX = np.arange(16) * np.pi / 16
PROJECT = np.stack((np.cos(AX), np.sin(AX)))
PROBS = (np.arange(256) + 0.5) / 256
FILE = "repair"
GROUP = ["size", "fold", "method", "seed"]


def fingerprint():
    return {
        "prior": a.fingerprint(),
        "code": stamp(HERE / "linked_repair.py"),
        "plan": stamp(HERE / "LINKED_REPAIR.md"),
        "exclusion": extra.fingerprint(),
    }


def geometry(z, w, broken):
    if not broken:
        return z, w
    x, y = np.meshgrid(z[:, 0], z[:, 1], indexing="ij")
    return np.column_stack([x.ravel(), y.ravel()]), np.outer(w, w).ravel()


def slices(z, w=None):
    if not (np.isfinite(z).all() and z.ndim == 2 and z.shape[1] == 2):
        raise ValueError("Invalid samples")
    v = z @ PROJECT
    if w is None:
        return np.sort(v, axis=0)[np.floor(len(v) * PROBS).astype(int)]
    if len(w) != len(v) or not (w > 0).all() or not np.isclose(w.sum(), 1):
        raise ValueError("Invalid mass")
    out = []
    for u in v.T:
        order = np.argsort(u, kind="stable")
        ix = np.searchsorted(np.cumsum(w[order]), PROBS, side="right")
        out.append(u[order[ix]])
    return np.stack(out, axis=1)


def choice(scores):
    if set(scores) != set(TIMES) or not np.isfinite(list(scores.values())).all():
        raise ValueError("Incomplete trace")
    return min(scores, key=lambda t: (scores[t], t))


def make_model(seed, method):
    if method != "leaky":
        return a.model(seed, method)
    # Same deterministic weights. Activation layers have no parameters.
    net = a.model(seed, a.PRIMARY)
    for part in (net.G, net.D):
        if sum(isinstance(x, nn.Tanh) for x in part) != 2:
            raise ValueError("Missing hidden activations")
        for i, x in enumerate(part):
            if isinstance(x, nn.Tanh):
                part[i] = nn.LeakyReLU(0.2)
    return net


def trace(train, method, seed):
    z, mu, sd, w = a.standardize(train)
    base = slices(*geometry(z, w, method == "broken"))
    batches = a.batches(z, w, method, seed)
    draws = {}
    diag = []
    scores = {}
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = make_model(seed, method)
        for step in range(1, max(TIMES) + 1):
            net.step(next(batches))
            if step not in TIMES:
                continue
            g = a.draw(net, seed)
            draws[step] = g
            scores[step] = float(np.abs(slices(g) - base).mean())
            diag.append(
                {
                    "step": step,
                    "distance": scores[step],
                    "draw_sha256": a.digest(g.tobytes()),
                    "draw_rho": np.corrcoef(g.T)[0, 1],
                    "draw_sd_x": g[:, 0].std(),
                    "draw_sd_y": g[:, 1].std(),
                    "draw_mean_x": g[:, 0].mean(),
                    "draw_mean_y": g[:, 1].mean(),
                    "rho": w @ (z[:, 0] * z[:, 1]),
                    "drugs": train.key.nunique(),
                    "trials": len(train),
                }
            )
        if net.completed_steps != max(TIMES):
            raise ValueError("Early stop")
    best = choice(scores)
    return mu, sd, draws, pd.DataFrame(diag).assign(selected=lambda t: t.step.eq(best))


def predict(q, mu, sd, draws):
    if "y" in q:
        raise ValueError("Unexpected outcome")
    u = (q.x.to_numpy(dtype=float) - mu[0]) / sd[0]
    v = np.full(N, 1 / N)
    records = []
    for step, g in draws.items():
        values, neff = a.local(u, g, v)
        records.append(
            q[["trial"]].assign(step=step, pred=mu[1] + sd[1] * values, support=neff)
        )
    return pd.concat(records, ignore_index=True)


def tasks(x):
    for arm in ARMS:
        for k in a.folds(x):
            for seed in SEEDS:
                yield "full", k, arm, seed
    for k in a.folds(x):
        for seed in SEEDS:
            yield "removed", k, a.PRIMARY, seed


def split(x, size, k):
    if size == "full":
        return a.split(x, k, "full")
    if size == "removed":
        _, key = extra.data()
        return extra.split(x, key, k)
    raise ValueError("Unknown size")


def train_one(cache, index):
    x = a.panel()
    size, k, arm, seed = job = list(tasks(x))[index]
    train, q = split(x, size, k)
    mu, sd, draws, d = trace(train, arm, seed)
    f = predict(q, mu, sd, draws)
    publish(
        cache / f"repair-{index}.json",
        {
            "job": list(job),
            "inputs": fingerprint(),
            "pred": f.to_dict("records"),
            "diag": d.to_dict("records"),
        },
        False,
    )
    print(index, job, "selected", d[d.selected].step.item(), flush=True)


def source_data():
    x, f, d, _ = a.locked()
    sources = {"full": (f[f["size"] == "full"], d[d["size"] == "full"])}
    _, f, d, _s = extra.locked()
    sources["removed"] = (f, d)
    return x, sources


def subset(t, size, k, arm, seed):
    return t[(t.method == arm) & (t.seed == seed) & (t.fold == k) & t["size"].eq(size)]


def verify(f, d):
    x, source = source_data()
    expected = set(tasks(x))
    for frame in (f, d):
        if (
            set(frame[GROUP].itertuples(index=False, name=None)) != expected
            or not np.isfinite(frame.select_dtypes("number").to_numpy()).all()
        ):
            raise ValueError("Missing arm or invalid value")
    if not f.support.between(1 - 1e-7, N + 1e-7).all():
        raise ValueError("Invalid weighting")
    for size, k, arm, seed in expected:
        train, q = split(x, size, k)
        j = subset(d, size, k, arm, seed).set_index("step", verify_integrity=True)
        selected = choice(j.distance.to_dict())
        if (
            list(j[j.selected].index) != [selected]
            or not j.drugs.eq(train.key.nunique()).all()
            or not j.trials.eq(len(train)).all()
        ):
            raise ValueError("Selection or training changed")
        m = subset(f, size, k, arm, seed).pivot(
            index="trial", columns="step", values="pred"
        )
        if (
            set(m.index) != set(q.trial)
            or set(m.columns) != set(TIMES)
            or m.isna().any().any()
        ):
            raise ValueError("Trial omitted")
        if arm == "leaky":
            continue
        old, ref = source[size]
        old = subset(old, "full", k, arm, seed).pivot(
            index="trial", columns="step", values="pred"
        )
        ref = subset(ref, "full", k, arm, seed).set_index("step", verify_integrity=True)
        if not j.loc[list(STEPS)].draw_sha256.equals(ref.loc[list(STEPS)].draw_sha256):
            raise ValueError("Original draws changed")
        pd.testing.assert_frame_equal(
            m.loc[:, list(STEPS)], old.loc[:, list(STEPS)], check_exact=True
        )
    return x


def receipt():
    return {
        "inputs": fingerprint(),
        "outputs": {
            f: stamp(OUT / (f + ".csv")) for f in ("repair_models", "repair_moments")
        },
    }


def frozen():
    if json.loads((OUT / "repair.json").read_text()) != receipt():
        raise ValueError("Changed models")
    f, d = (
        read(OUT / (k + ".csv")).astype({"fold": str})
        for k in ["repair_models", "repair_moments"]
    )
    return verify(f, d), f, d


def assemble(cache, check):
    out = []
    diag = []
    inputs = fingerprint()
    for i, job in enumerate(tasks(a.panel())):
        item = json.loads((cache / f"repair-{i}.json").read_text())
        if item["job"] != list(job) or item["inputs"] != inputs:
            raise ValueError("Changed fit")
        cols = dict(zip(GROUP, job, strict=True))
        out.append(pd.DataFrame(item["pred"]).assign(**cols))
        diag.append(pd.DataFrame(item["diag"]).assign(**cols))
    f = pd.concat(out, ignore_index=True)
    d = pd.concat(diag, ignore_index=True)
    verify(f, d)
    publish(OUT / "repair_models.csv", f, check)
    publish(OUT / "repair_moments.csv", d, check)
    publish(OUT / "repair.json", receipt(), check)
    frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--index", type=int, nargs="+")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.index:
        if (
            not args.wheel
            or not args.cache
            or args.check
            or not set(args.index) <= set(range(len(list(tasks(a.panel())))))
        ):
            cli.error("Wheel, valid job and cache required")
        a.release.audit(args.wheel)
        for i in args.index:
            train_one(args.cache, i)
    elif args.cache:
        assemble(args.cache, args.check)
    elif args.check:
        frozen()
    else:
        cli.error("Supply cache or --check")
