"""Fit a joint distribution of paired trial effects, leaving whole drugs out."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from particlegan import GANTrainer, get_recipe, init
from particlegan.priors import NormalNoiseManipulator
from torch import nn

from iteration_scope import local_imports, require_local

with local_imports():
    import active_release as release
require_local(release)

HERE = Path(__file__).resolve().parent
OUT = HERE / "linked"
TARGETS = ("alendronic acid", "risedronic acid", "teriparatide")
STEPS = (750, 1500, 3000)
SEEDS = (22, 251)
N = 4096
PRIMARY = "v17"
METHODS = {"v17": "unified_v17", "v21": "unified_v21", "broken": "unified_v17"}
SIMPLE = ("zero", "average", "linear", "origin", "local")
VERSION = {"release": release.RELEASE, "wheel": release.WHEEL_SHA256}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def stamp(f):
    return digest(f.read_bytes())


def publish(path, obj, check):
    path.parent.mkdir(exist_ok=True, parents=True)
    if isinstance(obj, pd.DataFrame):
        text = obj.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    else:
        text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if check:
        if path.read_text() != text:
            raise ValueError("Stale result: " + str(path))
    else:
        path.write_text(text)


def read(p):
    return pd.read_csv(p, float_precision="round_trip", keep_default_na=False)


def fingerprint():
    items = [
        "LINKED_PLAN.md",
        "linked_data.py",
        "linked_fit.py",
        "iteration_scope.py",
        "linked/pairs.csv",
        "linked/review.csv",
        "linked/input.json",
        "../formulation.active.json",
        "active_release.py",
    ]
    return {**VERSION, "sha256": {i: stamp(HERE / i) for i in items}}


def panel():
    release.configuration()
    x = read(OUT / "pairs.csv")
    if (
        not x.trial.is_unique
        or not x.key.str.strip().ne("").all()
        or not np.isfinite(x[["x", "y"]].to_numpy()).all()
    ):
        raise ValueError("Check trial coverage, parents and paired values")
    if (
        x.groupby("key").drug.nunique().max() != 1
        or x.groupby("drug").key.nunique().max() != 1
        or x.key.nunique() < 8
    ):
        raise ValueError("Check parent mapping")
    return x


def order(keys):
    return sorted(set(keys), key=lambda k: digest(k.encode()))


def folds(x):
    all_keys = order(x.key)
    groups = {str(f): all_keys[f::4] for f in range(4)}
    if set(TARGETS) <= set(all_keys):
        groups["joint"] = list(TARGETS)
    return groups


def split(x, fold, size):
    test = folds(x)[fold]
    left = [k for k in order(x.key) if k not in test]
    if size == "half":
        left = left[: (len(left) + 1) // 2]
    elif size != "full":
        raise ValueError(size)
    train = x[x.key.isin(left)].copy()
    held = x[x.key.isin(test)][["trial", "key", "drug", "x"]].copy()
    if (
        set(train.key) & set(held.key)
        or set(train.trial) & set(held.trial)
        or not len(held)
        or train.key.nunique() < 2
    ):
        raise ValueError("Unsafe split")
    return train, held


def standardize(a):
    z = a[["x", "y"]].to_numpy(dtype=float)
    w = 1 / a.groupby("key").key.transform("size").to_numpy(dtype=float)
    w /= w.sum()
    mu = w @ z
    sd = np.sqrt(w @ (z - mu) ** 2)
    if not np.isfinite(z).all() or (sd <= 1e-12).any():
        raise ValueError("No variation")
    return (z - mu) / sd, mu, sd, w


def slopes(query, z, w):
    center = w @ z
    delta = z - center
    xx = w @ delta[:, 0] ** 2
    if not np.isfinite(z).all() or xx < 1e-12:
        raise ValueError("Collapsed X")
    return center[1] + (query - center[0]) * (w @ (delta[:, 0] * delta[:, 1])) / xx


def local(query, z, w):
    v = np.log(w)[None, :] - 2 * (np.subtract.outer(query, z[:, 0])) ** 2
    v = np.exp(v - v.max(axis=1, keepdims=True))
    v /= v.sum(1, keepdims=True)
    return v @ z[:, 1], 1 / np.square(v).sum(1)


def simple(a, q):
    z, mu, sd, w = standardize(a)
    x = q.x.to_numpy(dtype=float)
    u = (x - mu[0]) / sd[0]
    original = a[["x", "y"]].to_numpy(dtype=float)
    b = local(u, z, w)[0]
    results = q.copy()
    results["outside"] = (x < original[:, 0].min()) | (x > original[:, 0].max())
    results["zero"] = 0.0
    results["average"] = mu[1]
    results["linear"] = slopes(x, original, w)
    results["origin"] = (
        x * ((w * original[:, 0]) @ original[:, 1]) / (w @ original[:, 0] ** 2)
    )
    results["local"] = b * sd[1] + mu[1]
    return results


def model(seed, method):
    cfg = release.configuration()
    settings = cfg["variants"]["primary"].copy()
    sigma = settings.pop("prior_sigma")
    r = get_recipe(METHODS[method], **cfg["settings"], **settings)

    def net(n, m, k):
        o = nn.Sequential(
            nn.Linear(n, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, m)
        )
        init.deterministic_orthogonal_(o, seed=k)
        return o

    g = net(r.z_dim, 2, seed)
    d = net(2, 1, seed + 1)
    return GANTrainer(
        r, g, d, prior=r.make_prior(sigma=sigma), seed=seed, serial_backward=True
    )


def batches(z, w, method, seed):
    rng = np.random.default_rng(seed + 111)
    control = np.random.default_rng(8035 + seed)
    while True:
        t = z[rng.choice(len(z), 64, p=w)]
        if method == "broken":
            t[:, 1] = z[control.choice(len(z), 64, p=w), 1]
        yield torch.from_numpy(t.astype(np.float32))


@torch.no_grad()
def draw(t, seed):
    (noise,) = [m for m in t.prior.modules() if isinstance(m, NormalNoiseManipulator)]
    old = noise.sigma
    if old != 0.15:
        raise ValueError("Different prior")
    try:
        noise.sigma = 0.25
        out = (
            t.sample(N, generator=torch.Generator().manual_seed(9065 + seed))
            .numpy()
            .astype(float)
        )
    finally:
        noise.sigma = old
    if out.shape != (N, 2) or not np.isfinite(out).all():
        raise ValueError("Invalid draw")
    return out


def fit(a, q, method, seed, steps=STEPS):
    z, mu, sd, w = standardize(a)
    u = (q.x.to_numpy(dtype=float) - mu[0]) / sd[0]
    v = np.full(N, 1 / N)
    b = batches(z, w, method, seed)
    pred = []
    diag = []
    train_sha = digest(
        a[["trial", "key", "x", "y"]].to_csv(index=False, float_format="%.17g").encode()
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        t = model(seed, method)
        for i in range(1, max(steps) + 1):
            t.step(next(b))
            if i not in steps:
                continue
            g = draw(t, seed)
            val, neff = local(u, g, v)
            l = slopes(u, g, v)
            stamp_row = {"method": method, "seed": seed, "step": i}
            pred.append(
                q[["trial"]].assign(
                    **stamp_row,
                    pred=mu[1] + val * sd[1],
                    line=mu[1] + l * sd[1],
                    kernel_support=neff,
                )
            )
            diag.append(
                dict(
                    **stamp_row,
                    training_sha256=train_sha,
                    draw_sha256=digest(g.tobytes()),
                    trials=len(a),
                    drugs=a.key.nunique(),
                    train_x=mu[0],
                    train_y=mu[1],
                    scale_x=sd[0],
                    scale_y=sd[1],
                    rho=w @ (z[:, 0] * z[:, 1]),
                    draw_mean_x=g[:, 0].mean(),
                    draw_mean_y=g[:, 1].mean(),
                    draw_sd_x=g[:, 0].std(),
                    draw_sd_y=g[:, 1].std(),
                    draw_rho=np.corrcoef(g.T)[0, 1],
                )
            )
        if t.completed_steps != max(steps):
            raise ValueError("Training incomplete")
    return pd.concat(pred, ignore_index=True), pd.DataFrame(diag)


def task(x):
    for k in folds(x):
        for size in ["full", "half"]:
            for name in METHODS if size == "full" else [PRIMARY]:
                for seed in SEEDS:
                    yield k, size, name, seed


def runner(cache, index):
    x = panel()
    k, size, name, seed = list(task(x))[index]
    a, q = split(x, k, size)
    y, d = fit(a, q, name, seed)
    obj = {
        "inputs": fingerprint(),
        "position": index,
        "pred": y.to_dict("records"),
        "checks": d.to_dict("records"),
    }
    p = cache / f"fit-{index}.json"
    publish(p, obj, False)
    print(k, size, name, seed, "complete", flush=True)


def check_fits(x, fits, diag):
    if (
        not np.isfinite(
            fits[["pred", "line", "kernel_support"]].to_numpy(dtype=float)
        ).all()
        or not np.isfinite(diag.select_dtypes("number").to_numpy(dtype=float)).all()
        or not fits.kernel_support.between(1 - 1e-7, N + 1e-7).all()
    ):
        raise ValueError("Invalid prediction")

    def expected():
        for k, size, name, seed in task(x):
            _a, q = split(x, k, size)
            for step in STEPS:
                for trial in q.trial:
                    yield k, size, name, seed, step, trial

    def index(d, ids):
        return sorted(d[ids].itertuples(index=False, name=None))

    cols = ["fold", "size", "method", "seed", "step"]
    want = list(expected())
    if index(fits, cols + ["trial"]) != sorted(want) or index(diag, cols) != sorted(
        {r[:-1] for r in want}
    ):
        raise ValueError("Missing trial fit")
    if not diag.groupby(["fold", "size"]).training_sha256.nunique().eq(1).all():
        raise ValueError("Training across seeds")
    if (
        diag.training_sha256.str.len().ne(64).any()
        or diag.draw_sha256.str.len().ne(64).any()
    ):
        raise ValueError("Incomplete training provenance")


def assemble(cache, check):
    x = panel()
    inputs = fingerprint()
    records = []
    diagnostics = []
    baseline = []
    for i, (k, size, name, seed) in enumerate(task(x)):
        record = json.loads((cache / f"fit-{i}.json").read_text())
        if record["inputs"] != inputs or record["position"] != i:
            raise ValueError("Stale fit")
        records.append(pd.DataFrame(record["pred"]).assign(fold=k, size=size))
        diagnostics.append(pd.DataFrame(record["checks"]).assign(fold=k, size=size))
        if name == PRIMARY and seed == SEEDS[0]:
            a, q = split(x, k, size)
            baseline.append(simple(a, q).assign(fold=k, size=size))
    fits = pd.concat(records, ignore_index=True)
    diag = pd.concat(diagnostics, ignore_index=True)
    check_fits(x, fits, diag)
    for name, obj in [
        ("models", fits),
        ("moments", diag),
        ("simple", pd.concat(baseline, ignore_index=True)),
    ]:
        publish(OUT / (name + ".csv"), obj, check)
    publish(
        OUT / "lock.json",
        {
            "inputs": inputs,
            "outputs": {
                k: stamp(OUT / (k + ".csv")) for k in ("simple", "models", "moments")
            },
        },
        check,
    )


def locked():
    r = json.loads((OUT / "lock.json").read_text())
    if r != {
        "inputs": fingerprint(),
        "outputs": {
            k: stamp(OUT / (k + ".csv")) for k in ("simple", "models", "moments")
        },
    }:
        raise ValueError("Changed data or predictions")
    x = panel()
    models, diag, s = [
        read(OUT / (k + ".csv")).astype({"fold": str})
        for k in ("models", "moments", "simple")
    ]
    check_fits(x, models, diag)
    both = []
    for f in folds(x):
        for size in ("full", "half"):
            a, q = split(x, f, size)
            both.append(simple(a, q).assign(fold=f, size=size))
    pd.testing.assert_frame_equal(
        s, pd.concat(both, ignore_index=True), check_dtype=False, rtol=1e-13, atol=1e-14
    )
    return x, models, diag, s


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--index", type=int, nargs="+")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.index is not None:
        if (
            not args.cache
            or not args.wheel
            or args.check
            or not set(args.index) <= set(range(len(list(task(panel())))))
        ):
            cli.error("Valid training index, cache and wheel required")
        release.audit(args.wheel)
        for i in args.index:
            runner(args.cache, i)
    elif args.cache:
        assemble(args.cache, args.check)
    elif args.check:
        locked()
    else:
        cli.error("Supply the cache or --check")
