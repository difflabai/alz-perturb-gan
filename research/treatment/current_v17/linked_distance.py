"""Test direct distances and training-only smoothing separately."""

import argparse
import json
from inspect import unwrap
from pathlib import Path
from types import FunctionType

import numpy as np
import pandas as pd
import torch
from particlegan._unified_v17.atomic import compute_discrete_atomic_gate
from particlegan._unified_v17.loss import (
    UnifiedV17CouplingLoss,
    project_transport_features,
)
from particlegan._unified_v17.prior import UnifiedV17PriorRegularizer

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_repair as r
    from linked_repair import GROUP, HERE, OUT, SEEDS, TIMES, a, publish, read, stamp
require_local(a, r)
ARMS = ("direct", "smooth", "unpaired")
SCALE = 0.1
NTRACE = 100
FILES = ("dist_models", "dist_moments", "dist_batches")


def fingerprint():
    return {
        "original": r.fingerprint(),
        "implementation": stamp(HERE / "linked_distance.py"),
        "plan": stamp(HERE / "LINKED_DISTANCES.md"),
    }


@torch.no_grad()
def differences(y, max_spatial=8, *, direct=True):
    if y.shape != (64, 2) or not torch.isfinite(y).all():
        raise ValueError("Fixed two-axis design only")
    z = project_transport_features(y.detach(), max_spatial=max_spatial).float()
    if z.shape != y.shape:
        raise ValueError("Projection changed")
    scale = z.abs().amax().clamp_min(1.0)
    u = z / scale
    kwargs = {"compute_mode": "donot_use_mm_for_euclid_dist"} if direct else {}
    d = torch.cdist(u, u, p=2.0, **kwargs)
    d.fill_diagonal_(0.0)
    return u, scale, d


@torch.no_grad()
def horizon(
    y_real, nn_quantile=0.25, *, akt_horizon=True, akt_mode="weibull", max_spatial=8
):
    # Same expression for n=64 and dimension 2, where the exponent is zero.
    u, scale, d = differences(y_real, max_spatial)
    far = d.amax()
    limit = 1e-5 * far
    pos = torch.where(d > limit, d, torch.inf).amin()
    d.fill_diagonal_(torch.inf)
    near = torch.quantile(d.amin(1), nn_quantile)
    tied = torch.where(torch.isfinite(pos), 0.15 * pos, 0.05 * far)
    nonzero = scale * torch.where(near <= limit, tied, near) + 1e-6
    one = 0.05 * torch.clamp_min(scale * u.square().mean().sqrt(), 1.0) + 1e-6
    return torch.where(far == 0, one, nonzero)


class Distance:
    """A private torch view for just the bound prototype update."""

    def __init__(self):
        self.calls = 0

    def __getattr__(self, key):
        return getattr(torch, key)

    def cdist(self, x, y, p=2.0):
        if p != 2 or x.ndim != 2 or y.ndim != 2 or x.shape[1] != 2 or y.shape[1] != 2:
            raise ValueError("Unexpected distance")
        self.calls += 1
        return torch.cdist(x, y, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")


def direct_update():
    method = unwrap(UnifiedV17PriorRegularizer.update_quantizer)
    view = Distance()
    private = FunctionType(
        method.__code__,
        dict(method.__globals__, torch=view),
        method.__name__,
        method.__defaults__,
        method.__closure__,
    )
    return torch.no_grad()(private), view


def initial(y):
    first = UnifiedV17PriorRegularizer()
    second = UnifiedV17PriorRegularizer()
    exact, counter = direct_update()
    first.update_quantizer(y)
    exact(second, y)
    c = first.proto_c
    if len(c) != 48 or not torch.equal(c, second.proto_c) or counter.calls != 1:
        raise ValueError("Different centers")
    d = torch.cdist(c, c)
    ref = torch.cdist(c, c, compute_mode="donot_use_mm_for_euclid_dist")
    bad = int(((d > 0) & ref.eq(0)).triu(1).sum().item())
    return {
        "first_var": first.proto_var[0].item(),
        "direct_var": second.proto_var[0].item(),
        "unique_first": len(torch.unique(c, dim=0)),
        "positive_ties": bad,
    }


def bind(trainer, arm):
    prior = trainer.prior_regularizer
    coupling = trainer.loss.t1c
    if (
        not isinstance(prior, UnifiedV17PriorRegularizer)
        or not isinstance(coupling, UnifiedV17CouplingLoss)
        or coupling.nn_quantile != 0.25
    ):
        raise ValueError("Unexpected trainer")
    update, view = direct_update()
    stock = prior.update_quantizer
    ell = coupling._batch_ell_quantile_tensor
    calls = {"prior": 0, "scale": 0, "var": None}

    def trace(y):
        calls["prior"] += 1
        if arm == "direct":
            update(prior, y)
        else:
            stock(y)
        if calls["prior"] == 1:
            calls["var"] = prior.proto_var[0].item()

    def scale(*args, **kwargs):
        calls["scale"] += 1
        return ell(*args, **kwargs)

    coupling._batch_ell_quantile_tensor = scale
    prior.update_quantizer = trace
    return calls, view


def train_batches(z, w, arm, seed):
    if arm not in ARMS:
        raise ValueError("Unknown transformation")
    stream = a.batches(z, w, "broken" if arm == "unpaired" else a.PRIMARY, seed)
    noise = np.random.default_rng(17401 + seed)
    for x in stream:
        if arm != "direct":
            x = torch.from_numpy(
                (
                    (x.numpy().astype(float) + SCALE * noise.standard_normal(x.shape))
                    / np.sqrt(1 + SCALE**2)
                ).astype(np.float32)
            )
        yield x


def inspect(y):
    _, _, d = differences(y)
    _, _, approx = differences(y, direct=False)
    dup = d.eq(0) & ~torch.eye(64, dtype=torch.bool)
    spurious = (approx > approx.amax() * 1e-5) & dup
    original = UnifiedV17CouplingLoss._batch_ell_quantile_tensor(y).item()
    return {
        "unique": len(torch.unique(y, dim=0)),
        "repeats": dup.any(dim=1).sum().item(),
        "affected": spurious.any().item(),
        "pairs": int(spurious.triu(1).sum().item()),
        "distance": original,
        "direct": horizon(y).item(),
        "discrete": float(compute_discrete_atomic_gate(y)) > 0.5,
    }


def check_batches(train, arm, seed):
    z, _, _, w = a.standardize(train)
    seq = train_batches(z, w, arm, seed)
    first = next(seq)
    t = pd.DataFrame([inspect(first), *[inspect(next(seq)) for _ in range(NTRACE - 1)]])
    return {
        **initial(first),
        "batches": len(t),
        "unique": t.unique.mean(),
        "repeated_rows": t.repeats.mean(),
        "affected": int(t.affected.sum()),
        "false_pairs": int(t.pairs.sum()),
        "stock": t.distance.mean(),
        "stable": t.direct.mean(),
        "flagged": int(t.discrete.sum()),
    }


def fit(train, arm, seed):
    z, mu, sd, w = a.standardize(train)
    base = r.slices(*r.geometry(z, w, arm == "unpaired"))
    stream = train_batches(z, w, arm, seed)
    draws = {}
    diag = []
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = a.model(seed, a.PRIMARY)
        calls, meter = bind(net, arm)
        for i in range(1, max(TIMES) + 1):
            net.step(next(stream))
            if i not in TIMES:
                continue
            g = a.draw(net, seed)
            draws[i] = g
            if arm == "direct" and meter.calls == 0:
                raise ValueError("Override unused")
            diag.append(
                {
                    "step": i,
                    "draw_sha256": a.digest(g.tobytes()),
                    "draw_rho": np.corrcoef(g.T)[0, 1],
                    "draw_sd_x": g[:, 0].std(),
                    "draw_sd_y": g[:, 1].std(),
                    "distance": np.abs(r.slices(g) - base).mean(),
                    "prior_calls": calls["prior"],
                    "scale_calls": calls["scale"],
                    "init_var": calls["var"],
                    "local_calls": meter.calls,
                    "rho": w @ (z[:, 0] * z[:, 1]),
                    "drugs": train.key.nunique(),
                    "trials": len(train),
                }
            )
        if net.completed_steps != max(TIMES):
            raise ValueError("Early stop")
    t = pd.DataFrame(diag)
    best = r.choice(t.set_index("step").distance.to_dict())
    return mu, sd, draws, t.assign(selected=t.step.eq(best))


def tasks(x):
    for arm in ARMS:
        for k in a.folds(x):
            for seed in SEEDS:
                yield "full", k, arm, seed


def train_one(cache, index):
    x = a.panel()
    _, k, arm, seed = job = list(tasks(x))[index]
    train, q = a.split(x, k, "full")
    mu, sd, draws, d = fit(train, arm, seed)
    f = r.predict(q, mu, sd, draws)
    b = check_batches(train, arm, seed)
    expected = b["direct_var" if arm == "direct" else "first_var"]
    if not d.init_var.eq(expected).all():
        raise ValueError("Initial variance changed")
    publish(
        cache / f"dist-{index}.json",
        {
            "job": list(job),
            "inputs": fingerprint(),
            "pred": f.to_dict("records"),
            "diag": d.to_dict("records"),
            "batches": [b],
        },
        False,
    )
    print(index, job, "done", flush=True)


def verify(f, d, b, replay=False):
    x = a.panel()
    expected = set(tasks(x))
    for frame in (f, d, b):
        if (
            set(frame[GROUP].itertuples(index=False, name=None)) != expected
            or not np.isfinite(frame.select_dtypes("number").to_numpy()).all()
        ):
            raise ValueError("Missing run or invalid value")
    if not f.support.between(1 - 1e-7, a.N + 1e-7).all() or len(b) != len(expected):
        raise ValueError("Invalid sample count")
    if (
        not ((d.method == "direct") == d.local_calls.gt(0)).all()
        or not b.batches.eq(NTRACE).all()
    ):
        raise ValueError("Missing diagnostics")
    if not d.prior_calls.eq(d.step).all() or not d.scale_calls.eq(0).all():
        raise ValueError("Unexpected route")
    for size, k, arm, seed in expected:
        train, q = a.split(x, k, size)
        j = r.subset(d, size, k, arm, seed).set_index("step", verify_integrity=True)
        selected = r.choice(j.distance.to_dict())
        if (
            list(j[j.selected].index) != [selected]
            or not j.drugs.eq(train.key.nunique()).all()
            or not j.trials.eq(len(train)).all()
        ):
            raise ValueError("Selection changed")
        m = r.subset(f, size, k, arm, seed).pivot(
            index="trial", columns="step", values="pred"
        )
        if (
            set(m.index) != set(q.trial)
            or set(m.columns) != set(TIMES)
            or m.isna().any().any()
        ):
            raise ValueError("Trial omitted")
        if replay:
            rec = check_batches(train, arm, seed)
            for key, value in rec.items():
                if not np.isclose(
                    r.subset(b, size, k, arm, seed)[key].item(),
                    value,
                    rtol=1e-12,
                    atol=1e-15,
                ):
                    raise ValueError("Changed numerical environment or data")
    return x


def receipt():
    return {
        "inputs": fingerprint(),
        "outputs": {k: stamp(OUT / (k + ".csv")) for k in FILES},
    }


def frozen(replay=False):
    if json.loads((OUT / "dist.json").read_text()) != receipt():
        raise ValueError("Changed model")
    f, d, b = [read(OUT / (k + ".csv")).astype({"fold": str}) for k in FILES]
    return verify(f, d, b, replay), f, d, b


def assemble(cache, check):
    results = {k: [] for k in FILES}
    inputs = fingerprint()
    for i, job in enumerate(tasks(a.panel())):
        data = json.loads((cache / f"dist-{i}.json").read_text())
        if data["job"] != list(job) or data["inputs"] != inputs:
            raise ValueError("Changed fit")
        for name, key in zip(FILES, ["pred", "diag", "batches"], strict=True):
            results[name].append(
                pd.DataFrame(data[key]).assign(**dict(zip(GROUP, job, strict=True)))
            )
    tables = {k: pd.concat(v, ignore_index=True) for k, v in results.items()}
    verify(*tables.values())
    for k, t in tables.items():
        publish(OUT / (k + ".csv"), t, check)
    publish(OUT / "dist.json", receipt(), check)
    frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--index", type=int, nargs="+")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    if args.index:
        if (
            not args.cache
            or not args.wheel
            or args.check
            or args.replay
            or not set(args.index) <= set(range(len(list(tasks(a.panel())))))
        ):
            cli.error("Valid training jobs, wheel and cache required")
        a.release.audit(args.wheel)
        for i in args.index:
            train_one(args.cache, i)
    elif args.cache and not args.replay:
        assemble(args.cache, args.check)
    elif args.check:
        frozen(args.replay)
    else:
        cli.error("Supply cache or --check")
