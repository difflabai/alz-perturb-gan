"""Isolate the one-time distance calculation for both released recipes."""

import argparse
import json
from inspect import unwrap
from pathlib import Path
from types import FunctionType

import numpy as np
import pandas as pd
import torch
from particlegan._unified_v17 import prior as v17
from particlegan._unified_v21 import prior as v21

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_repair as r
    from linked_repair import GROUP, HERE, OUT, SEEDS, a, publish, read, stamp
require_local(a, r)
SOURCES = {
    "v17": (
        v17,
        "d96e93c9b12450089b8dfb74da1646a2a8951dfd8ed8463c43ad86027017966b",
        "a0bae7658edd275e7c55914c6762f4d6ee454e6ca1abc7b5e33a623f2e9a02cb",
    ),
    "v21": (
        v21,
        "8094d97fb8dadeee90f37d13dc7556b2d45af1d9a1aaacd84b64b9884c6a2c6c",
        "106bd968ea668eda962f06fcc5a36511ab3d9b9f7602a4964027348187d79dba",
    ),
}
OLD = "                d_cc0 = torch.cdist(self.proto_c, self.proto_c)"
NEW = """                # A GEMM roundoff residue between exact duplicates can become
                # the median positive distance, or erase a real small gap.
                # Use coordinate differences once, on the bounded initial bank.
                d_cc0 = torch.cdist(
                    self.proto_c, self.proto_c, compute_mode="donot_use_mm_for_euclid_dist"
                )"""
CANDIDATE = "b477ee418254deb6a81eb4de93e2ef16e76175bc"
FILES = ("initial_models", "initial_moments")


def fingerprint():
    records = {}
    for k, (m, raw, new) in SOURCES.items():
        b = Path(m.__file__).read_bytes()
        if (
            a.digest(b) != raw
            or b.count(OLD.encode()) != 1
            or a.digest(b.replace(OLD.encode(), NEW.encode())) != new
        ):
            raise ValueError("Source patch identity changed")
        records[k] = {"original": raw, "corrected": new}
    return {
        "original": a.fingerprint(),
        "plan": stamp(HERE / "LINKED_INITIAL.md"),
        "implementation": stamp(HERE / "linked_initial.py"),
        "candidate": CANDIDATE,
        "sha256": records,
    }


class InitialOnly:
    """One call only. A local torch view leaves the wheel and global functions intact."""

    def __init__(self):
        self.n = 0

    def __getattr__(self, name):
        return getattr(torch, name)

    def cdist(self, x, y):
        if x is not y or x.shape != (48, 2) or self.n:
            raise ValueError("Unexpected call")
        self.n += 1
        return torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")


def reference(y, p):
    d = torch.linalg.vector_norm(p.double()[:, None] - p.double()[None], dim=-1)
    nn = d.fill_diagonal_(float("inf")).amin(1)
    pos = nn[nn > 1e-7 * nn.max().clamp_min(1e-30)]
    if len(pos):
        return 0.25 * pos.median().item() ** 2 / float(y.shape[1] + 2)
    return y.var(dim=0, unbiased=False).mean().clamp_min(1e-24).item() / len(p)


def bind(reg, recipe):
    f = unwrap(reg.update_quantizer)
    if f.__globals__["__name__"] != SOURCES[recipe][0].__name__:
        raise ValueError("Wrong code path")
    view = InitialOnly()
    private = FunctionType(
        f.__code__,
        dict(f.__globals__, torch=view),
        f.__name__,
        f.__defaults__,
        f.__closure__,
    )
    private.__kwdefaults__ = f.__kwdefaults__
    stock = reg.update_quantizer
    calls = {"updates": 0, "corrected": 0, "original": 0}

    @torch.no_grad()
    def wrapped(y, *args, **kwargs):
        calls["updates"] += 1
        if reg.quantizer_initialized:
            return stock(y, *args, **kwargs)
        base = type(reg)()
        base.update_quantizer(y, *args, **kwargs)
        calls["original"] += 1
        result = private(reg, y, *args, **kwargs)
        calls["corrected"] = view.n
        if view.n != 1 or not torch.equal(base.proto_c, reg.proto_c):
            raise ValueError("Different prototypes")
        calls["var"] = reg.proto_var[0].item()
        calls["oldvar"] = base.proto_var[0].item()
        calls["expected"] = reference(y, reg.proto_c)
        if not np.isclose(calls["var"], calls["expected"], rtol=2e-6, atol=1e-23):
            raise ValueError("Bad initial variance")
        return result

    reg.update_quantizer = wrapped
    return calls


def train(train_rows, q, arm, seed):
    z, mu, sd, w = a.standardize(train_rows)
    stream = a.batches(z, w, arm, seed)
    draws = {}
    diag = []
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = a.model(seed, arm)
        calls = bind(net.prior_regularizer, arm)
        for i in range(1, max(a.STEPS) + 1):
            net.step(next(stream))
            if i not in a.STEPS:
                continue
            g = a.draw(net, seed)
            draws[i] = g
            if calls["corrected"] != 1 or calls["original"] != 1:
                raise ValueError("Correction not reached")
            diag.append(
                dict(
                    **calls,
                    step=i,
                    draw_sha256=a.digest(g.tobytes()),
                    draw_rho=np.corrcoef(g.T)[0, 1],
                    draw_sd_x=g[:, 0].std(),
                    draw_sd_y=g[:, 1].std(),
                    rho=w @ (z[:, 0] * z[:, 1]),
                    drugs=train_rows.key.nunique(),
                    trials=len(train_rows),
                )
            )
        if net.completed_steps != max(a.STEPS):
            raise ValueError("Early stop")
    return r.predict(q, mu, sd, draws), pd.DataFrame(diag)


def tasks(x):
    for arm in SOURCES:
        for k in a.folds(x):
            for seed in SEEDS:
                yield "full", k, arm, seed


def train_one(cache, index):
    x = a.panel()
    _, k, arm, seed = job = list(tasks(x))[index]
    t, q = a.split(x, k, "full")
    f, d = train(t, q, arm, seed)
    publish(
        cache / f"init-{index}.json",
        {
            "job": list(job),
            "inputs": fingerprint(),
            "pred": f.to_dict("records"),
            "diag": d.to_dict("records"),
        },
        False,
    )
    print(index, job, "changed", d["var"].iloc[0] != d.oldvar.iloc[0], flush=True)


def verify(f, d):
    x, original, old, _ = a.locked()
    expected = set(tasks(x))
    for frame in (f, d):
        if (
            set(frame[GROUP].itertuples(index=False, name=None)) != expected
            or not np.isfinite(frame.select_dtypes("number").to_numpy()).all()
        ):
            raise ValueError("Missing run")
    if (
        not f.support.between(1 - 1e-7, a.N + 1e-7).all()
        or not d.corrected.eq(1).all()
        or not d.original.eq(1).all()
    ):
        raise ValueError("Invalid counters")
    np.testing.assert_allclose(d["var"], d.expected, rtol=2e-6, atol=1e-23)
    for size, k, arm, seed in expected:
        t, q = a.split(x, k, size)
        j = r.subset(d, size, k, arm, seed).set_index("step", verify_integrity=True)
        stock = r.subset(old, size, k, arm, seed).set_index(
            "step", verify_integrity=True
        )
        if (
            set(j.index) != set(a.STEPS)
            or not j.drugs.eq(t.key.nunique()).all()
            or not j.trials.eq(len(t)).all()
            or j["var"].nunique() != 1
            or j.oldvar.nunique() != 1
        ):
            raise ValueError("Training mismatch")
        p = r.subset(f, size, k, arm, seed).pivot(
            index="trial", columns="step", values="pred"
        )
        if (
            set(p.index) != set(q.trial)
            or set(p.columns) != set(a.STEPS)
            or p.isna().any().any()
        ):
            raise ValueError("Omitted trial")
        if (j["var"] == j.oldvar).all():
            if not j.draw_sha256.equals(stock.loc[j.index].draw_sha256):
                raise ValueError("Unchanged scale, changed trajectory")
            earlier = r.subset(original, size, k, arm, seed).pivot(
                index="trial", columns="step", values="pred"
            )
            pd.testing.assert_frame_equal(earlier, p, check_exact=True)
    return x


def receipt():
    return {
        "inputs": fingerprint(),
        "outputs": {k: stamp(OUT / (k + ".csv")) for k in FILES},
    }


def frozen():
    if json.loads((OUT / "initial.json").read_text()) != receipt():
        raise ValueError("Changed files")
    f, d = [read(OUT / (k + ".csv")).astype({"fold": str}) for k in FILES]
    return verify(f, d), f, d


def assemble(cache, check):
    results = {k: [] for k in FILES}
    inputs = fingerprint()
    for i, job in enumerate(tasks(a.panel())):
        data = json.loads((cache / f"init-{i}.json").read_text())
        if data["job"] != list(job) or data["inputs"] != inputs:
            raise ValueError("Changed fit")
        for name, key in zip(FILES, ["pred", "diag"], strict=True):
            results[name].append(
                pd.DataFrame(data[key]).assign(**dict(zip(GROUP, job, strict=True)))
            )
    tables = {k: pd.concat(v, ignore_index=True) for k, v in results.items()}
    verify(*tables.values())
    for k, t in tables.items():
        publish(OUT / (k + ".csv"), t, check)
    publish(OUT / "initial.json", receipt(), check)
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
            not args.cache
            or not args.wheel
            or args.check
            or not set(args.index) <= set(range(len(list(tasks(a.panel())))))
        ):
            cli.error("Valid training jobs, wheel and cache required")
        a.release.audit(args.wheel)
        for i in args.index:
            train_one(args.cache, i)
    elif args.cache:
        assemble(args.cache, args.check)
    elif args.check:
        frozen()
    else:
        cli.error("Supply cache or --check")
