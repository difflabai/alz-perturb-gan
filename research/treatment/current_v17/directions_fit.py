"""Learn four independent changes in training scores before proposing new weights."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import active_release as active
import iteration_fit as fit
from iteration_scope import local_imports, require_local

with local_imports():
    import ridge_train
    from three_base import HERE, D, save, stamp

it = fit.it
require_local(fit, it, ridge_train, active)
P = HERE / "directions"
PG = "Four directions"
GAUSS = "Gaussian directions"
RESAMPLE = "Local directions"
INIT = "Untrained directions"
METHODS = (PG, GAUSS, RESAMPLE, INIT)
N = 24
DIM = 4
FIRST = "First four-direction round"
CONTROL = "Shuffled directions"


def axes(w, x):
    """Whiten candidate differences in score space. Never use the query matrix."""
    if (
        w.shape != (N, 16)
        or x.shape[1] != 16
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Expected 24 mixtures of 16 training scores")
    center = w.mean(0)
    delta = w - center
    scores = delta @ (x - x.mean(0)).T
    u, s, _ = np.linalg.svd(scores, full_matrices=False)
    rank = int((s > s[0] * 1e-10).sum())
    if rank < DIM:
        return None, rank, 0.0
    u = u[:, :DIM].copy()
    u *= np.sign(u[np.abs(u).argmax(axis=0), np.arange(DIM)])
    scale = np.abs(u).max()
    a = u / scale
    decode = scale * (u.T @ delta)
    fraction = float((s[:DIM] @ s[:DIM]) / (s @ s))
    if not 0 < fraction <= 1 + 1e-12 or not np.isfinite(a).all():
        raise ValueError("Invalid representation")
    return (a, decode, center), rank, fraction


def restore(raw, system, keep):
    _, decode, center = system
    if raw.shape != (N, DIM) or not np.isfinite(raw).all():
        raise ValueError("Invalid draws")
    u = it.mix.project(raw @ decode + center, keep)
    if u.min() < 0 or not np.isfinite(u).all():
        raise ValueError("Invalid projection")
    return u


def network(seed):
    from torch import nn

    pg = it.first.w.pg
    cfg = active.configuration()
    settings = cfg["variants"]["primary"].copy()
    sigma = settings.pop("prior_sigma")
    recipe = pg.get_recipe("unified_v21", **cfg["settings"], **settings)
    if (recipe.z_dim, recipe.batch_size, recipe.lr) != (16, 64, 0.014):
        raise ValueError("Wrong settings")

    def net(n, m):
        return nn.Sequential(nn.Linear(n, 64), nn.LeakyReLU(0.2), nn.Linear(64, m))

    return pg.network(
        seed, nn.Sequential(net(16, DIM), nn.Identity()), net(DIM, 1), (recipe, sigma)
    )


def key_data(a, seed, trained):
    return {"seed": seed, "example_hash": it.mix.digest(a), "trained": trained}


def generate(a, seed, trained):
    import particlegan._unified_v21 as module
    import torch

    pg = it.first.w.pg
    if a.shape != (N, DIM) or not np.isfinite(a).all() or np.abs(a).max() > 1:
        raise ValueError("Bad examples")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x = torch.tensor(a, dtype=torch.float32)
    run = dict(
        **key_data(a, seed, trained), status="completed", steps=[], calls=0, pullbacks=0
    )
    steps = pg.STEPS if trained else (0,)
    if pg.STEPS != (0, 300, 750, 1200):
        raise ValueError("Different update budget")
    original = module.should_use_unified_v21_pullback

    def count(*args, **kwargs):
        flag = original(*args, **kwargs)
        run["calls"] += 1
        run["pullbacks"] += int(flag)
        return flag

    with (
        torch.random.fork_rng(devices=[]),
        patch.object(module, "should_use_unified_v21_pullback", count),
    ):
        torch.random.default_generator.manual_seed(seed)
        tr = network(seed)
        rng = pg.stream(seed + 11)
        for i in range(steps[-1] + 1):
            if i:
                ix = torch.randint(len(a), (tr.recipe.batch_size,), generator=rng)
                try:
                    tr.step(x.index_select(0, ix))
                except torch.linalg.LinAlgError:
                    run.update(status="LinAlgError", failed_at=i)
                    break
            if i in steps:
                if tr.completed_steps != i:
                    raise ValueError("Update count")
                with torch.no_grad():
                    raw = (
                        tr.sample(N, generator=pg.stream(seed + 12))
                        .numpy()
                        .astype(float)
                    )
                if raw.shape != (N, DIM):
                    raise ValueError("Output dimension")
                if not np.isfinite(raw).all():
                    run.update(status="nonfinite", failed_at=i)
                    break
                run["steps"].append({"step": i, "raw": raw.tolist()})
    return run


def validate(r, a, seed, trained):
    if any(r[k] != v for k, v in key_data(a, seed, trained).items()):
        raise ValueError("Wrong fitting data")
    if not 0 <= r["pullbacks"] <= r["calls"] <= 1200:
        raise ValueError("Invalid routing")
    steps = [0, 300, 750, 1200] if trained else [0]
    if r["status"] != "completed":
        stop = r["failed_at"]
        if (
            r["status"] not in ("LinAlgError", "nonfinite")
            or not 0 <= stop <= steps[-1]
        ):
            raise ValueError("Unexpected failure")
        steps = [s for s in steps if s < stop]
    elif r["calls"] != steps[-1]:
        raise ValueError("Updates missing")
    if [s["step"] for s in r["steps"]] != steps:
        raise ValueError("Checkpoints missing")
    for s in r["steps"]:
        v = np.asarray(s["raw"])
        if v.shape != (N, DIM) or not np.isfinite(v).all():
            raise ValueError("Invalid proposals")
    return None if r["status"] != "completed" else np.asarray(r["steps"][-1]["raw"])


def simple(name, a, seed):
    rng = np.random.default_rng(seed)
    if name == GAUSS:
        return a.mean(0) + rng.standard_normal((N, N)) @ (a - a.mean(0)) / np.sqrt(
            N - 1
        )
    if name == RESAMPLE:
        return a[rng.integers(0, N, N)] + rng.standard_normal((N, DIM)) * a.std(
            0, ddof=1
        )
    raise ValueError("Unknown control")


def optimize(x, g, fam, y, method, run):
    if (
        method not in METHODS
        or x.shape != (len(y), 16)
        or not np.array_equal(np.unique(y), [0, 1])
        or len(g) != len(y)
        or len(fam) != len(y)
    ):
        raise ValueError("Inconsistent training data")
    ab = it.m.pairs(g, fam, y)
    if not len(ab[0]) or it.m.SEEDS != (22, 251):
        raise ValueError("Check labels or seeds")

    def score(u):
        return it.search.quality(x @ u.T, g, ab, y, False)

    start, keep = it.mix.starts(it.FEATURES, it.search.GROUPS, [])
    w, quality, _ = it.retain(start, score(start))
    if start.shape != (64, 16):
        raise ValueError("Different starts")
    winners = [[], [], [], []]
    trace = []
    generated = []
    for seed in it.m.SEEDS:
        pool, values = w, quality
        for i in range(4):
            key = seed + 10000 * i
            system, rank, capture = axes(pool, x)
            best = float(values[0])
            r = {
                "method": method,
                "seed": seed,
                "round": i + 1,
                "fit_seed": key,
                "rank": rank,
                "captured": capture,
                "before": best,
                "calls": 0,
                "pullbacks": 0,
                "status": "completed",
            }
            u = None
            if system is None:
                r.update(status="rank")
            else:
                a = system[0]
                if method in [PG, INIT]:
                    trained = method == PG
                    entry = run(a, key, trained)
                    raw = validate(entry, a, key, trained)
                    r.update(
                        {
                            k: entry[k]
                            for k in ["status", "calls", "pullbacks", "example_hash"]
                        }
                    )
                else:
                    raw = simple(method, a, key)
                if raw is not None:
                    u = restore(raw, system, keep)
            if u is not None:
                generated.append(u)
                trial = score(u)
                pool, values, ids = it.retain(
                    np.vstack([pool, u]), np.r_[values, trial]
                )
                r.update(
                    draws=len(u),
                    kept=int((ids >= N).sum()),
                    proposal=float(trial.max()),
                )
            else:
                r.update(draws=0, kept=0)
            r.update(
                distinct=len(np.unique(pool, axis=0)),
                after=float(values[0]),
                improved=values[0] > best,
            )
            trace.append(r)
            winners[i].append(pool[0].copy())
    result = {method: np.mean(winners[-1], axis=0)}
    if method == PG:
        for k, b in enumerate(winners[:-1], 1):
            result[FIRST if k == 1 else PG + " round " + str(k)] = np.mean(b, axis=0)
        for seed, row in zip(it.m.SEEDS, winners[-1], strict=True):
            result[PG + " " + str(seed)] = row
    return (
        result,
        pd.DataFrame(trace),
        np.vstack(generated) if generated else np.empty((0, 16)),
    )


def file(job, method):
    return ("trained-" if method == PG else "init-") + fit.file(*job).name


def replay(folder, job, inputs, method, refit=False, check=True):
    if method not in [PG, INIT]:
        return optimize(*inputs, method, None)
    dest = folder / file(job, method)
    pending = {} if refit else it.read(dest)["fits"].copy()
    entries = {}

    def one(a, seed, trained):
        key = str(seed)
        r = generate(a, seed, trained) if refit else pending.pop(key)
        entries[key] = r
        if refit:
            print(job, seed, r["status"], r["calls"], r["pullbacks"], flush=True)
        return r

    result = optimize(*inputs, method, one)
    if pending:
        raise ValueError("Extra fits")
    save(
        dest,
        {
            "study": D,
            "job": job,
            "method": method,
            "release": active.RELEASE,
            "wheel": active.WHEEL_SHA256,
            "plan": stamp(HERE / "DIRECTIONS_PLAN.md"),
            "inputs": stamp(fit.data.P / "inputs.json"),
            "fits": entries,
        },
        check or not refit,
    )
    return result


def main(args):
    active.audit(args.wheel)
    src = fit.data.frozen()
    for job, inputs, _, _ in ridge_train.study_inputs(fit, src):
        k, f, sh = job
        if (
            k != args.fold
            or (args.only_full and (sh or f != 1))
            or (args.skip_full and not sh and f == 1)
        ):
            continue
        for method in [PG, INIT]:
            replay(args.dest.resolve(), job, inputs, method, True, args.check)
        print("Verified", job, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wheel", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("fold", type=int, choices=range(4))
    g = cli.add_mutually_exclusive_group()
    g.add_argument("--only-full", action="store_true")
    g.add_argument("--skip-full", action="store_true")
    cli.add_argument("--check", action="store_true")
    main(cli.parse_args())
