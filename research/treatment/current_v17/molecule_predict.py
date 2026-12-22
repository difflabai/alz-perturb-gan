"""Forecast held-out families from saved ParticleGAN draws and measured comparisons."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import molecule_fit as f
require_local(f)
a, m, s, D, P = f.a, f.m, f.s, f.D, f.P
LOCK = P / "predictions.json"
MODEL = P / "models"
FILES = ("runs", "training", "baseline", "individual", "forecasts", "covariance")
SIMPLE = (
    "zero",
    "origin",
    "nearby",
    *(kind + "_" + name for name in m.INPUTS for kind in ("line", "local")),
    *(("identity",) if D == "alz" else ()),
)


def summarize(z, w):
    mu = w @ z
    cov = ((z - mu) * w[:, None]).T @ (z - mu)
    result = {}
    for i, key in enumerate(
        ("clinical", "molecule", "outcome") if len(mu) == 3 else ("clinical", "outcome")
    ):
        result[key + "_mean"] = float(mu[i])
        result[key + "_sd"] = math.sqrt(float(cov[i, i]))
    if len(mu) == 2:
        result.update(molecule_mean="", molecule_sd="")
    return {k: result[k] for k in sorted(result)} | {
        "xy": cov[0, -1],
        "xm": cov[0, 1] if len(mu) == 3 else "",
        "my": cov[1, 2] if len(mu) == 3 else "",
    }


def nearby(q, z, w):
    log = np.log(w)[None, :] - 2 * np.square(q[:, None, :] - z[None, :, :-1]).sum(
        axis=-1
    )
    p = np.exp(log - log.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return p @ z[:, -1], 1 / np.square(p).sum(axis=1)


def estimate(data, generated=None, drugs=None):
    q = data["query"]
    if generated is None:
        z, w = data["z"], data["w"]
    else:
        z, w = generated, np.full(len(generated), 1 / len(generated))
    if (
        z.ndim != 2
        or q.ndim != 2
        or len(data["sd"]) != z.shape[1]
        or z.shape[1] not in (2, 3)
        or q.shape[1] + 1 != z.shape[1]
        or not np.isfinite(z).all()
        or not np.isfinite(q).all()
        or w.shape != (len(z),)
        or not np.all(w > 0)
        or not math.isclose(w.sum(), 1)
    ):
        raise ValueError("Check comparison inputs")
    pos, e = nearby(q, z, w)
    neg, h = nearby(-q, z, w)
    A = z[:, :-1]
    outside = np.abs(q) > np.abs(data["z"][:, :-1]).max(axis=0)
    if generated is None:
        # Through zero on reflected observations. Penalize only the molecular slope.
        if not drugs or drugs < 3:
            raise ValueError("Need number of drugs")
        L = (A.T * w) @ A
        if A.shape[1] == 2:
            L[1, 1] += 2 / drugs
        slopes = np.linalg.solve(L, (A.T * w) @ z[:, -1])
    else:
        # Subtracting the two fitted values removes the intercept.
        slopes = np.linalg.lstsq(
            np.column_stack([np.ones(len(A)), A]), z[:, -1], rcond=None
        )[0][1:]
    y = data["sd"][-1]
    v = pd.DataFrame(
        {
            "pred": (pos - neg) * y / 2,
            "line": (q @ slopes) * y,
            "forward": pos * y,
            "reverse": neg * y,
            "support": np.minimum(e, h),
            "outside": outside.any(axis=1),
            "x_outside": outside[:, 0],
            "score_outside": outside[:, 1] if q.shape[1] == 2 else False,
        }
    )
    if not np.isfinite(v.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite forecast")
    return v


def baseline(df):
    for half in (False, True):
        for fold in range(m.K):
            train, held = m.split(df, fold, half)
            out = held[m.ID].reset_index(drop=True).assign(half=half, zero=0.0)
            for col in (None, *m.INPUTS):
                data = f.encode(train, held, col)
                stats = estimate(data, drugs=train.key.nunique())
                if col is None:
                    out["origin"] = stats.line
                    out["nearby"] = stats.pred
                    if D == "alz":
                        out["identity"] = held.x.to_numpy()
                else:
                    out["line_" + col] = stats.line
                    out["local_" + col] = stats.pred
            if set(out) != set(m.ID + ["half", *SIMPLE]):
                raise ValueError("Missing control")
            yield from out[[*m.ID, "half", *SIMPLE]].to_dict("records")


def receipt(root, train, arm, fold, seed, data):
    info = json.loads((root / f.tag(arm, fold, seed)).read_bytes())
    check = f.metadata(train, arm, fold, seed, data)
    check.update(status="ok", records=info["records"])
    limit = info.get("failed_at", f.STEPS[-1] + 1)
    if type(limit) is not int or not 0 <= limit <= f.STEPS[-1] + 1:
        raise ValueError("Wrong stop")
    if limit <= f.STEPS[-1]:
        if info["status"] not in ("FloatingPointError", "_LinAlgError", "LinAlgError"):
            raise ValueError("Unknown failure")
        check.update(status=info["status"], failed_at=limit)
    if check != info or [r["step"] for r in info["records"]] != [
        i for i in f.STEPS if i < limit
    ]:
        raise ValueError("Model receipt mismatch")
    for r in info["records"]:
        if (
            set(r) != {"step", "params", "draws"}
            or s.digest(root / f.tag(arm, fold, seed, r["step"])) != r["params"]
        ):
            raise ValueError("Changed archive")
    return info


def replay(root, arm, fold, seed, r, dim):
    with torch.random.fork_rng(devices=[]):
        model = f.model(seed, dim)
        with np.load(
            root / f.tag(arm, fold, seed, r["step"]), allow_pickle=False
        ) as file:
            keys = set()
            for name, block in (("G", model.G), ("prior", model.prior)):
                values = {}
                for key, initial in block.state_dict().items():
                    label = name + "." + key
                    keys.add(label)
                    values[key] = (
                        torch.from_numpy(file[label])
                        if torch.is_tensor(initial)
                        else json.loads(str(file[label]))
                    )
                block.load_state_dict(values, strict=True)
            if keys != set(file.files):
                raise ValueError("Archive layers changed")
        z = f.sample(model, seed, dim)
    if s.sha(z.tobytes()) != r["draws"]:
        raise ValueError("Changed inference")
    return z


def combine(g):
    keys = [*m.ID, "arm", "step"]
    if g.duplicated(keys + ["seed"]).any() or set(g.seed) - set(a.SEEDS):
        raise ValueError("Unexpected seed")
    groups = g.groupby(keys, sort=False, dropna=False)
    out = groups.agg(
        seeds=("seed", "size"),
        pred=("pred", "mean"),
        line=("line", "mean"),
        support=("support", "min"),
        outside=("outside", "max"),
        x_outside=("x_outside", "max"),
        score_outside=("score_outside", "max"),
    ).reset_index()
    # If one seed failed, keep the other in the individual table only.
    return out[out.seeds == len(a.SEEDS)].copy()


def one(df, root, arm, fold, seed):
    train, held, data = f.inputs(df, arm, fold)
    info = receipt(root, train, arm, fold, seed, data)
    params = {"arm": arm, "fold": fold, "seed": seed}
    run = dict(
        **params,
        drugs=train.key.nunique(),
        trials=len(train),
        queries=len(held),
        dim=len(data["sd"]),
        status=info["status"],
        failed_at=info.get("failed_at", ""),
        saved=len(info["records"]),
    )
    stats = []
    guesses = []
    for record in info["records"]:
        draw = replay(root, arm, fold, seed, record, run["dim"])
        v = estimate(data, draw)
        g = (
            held[m.ID]
            .reset_index(drop=True)
            .assign(arm=arm, seed=seed, step=record["step"])
        )
        guesses.extend(pd.concat([g, v], axis=1).to_dict("records"))
        w = np.full(len(draw), 1 / len(draw))
        stats.append(dict(**params, step=record["step"], **summarize(draw, w)))
    truth = dict(
        arm=arm, fold=fold, seed="", step="training", **summarize(data["z"], data["w"])
    )
    roster = [
        {"arm": arm, "fold": fold, "key": k, "trial": t, "weight": float(2 * w)}
        for k, t, w in zip(train.key, train.trial, data["w"][: len(train)], strict=True)
    ]
    return info, run, guesses, stats, truth, roster


def generate(df, root, check):
    out = {key: [] for key in FILES}
    out["baseline"] = list(baseline(df))
    for arm, fold, seed in f.JOBS:
        info, run, guesses, stats, truth, roster = one(df, root, arm, fold, seed)
        if seed == a.SEEDS[0]:
            out["training"].extend(roster)
            out["covariance"].append(truth)
        out["runs"].append(run)
        out["individual"].extend(guesses)
        out["covariance"].extend(stats)
        s.store_json(MODEL / f.tag(arm, fold, seed), info, check)
        if root.resolve() != MODEL.resolve():
            for r in info["records"]:
                name = f.tag(arm, fold, seed, r["step"])
                s.write(MODEL / name, (root / name).read_bytes(), check)
    out["forecasts"] = combine(pd.DataFrame(out["individual"])).to_dict("records")
    for stem in FILES:
        s.save(P / (stem + ".csv"), out[stem], check)
    return out


def proof(df):
    manifest = {}
    files = set()
    for arm, fold, seed in f.JOBS:
        train, _, data = f.inputs(df, arm, fold)
        info = receipt(MODEL, train, arm, fold, seed, data)
        name = f.tag(arm, fold, seed)
        manifest[name] = s.digest(MODEL / name)
        files.add(name)
        files.update(f.tag(arm, fold, seed, r["step"]) for r in info["records"])
    if {p.name for p in MODEL.iterdir()} != files:
        raise ValueError("Model count mismatch")
    return {
        "disease": D,
        "input": s.digest(m.LOCK),
        "code": s.digest(Path(__file__)),
        "runs": manifest,
        "predictions": {k: s.digest(P / (k + ".csv")) for k in FILES},
    }


def locked():
    df = m.freeze(True, False)
    s.store_json(LOCK, proof(df), True)
    return df, {k: a.read(P / (k + ".csv")) for k in FILES}


def freeze(root, check):
    if not check and root.resolve().is_relative_to(f.HERE.parents[2]):
        raise ValueError("Expected separate runs")
    x = m.freeze(True, False)
    out = generate(x, root, check)
    s.store_json(LOCK, proof(x), check)
    print(D, {key: len(v) for key, v in out.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", required=True, type=Path)
    cli.add_argument("--root", type=Path)
    opts = cli.add_mutually_exclusive_group()
    opts.add_argument("--write", action="store_true")
    opts.add_argument("--inspect", nargs="+", type=int)
    args = cli.parse_args()
    f.setup()
    a.release.audit(args.wheel)
    if (args.write or args.inspect) and not args.root:
        cli.error("Supply external runs")
    if args.inspect:
        x = m.freeze(True, False)
        print("baseline", len(list(baseline(x))))
        for index in args.inspect:
            if not 0 <= index < len(f.JOBS):
                cli.error("Missing run")
            _, run, rows, _, _, _ = one(x, args.root, *f.JOBS[index])
            print(run, len(rows), flush=True)
    else:
        freeze(args.root or MODEL, not args.write)
