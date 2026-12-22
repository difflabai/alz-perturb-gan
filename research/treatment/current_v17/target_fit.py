"""Train the released paired-data recipe with an optional target modifier."""

import argparse
from pathlib import Path

import numpy as np
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import molecule_fit as f
    import target_data as m
require_local(m, f)
a, s, HERE, P, K, D = m.a, m.s, m.HERE, m.P, m.K, m.D
ARMS = {
    "clinical": None,
    "target": "generated",
    "measured": "direct",
    "compressed": "projected",
    "rotated": "generated",
    "clinical_half": None,
    "target_half": "generated",
}
JOBS = [(arm, k, seed) for arm in ARMS for k in range(K) for seed in a.SEEDS]
FILES = [Path(__file__), m.LOCK, *[p for p in f.SOURCE if p != f.m.LOCK]]


def encode(train, held, column, rotate=False):
    if "y" in held or any(
        set(train[c]) & set(held[c]) for c in ("trial", "key", "family")
    ):
        raise ValueError("Held outcomes or overlapping identifiers")
    if column not in [None, *m.INPUTS, "structure_score"] or (
        rotate and column != "generated"
    ):
        raise ValueError("Unknown modifier")
    if train.key.nunique() < 3 or held.empty:
        raise ValueError("Too few parents or queries")
    x = train.x.to_numpy(float)
    q = held.x.to_numpy(float)
    block, query = [x], [q]
    count = 0
    center = None
    if column:
        for v in (train, held):
            if (
                v.groupby("key")[column].nunique(dropna=False).max() != 1
                or np.isinf(v[column].to_numpy(float)).any()
            ):
                raise ValueError("Invalid parent score")
            if column != "structure_score" and not v.covered.equals(v[column].notna()):
                raise ValueError("Coverage mismatch")
        parent = train.groupby("key")[column].first().dropna().sort_index()
        count = len(parent)
        if count:
            center = float(parent.mean())
            if rotate:
                parent.iloc[:] = np.roll(parent.to_numpy(), 1)
            xx = x * (train.key.map(parent) - center).fillna(0).to_numpy(float)
            qq = q * (held[column] - center).fillna(0).to_numpy(float)
            if np.sqrt(np.mean(xx**2)) > 1e-12 and parent.max() - parent.min() > 1e-12:
                block.append(xx)
                query.append(qq)
    raw = np.stack([*block, train.y.to_numpy(float)], axis=1)
    raw = np.concatenate([raw, -raw])
    w = np.tile(1 / train.groupby("key").key.transform("size").to_numpy(float), 2)
    w /= w.sum()
    sd = np.sqrt(w @ raw**2)
    if not np.isfinite(sd).all() or min(sd) <= 1e-12:
        raise ValueError("Invalid training scale")
    z = raw / sd
    q = np.stack(query, axis=1) / sd[:-1]
    if not np.isfinite(q).all():
        raise ValueError("Invalid clinical input")
    np.testing.assert_allclose(w @ z, 0, atol=1e-12, rtol=0)
    return {
        "z": z,
        "w": w,
        "sd": sd,
        "query": q,
        "center": center,
        "scored": count,
        "fallback": bool(column and len(sd) == 2),
    }


def inputs(x, arm, fold):
    train, held = m.split(x, fold, arm.endswith("_half"))
    return train, held, encode(train, held, ARMS[arm], arm == "rotated")


def receipt(train, data, arm, k, seed):
    if (arm, k, seed) not in JOBS:
        raise ValueError("Unknown job")
    return {
        "disease": D,
        "arm": arm,
        "fold": k,
        "seed": seed,
        "source": {p.name: s.digest(p) for p in FILES},
        "wheel": a.release.WHEEL_SHA256,
        "train": sorted(train.trial),
        "keys": sorted(set(train.key)),
        "sd": list(map(float, data["sd"])),
        "center": data["center"],
        "scored": data["scored"],
        "fallback": data["fallback"],
        "inputs": s.sha(data["z"].tobytes()),
        "weights": s.sha(data["w"].tobytes()),
    }


def fit(root, x, arm, k, seed):
    dest = root / f.tag(arm, k, seed)
    if root.resolve().is_relative_to(HERE.parents[2]) or dest.exists():
        raise ValueError("Use a new external run")
    root.mkdir(parents=True, exist_ok=True)
    train, _, data = inputs(x, arm, k)
    rec = receipt(train, data, arm, k, seed)
    rec.update(status="ok", records=[])
    dim = len(data["sd"])
    with torch.random.fork_rng(devices=[]):
        net = f.model(seed, dim)
        gen = f.stream(data, "molecule", seed)
        for i in range(f.STEPS[-1] + 1):
            try:
                if i:
                    net.step(next(gen))
                if i not in f.STEPS:
                    continue
                if net.completed_steps != i:
                    raise ValueError("Wrong update count")
                z = f.sample(net, seed, dim)
                digest = f.old.archive(root / f.tag(arm, k, seed, i), net)
            except (torch.linalg.LinAlgError, FloatingPointError) as e:
                rec.update(status=type(e).__name__, failed_at=i)
                break
            rec["records"].append(
                {"step": i, "params": digest, "draws": s.sha(z.tobytes())}
            )
            print(D, arm, k, seed, i, flush=True)
    s.store_json(dest, rec, False)
    print(D, arm, k, seed, rec["status"], rec.get("failed_at", ""), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", type=Path, required=True)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--part", type=int, nargs=2, metavar=("INDEX", "COUNT"))
    args = cli.parse_args()
    f.setup()
    a.release.audit(args.wheel)
    x = m.freeze()
    for arm in ARMS:
        for k in range(K):
            inputs(x, arm, k)
    print(D, len(JOBS), "jobs ready", flush=True)
    if args.part:
        i, n = args.part
        if not args.root or not 0 <= i < n <= len(JOBS):
            cli.error("Check root and zero-based part")
        for job in JOBS[i::n]:
            fit(args.root, x, *job)
