"""Propose nonnegative mixtures on the same 16 inputs as the signed search."""

import gzip
import hashlib
import json

import numpy as np
import pandas as pd
from transformers.integrations import hub_kernels as _hf_kernels  # noqa: F401

import warning_fit as fit
from warning_fit import m, s

BASE = "Starting winner"
ELITE = "Example mean"
FORCED = "Forced ParticleGAN"
RANDOM = "Fresh"
LOCAL = "Local"
PG = "ParticleGAN"
SEEDS = [PG + " " + str(k) for k in m.SEEDS]


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def project(x, keep):
    """Euclidean simplex projection in the retained coordinates only."""
    if (
        len(x.shape) != 2
        or x.shape[1] != 16
        or not np.isfinite(x).all()
        or not np.any(keep)
    ):
        raise ValueError("Invalid mixtures")
    y = x[:, keep]
    u = -np.sort(-y, axis=1)
    threshold = (u.cumsum(1) - 1) / np.arange(1, u.shape[1] + 1)
    count = (u > threshold).sum(1)
    if min(count) < 1:
        raise ValueError("Empty mixture")
    z = np.zeros_like(x, float)
    z[:, keep] = np.maximum(0, y - threshold[np.arange(len(x)), count - 1, None])
    np.testing.assert_allclose(z.sum(1), 1, atol=1e-10, rtol=0)
    return z


def fresh(rng, n, keep):
    x = np.zeros((n, 16))
    x[:, keep] = rng.dirichlet(np.full(int(sum(keep)), 0.5), n)
    return x


def starts(features, groups, dropped, seed=m.SEED):
    if (
        len(set(features)) != 16
        or len(features) != 16
        or len(groups) != 8
        or not set(dropped) <= set(features)
    ):
        raise ValueError("Check feature catalog")
    keep = ~np.isin(features, list(dropped))
    if not keep.any():
        raise ValueError("Empty feature set")
    rng = np.random.default_rng(seed)
    a = fresh(rng, 64, keep)
    for i, g in enumerate([[k] for k in features] + list(groups)):
        if not set(g) <= set(features):
            raise ValueError("Unknown feature")
        take = keep & np.isin(features, g)
        # A completely omitted group keeps its seeded random start.
        if take.any():
            a[i] = take.astype(float) / take.sum()
    return a, keep


def utilities(w, x, pairs):
    if len(pairs[0]) == 0:
        raise ValueError("Need informative training pairs")
    return m.quality(x @ w.T, pairs)


def proposals(x, pairs, z, start, keep, model):
    # Only training rows and training pairs enter the choice.
    q = utilities(start, x, pairs)
    selected = np.argsort(-q, kind="stable")[:24]
    w = start[selected]
    baseline = q[selected[0]]
    picks = {BASE: w[0], ELITE: w.mean(0)}
    combine = {k: [] for k in [RANDOM, LOCAL, PG, FORCED]}
    audit = {
        "winner": int(selected[0]),
        "original": q.tolist(),
        "elite": selected.tolist(),
        "runs": [],
    }
    diag = []
    for j, seed in enumerate(m.SEEDS):
        rng = np.random.default_rng(seed)
        uniform = fresh(rng, 24, keep)
        local = project(
            w[rng.integers(0, 24, 24)] + rng.normal(0, 0.05, (24, 16)), keep
        )
        rec = model(2 * w - 1, seed, m.ARM)
        if rec["status"] != "completed" or rec["steps"][-1]["step"] != 1200:
            raise ValueError("Failed ParticleGAN search")
        raw = np.asarray(rec["steps"][-1]["raw"])
        if raw.shape != (24, 16):
            raise ValueError("Unexpected budget")
        generated = project((raw + 1) / 2, keep)
        audit["runs"].append(rec)
        for label, u in [(PG, generated), (RANDOM, uniform), (LOCAL, local)]:
            value = utilities(u, x, pairs)
            best = int(value.argmax())
            replaced = bool(value[best] > baseline)
            chosen = u[best] if replaced else w[0]
            combine[label].append(chosen)
            if label == PG:
                picks[SEEDS[j]] = chosen
                combine[FORCED].append(u[best])
            # Test-set diversity diagnostic is recorded after choosing by training score.
            top = np.argsort(-(z @ u.T), axis=0, kind="stable")[:5]
            distinct = np.unique(np.sort(top, axis=0), axis=1).shape[1]
            diag.append(
                {
                    "seed": seed,
                    "method": label,
                    "best": best,
                    "initial": baseline,
                    "proposed": value[best],
                    "accepted": replaced,
                    "distinct": distinct,
                    "active": int((u[best] > 1e-10).sum()),
                }
            )
    for name, values in combine.items():
        picks[name] = np.mean(values, axis=0)
    arr = np.stack(list(picks.values()))
    if (arr < 0).any() or arr[:, ~keep].any() or not np.allclose(arr.sum(1), 1):
        raise ValueError("Invalid selected weights")
    return picks, audit, pd.DataFrame(diag)


def search(
    x, pairs, z, path, features, groups, drop, metadata, refit, check, signed=False
):
    inputs = {
        "features": list(features),
        "groups": [list(g) for g in groups],
        "drop": list(drop),
        "train": digest(x),
        "pairs": digest(np.vstack(pairs)),
        "test": digest(z),
        "metadata": metadata,
        "signed": signed,
    }
    a, keep = starts(features, groups, drop)
    freshfit = refit and (check or not path.exists())
    prior = None if freshfit else json.loads(gzip.decompress(path.read_bytes()))
    if prior is not None and prior["inputs"] != inputs:
        raise ValueError("Split or features changed")

    def model(w, seed, arm):
        if fit.pg.RELEASE != "0.19.0" or arm != "v21-linear":
            raise ValueError("Wrong recipe")
        if freshfit:
            rec = fit.pg.train(w, seed, arm)
        else:
            rec = prior["runs"][m.SEEDS.index(seed)]
        if (
            rec["seed"] != seed
            or rec["release"] != fit.pg.RELEASE
            or rec["wheel"] != fit.pg.WHEEL
            or rec["arm"] != arm
            or rec.get("example_hash", digest(w)) != digest(w)
        ):
            raise ValueError("Invalid proposal archive")
        rec["example_hash"] = digest(w)
        return rec

    if signed:
        if drop:
            raise ValueError("Signed reference uses all features")
        params, audit = m.search(x, pairs, model)
        dg = pd.DataFrame()
    else:
        params, audit, dg = proposals(x, pairs, z, a, keep, model)
    audit["inputs"] = inputs
    s.save(path, audit, check or not freshfit)
    return params, dg
