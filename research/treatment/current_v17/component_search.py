"""Compare a centered encoding with the original while leaving proposal selection unchanged."""

import gzip
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import first_fit as first
import recheck_fit as old
from component_data import FEATURES
from first_fit import BASE, ELITE, FORCED, LOCAL, PG, RANDOM, SEEDS, m, mix
from three_base import save
from three_search import quality

GROUPS = [
    FEATURES,
    FEATURES[:5],
    FEATURES[5:10] + FEATURES[-1:],
    FEATURES[10:15],
    [k for k in FEATURES if "First" in k],
    [k for k in FEATURES if "Full" in k],
    [k for k in FEATURES if "logistic" in k],
    [k for k in FEATURES if "forest" in k],
]
JOINT = "Original inputs"
CENTER = "Centered"
SEPARATE = "Separate only"
COMBINED = "Combined only"
FULL = "Full models only"
CTRL = "Shuffled"
ARMS = {
    "All": [],
    JOINT: [],
    CENTER: [],
    SEPARATE: FEATURES[:5],
    COMBINED: FEATURES[5:],
    FULL: [k for k in FEATURES if "Full" not in k or k.startswith("Minimum")],
    CTRL: [],
}
SEARCH = [BASE, ELITE, PG, *SEEDS, FORCED, RANDOM, LOCAL]
PER = 5


def setup(arm):
    return (old.FEATURES, old.GROUPS) if arm == JOINT else (FEATURES, GROUPS)


def encode(w, center):
    origin = w.mean(0) if center else np.full(w.shape[1], 0.5)
    unit = (np.abs(w - origin).max() or 1.0) if center else 0.5
    a = (w - origin) / unit
    if not np.isfinite(a).all() or np.abs(a).max() > 1:
        raise ValueError("Bad encoding")
    return a, origin, unit


def comparison(a, v):
    return {
        "spread": v.std(0).mean(),
        "example_spread": a.std(0).mean(),
        "distance": 2 * cdist(a, v).mean() - cdist(a, a).mean() - cdist(v, v).mean(),
        "nearest": cdist(a, v).min(0).mean(),
    }


def optimize(x, z, folds, family, target, arm, model):
    features, groups = setup(arm)
    start, keep = mix.starts(features, groups, ARMS[arm])
    ab = m.pairs(folds, family, target)

    def score(u):
        return quality(x @ u.T, folds, ab, target, arm == "Pairs")

    utilities = score(start)
    order = np.argsort(-utilities, kind="stable")[:24]
    w = start[order]
    best = utilities[order[0]]
    picks = {BASE: w[0], ELITE: w.mean(0)}
    combine = {k: [] for k in [PG, FORCED, RANDOM, LOCAL]}
    audit = {"score": utilities.tolist(), "elite": order.tolist(), "runs": []}
    diag = []
    if len(np.unique(target)) == 1:
        return (
            {k: keep.astype(float) / keep.sum() for k in SEARCH},
            audit,
            pd.DataFrame(
                {
                    "seed": m.SEEDS,
                    "method": PG,
                    "accepted": False,
                    "completed": False,
                    "pairs": len(ab[0]),
                }
            ),
        )
    for j, seed in enumerate(m.SEEDS):
        rng = np.random.default_rng(seed)
        uniform = mix.fresh(rng, 24, keep)
        local = mix.project(
            w[rng.integers(0, 24, 24)] + rng.normal(0, 0.05, (24, 16)), keep
        )
        examples, origin, unit = encode(w, arm == CENTER)
        rec = model(examples, seed, j)
        if (
            rec["status"] != "completed"
            or rec["steps"][-1]["step"] != 1200
            or rec["arm"] != "v21-linear"
            or rec["release"] != "0.19.0"
            or rec["seed"] != seed
            or rec["wheel"] != first.w.pg.WHEEL
            or rec["example_hash"] != mix.digest(examples)
        ):
            raise ValueError("Wrong model or training failed")
        audit["runs"].append(rec)
        raw = np.asarray(rec["steps"][-1]["raw"])
        if raw.shape != (24, 16):
            raise ValueError("Wrong proposal count")
        generated = mix.project(raw * unit + origin, keep)
        for label, u in [(PG, generated), (RANDOM, uniform), (LOCAL, local)]:
            val = score(u)
            i = int(val.argmax())
            accepted = bool(val[i] > best)
            chosen = u[i] if accepted else w[0]
            combine[label].append(chosen)
            if label == PG:
                picks[SEEDS[j]] = chosen
                combine[FORCED].append(u[i])
            top = np.argsort(-(z @ u.T), axis=0, kind="stable")[:PER]
            diag.append(
                dict(
                    seed=seed,
                    method=label,
                    initial=best,
                    proposed=val[i],
                    accepted=accepted,
                    chosen=i,
                    starter=order[0],
                    active=(u[i] > 1.0e-10).sum(),
                    distinct=np.unique(np.sort(top, axis=0), axis=1).shape[1],
                    energy=rec["steps"][-1]["energy"] if label == PG else np.nan,
                    start_energy=rec["steps"][0]["energy"] if label == PG else np.nan,
                    pairs=len(ab[0]),
                    completed=True,
                    **comparison(w, u),
                )
            )
    for k, u in combine.items():
        picks[k] = np.mean(u, axis=0)
    v = np.stack(list(picks.values()))
    if (
        set(picks) != set(SEARCH)
        or v.min() < 0
        or v[:, ~keep].any()
        or not np.allclose(v.sum(1), 1)
    ):
        raise ValueError("Unexpected proposal weights")
    return picks, audit, pd.DataFrame(diag)


def search(x, z, g, family, y, arm, meta, path, refit, check):
    if not np.isin(y, [0, 1]).all() or m.SEEDS != (22, 251) or m.ARM != "v21-linear":
        raise ValueError("Changed training setup")
    features, groups = setup(arm)
    info = {
        "meta": meta,
        "arm": arm,
        "features": features,
        "drop": ARMS[arm],
        "starts": groups,
        "groups": mix.digest(g),
        "family": mix.digest(np.unique(family, return_inverse=True)[1]),
        "train": mix.digest(x),
        "test": mix.digest(z),
        "target": mix.digest(y),
    }
    new = refit and (check or not path.is_file())
    old = None if new else json.loads(gzip.decompress(path.read_bytes()))
    if old is not None and old["inputs"] != info:
        raise ValueError("Changed training data")

    def get(v, seed, j):
        if new:
            rec = first.w.pg.train(v, seed, "v21-linear")
            rec["example_hash"] = mix.digest(v)
            return rec
        return old["runs"][j]

    picks, audit, diag = optimize(x, z, g, family, y, arm, get)
    audit["inputs"] = info
    save(path, audit, check or not new)
    return picks, diag
