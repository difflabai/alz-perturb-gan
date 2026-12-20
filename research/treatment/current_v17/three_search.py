"""ParticleGAN 0.19.0, optimizing either the first five positions or pair order."""

import gzip
import json

import numpy as np
import pandas as pd

import first_fit as first
from first_fit import BASE, ELITE, FORCED, LOCAL, PG, RANDOM, SEEDS, m, mix
from three_base import save
from three_read import ASSAY, CHEM, FEATURES, GEMMA, LAB

ARMS = {
    "All": [],
    "Pairs": [],
    "Without other assays": ASSAY,
    "Without CellGemma": GEMMA,
    "Without generated": GEMMA[-3:],
    "Local states only": GEMMA[-2:],
    "Without labs": LAB,
    "Other assays only": FEATURES[4:],
    "CellGemma only": FEATURES[:-6],
    "Shuffled": [],
}
GROUPS = [FEATURES, ASSAY, CHEM, LAB, GEMMA, GEMMA[:4], GEMMA[-3:], FEATURES[4:]]
SEARCH = [BASE, ELITE, PG, *SEEDS, FORCED, RANDOM, LOCAL]
PER = 5


def quality(scores, g, ab, y, pair_only):
    """Key order on input. All ranks compare within the same training group."""
    if (
        scores.ndim != 2
        or len(g) != len(y)
        or len(g) != len(scores)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Mismatched training scores")
    pairs = m.quality(scores, ab)
    if pair_only:
        return pairs
    wins = np.zeros(scores.shape[1])
    for k in np.unique(g):
        i = np.flatnonzero(g == k)
        pos = np.argsort(-scores[i], axis=0, kind="stable")[:PER]
        wins += y[i[pos]].sum(0)
    return wins + 0.5 * pairs


def optimize(x, z, folds, family, target, arm, model):
    start, keep = mix.starts(FEATURES, GROUPS, ARMS[arm])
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
        examples = 2 * w - 1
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
        generated = mix.project((raw + 1) / 2, keep)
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
                {
                    "seed": seed,
                    "method": label,
                    "initial": best,
                    "proposed": val[i],
                    "accepted": accepted,
                    "chosen": i,
                    "starter": order[0],
                    "active": (u[i] > 1.0e-10).sum(),
                    "distinct": np.unique(np.sort(top, axis=0), axis=1).shape[1],
                    "energy": rec["steps"][-1]["energy"] if label == PG else np.nan,
                    "start_energy": rec["steps"][0]["energy"]
                    if label == PG
                    else np.nan,
                    "pairs": len(ab[0]),
                    "completed": True,
                }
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
    info = {
        "meta": meta,
        "arm": arm,
        "features": FEATURES,
        "drop": ARMS[arm],
        "starts": GROUPS,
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
