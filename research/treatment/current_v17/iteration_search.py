"""Four generations of search over weights. No held outcomes or scores in the loop."""

import gzip
import json

import numpy as np
import pandas as pd

import three_base
from iteration_scope import local_imports, require_local
from three_base import save

with local_imports():
    import component_search as search
    from component_search import BASE, ELITE, FEATURES, LOCAL, PG, RANDOM, first, m, mix

require_local(three_base, search, first)

FIXED = "Fixed examples"
COV = "Covariance"
SHUFFLE = "Shuffled"
ROUND1 = "Round 1"
METHODS = (PG, FIXED, RANDOM, LOCAL, COV)
ROUNDS = 4
SIZE = 24


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def retain(pool, utility):
    if (
        pool.shape != (len(utility), 16)
        or len(pool) < SIZE
        or not np.isfinite(utility).all()
    ):
        raise ValueError("Broken candidate set")
    idx = np.argsort(-utility, kind="stable")[:SIZE]
    return pool[idx], utility[idx], idx


def label(name, r):
    return (
        name
        if r == ROUNDS
        else ("Round " + str(r) if name == PG else name + " round " + str(r))
    )


def run_fit(examples, seed, previous):
    if previous is None:
        rec = first.w.pg.train(examples, seed, m.ARM)
        rec["example_hash"] = mix.digest(examples)
    else:
        rec = previous
    if (
        rec["release"] != "0.19.0"
        or rec["wheel"] != first.w.pg.WHEEL
        or rec["seed"] != seed
        or rec["arm"] != "v21-linear"
        or rec["example_hash"] != mix.digest(examples)
        or rec["config"] != list(first.w.pg.TRIAL[m.ARM])
    ):
        raise ValueError("Different inputs, seed, model or package")
    if rec["status"] != "completed":
        if (
            rec["status"] not in ("LinAlgError", "nonfinite")
            or not 0 <= rec["failed_at"] <= 1200
        ):
            raise ValueError("Unrecognized failure")
        return rec, None
    if [v["step"] for v in rec["steps"]] != [0, 300, 750, 1200]:
        raise ValueError("Training did not reach 1,200 updates")
    raw = np.asarray(rec["steps"][-1]["raw"])
    if raw.shape != (SIZE, 16) or not np.isfinite(raw).all():
        raise ValueError("Invalid proposals")
    return rec, raw


def optimize(x, g, family, y, fit):
    if (
        m.SEEDS != (22, 251)
        or m.ARM != "v21-linear"
        or not np.array_equal(np.unique(y), [0, 1])
        or x.shape != (len(g), 16)
        or len(family) != len(y)
        or len(g) != len(y)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Check setup and training sample")
    start, keep = mix.starts(FEATURES, search.GROUPS, [])
    ab = m.pairs(g, family, y)
    if not len(ab[0]):
        raise ValueError("No training pairs")

    def score(u):
        return search.quality(x @ u.T, g, ab, y, False)

    util = score(start)
    w, best, idx = retain(start, util)
    winners = {BASE: w[0], ELITE: w.mean(0)}
    audit = {"score": util.tolist(), "elite": idx.tolist(), "runs": {}}
    diag = []
    combine = {label(a, r): [] for a in METHODS for r in range(1, ROUNDS + 1)}
    for base in m.SEEDS:
        pools = {a: (w, best) for a in METHODS}
        for r in range(1, ROUNDS + 1):
            seed = base + 10000 * (r - 1)
            proposals = {}
            for name in [PG, FIXED]:
                if name == FIXED and r == 1:
                    proposals[FIXED] = proposals[PG]
                    continue
                src = pools[name][0] if name == PG else w
                a, origin, unit = search.encode(src, True)
                key = f"{seed}-{name}"
                rec, raw = fit(key, a, seed)
                audit["runs"][key] = rec
                proposals[name] = (
                    None if raw is None else mix.project(raw * unit + origin, keep)
                )
            rng = np.random.default_rng(seed)
            proposals[RANDOM] = mix.fresh(rng, SIZE, keep)
            proposals[LOCAL] = mix.project(
                pools[LOCAL][0][rng.integers(0, SIZE, SIZE)]
                + rng.normal(0, 0.05, (SIZE, 16)),
                keep,
            )
            wc = pools[COV][0]
            center = wc.mean(0)
            proposals[COV] = mix.project(
                center
                + rng.normal(size=(SIZE, SIZE)) @ (wc - center) / np.sqrt(SIZE - 1),
                keep,
            )
            for name in METHODS:
                old, s = pools[name]
                u = proposals[name]
                if u is None:
                    val = np.array([])
                    nxt, updated, ix = old, s, np.arange(SIZE)
                else:
                    if (
                        u.shape != (SIZE, 16)
                        or u.min() < 0
                        or not np.isfinite(u).all()
                        or not np.allclose(u.sum(1), 1, rtol=0, atol=1e-12)
                    ):
                        raise ValueError("Invalid weights")
                    val = score(u)
                    nxt, updated, ix = retain(np.vstack([old, u]), np.r_[s, val])
                pools[name] = nxt, updated
                combine[label(name, r)].append(nxt[0])
                if r == ROUNDS and name == PG:
                    winners[f"{PG} {base}"] = nxt[0]
                diag.append(
                    {
                        "method": name,
                        "round": r,
                        "seed": base,
                        "fit_seed": seed,
                        "before": s[0],
                        "best": updated[0],
                        "train_hits": int(np.floor(updated[0])),
                        "improved": bool(updated[0] > s[0]),
                        "new_examples": int((ix >= SIZE).sum()),
                        "retained_spread": nxt.std(0).mean(),
                        "distinct": len(np.unique(nxt, axis=0)),
                        "draws": len(val),
                        "proposal": val.max() if len(val) else np.nan,
                        "proposed_spread": u.std(0).mean() if u is not None else np.nan,
                        "fitted": name == PG or (name == FIXED and r > 1),
                        "pairs": len(ab[0]),
                    }
                )
    for key, cols in combine.items():
        winners[key] = np.mean(cols, axis=0)
    if len(audit["runs"]) != 14 or not np.array_equal(
        winners[ROUND1], winners[label(FIXED, 1)]
    ):
        raise ValueError("Unequal search budget")
    return winners, audit, pd.DataFrame(diag)


def run(x, g, family, y, path, refit, check):
    new = refit and (check or not path.is_file())
    inputs = {
        "x": mix.digest(x),
        "g": mix.digest(g),
        "family": mix.digest(np.unique(family, return_inverse=True)[1]),
        "target": mix.digest(y),
        "features": FEATURES,
        "groups": search.GROUPS,
    }
    old = None if new else read(path)
    if old is not None and old["inputs"] != inputs:
        raise ValueError("Training data changed")

    def fit(key, examples, seed):
        return run_fit(examples, seed, None if new else old["runs"][key])

    winners, audit, log = optimize(x, g, family, y, fit)
    audit["inputs"] = inputs
    save(path, audit, check or not new)
    return winners, audit, log
