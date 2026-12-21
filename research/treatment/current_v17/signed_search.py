"""Replay the positive search with signed proposal decoding on the same examples."""

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import iteration_fit as old
    import iteration_search as it
    from iteration_search import (
        BASE,
        COV,
        ELITE,
        FEATURES,
        FIXED,
        LOCAL,
        PG,
        RANDOM,
        ROUND1,
        ROUNDS,
        SIZE,
        m,
        mix,
        search,
    )
    from three_base import HERE, save, stamp
from pathlib import Path

require_local(old, it, old.cf, old.data, search)
for dep in (m, mix):
    if stamp(Path(dep.__file__)) != stamp(HERE / Path(dep.__file__).name):
        raise ValueError("Changed shared module")

P = HERE / "signed"
METHODS = (PG, FIXED, RANDOM, LOCAL, COV)
PER = 5


def decode(u):
    if u.ndim != 2 or u.shape[1] != len(FEATURES) or not np.isfinite(u).all():
        raise ValueError("Invalid proposals")
    l1 = np.abs(u).sum(axis=1, keepdims=True)
    out = np.divide(
        u, l1, out=np.full_like(u, 1.0 / len(FEATURES), dtype=float), where=l1 > 0
    )
    if not np.allclose(np.abs(out).sum(1), 1, rtol=0, atol=1e-12):
        raise ValueError("Invalid normalization")
    return out


def simple(pools, seed, keep):
    rng = np.random.default_rng(seed)
    fresh = mix.fresh(rng, SIZE, keep)
    signs = np.random.default_rng(seed + 100000).choice([-1.0, 1.0], size=fresh.shape)
    local = pools[LOCAL][0][rng.integers(0, SIZE, SIZE)]
    noise = rng.normal(0, 0.05, (SIZE, 16))
    w = pools[COV][0]
    center = w.mean(0)
    gauss = center + rng.normal(size=(SIZE, SIZE)) @ (w - center) / np.sqrt(SIZE - 1)
    return {
        RANDOM: decode(fresh * signs),
        LOCAL: decode(local + noise),
        COV: decode(gauss),
    }


def proposal_rows(weights, seed, method, r):
    return [
        {
            "method": method,
            "seed": seed,
            "round": r,
            "draw": j,
            "negative": float(-w[w < 0].sum()),
            "active": int(np.count_nonzero(w)),
            "digest": mix.digest(w),
            "vector": w,
        }
        for j, w in enumerate(weights)
    ]


def optimize(x, g, fam, y, fit):
    if (
        not np.array_equal(np.unique(y), [0, 1])
        or x.shape != (len(y), 16)
        or not np.isfinite(x).all()
        or tuple(m.SEEDS) != (22, 251)
        or m.ARM != "v21-linear"
        or len(g) != len(y)
        or len(fam) != len(y)
    ):
        raise ValueError("Training inputs or release changed")
    start, keep = mix.starts(FEATURES, search.GROUPS, [])
    ab = m.pairs(g, fam, y)
    if not len(ab[0]):
        raise ValueError("Training pairs missing")

    def score(u):
        return search.quality(x @ u.T, g, ab, y, False)

    initial = score(start)
    w, b, ix = it.retain(start, initial)
    winners = {BASE: w[0], ELITE: w.mean(0)}
    audit = {"score": initial.tolist(), "elite": ix.tolist(), "runs": {}}
    records = proposal_rows(start, 0, BASE, 0)
    log = []
    combine = {it.label(a, r): [] for a in METHODS for r in range(1, ROUNDS + 1)}
    for base in m.SEEDS:
        pools = {a: (w, b) for a in METHODS}
        for r in range(1, ROUNDS + 1):
            seed = base + 10000 * (r - 1)
            offers = simple(pools, seed, keep)
            for name in (PG, FIXED):
                if name == FIXED and r == 1:
                    offers[name] = offers[PG]
                    continue
                src = pools[name][0] if name == PG else w
                examples, origin, unit = search.encode(src, True)
                key = str(seed) + "-" + name
                rec, raw = fit(key, examples, seed, name == FIXED or r == 1)
                audit["runs"][key] = rec
                offers[name] = None if raw is None else decode(raw * unit + origin)
            for name in METHODS:
                prev, s = pools[name]
                u = offers[name]
                if u is None:
                    nxt, obj, idx = prev, s, np.arange(SIZE)
                    val = np.array([])
                else:
                    records.extend(proposal_rows(u, base, name, r))
                    val = score(u)
                    nxt, obj, idx = it.retain(np.vstack([prev, u]), np.r_[s, val])
                pools[name] = nxt, obj
                combine[it.label(name, r)].append(nxt[0])
                if r == ROUNDS and name == PG:
                    winners[f"{name} {base}"] = nxt[0]
                log.append(
                    {
                        "method": name,
                        "seed": base,
                        "round": r,
                        "fit_seed": seed,
                        "before": s[0],
                        "best": obj[0],
                        "more": int(obj[0]) > int(s[0]),
                        "proposals": len(val),
                        "retained": int((idx >= SIZE).sum()),
                        "improved": obj[0] > s[0],
                        "fit": name == PG or (name == FIXED and r > 1),
                        "negative": -np.minimum(0, nxt[0]).sum(),
                        "distinct": len(np.unique(nxt, axis=0)),
                    }
                )
    for key, v in combine.items():
        winners[key] = np.mean(v, axis=0)
    if len(audit["runs"]) != 14 or not np.array_equal(
        winners[ROUND1], winners[it.label(FIXED, 1)]
    ):
        raise ValueError("Inconsistent launch")
    return winners, audit, pd.DataFrame(log), records


def archive(k, f, shuffle):
    return P / "draws" / old.file(k, f, shuffle).name


def replay(x, g, fam, y, job, refit, check):
    source = it.read(old.file(*job))
    inputs = {
        "x": mix.digest(x),
        "g": mix.digest(g),
        "family": mix.digest(np.unique(fam, return_inverse=True)[1]),
        "target": mix.digest(y),
        "features": FEATURES,
        "groups": search.GROUPS,
    }
    if source["inputs"] != inputs:
        raise ValueError("Not the original training inputs")
    path = archive(*job)
    new = refit and (check or not path.exists())
    cached = None if new else it.read(path)
    if cached and cached["inputs"] != inputs:
        raise ValueError("Different inputs")

    def fit(key, a, seed, reuse):
        # All fixed examples and first-round draws have already been trained on the release.
        rec = source["runs"][key] if reuse else None if new else cached["runs"][key]
        return it.run_fit(a, seed, rec)

    winners, audit, log, records = optimize(x, g, fam, y, fit)
    if audit["score"] != source["score"] or audit["elite"] != source["elite"]:
        raise ValueError("Training scores changed")
    audit["inputs"] = inputs
    save(path, audit, check or not new)
    return winners, log, records
