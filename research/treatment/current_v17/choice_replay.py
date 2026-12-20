"""Rebuild all earlier candidates. No held labels enter their ranking or retention."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import iteration_fit as old
    import iteration_search as it
    from iteration_search import (
        BASE,
        COV,
        FEATURES,
        FIXED,
        LOCAL,
        METHODS,
        PG,
        RANDOM,
        ROUNDS,
        SIZE,
        m,
        mix,
        search,
    )
    from three_base import HERE, D, save, stamp, table
require_local(old, old.cf, old.data, it, search)
# Shared helpers may have been imported by the common release reader.
# They must be byte-identical to the copy in this project.
for module in (mix, m):
    if stamp(Path(module.__file__)) != stamp(HERE / Path(module.__file__).name):
        raise ValueError("Different proposal or rank helper")

P = HERE / "choice"
PER = 5


def order(x):
    if x.ndim != 1 or len(x) < PER + 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite vector")
    return np.argsort(-x, kind="stable")[: PER + 1]


def dominance(z):
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError("Missing channel")
    strict = np.zeros(len(z), int)
    beats = np.zeros(len(z), int)
    same = np.zeros(len(z), int)
    for i, v in enumerate(z):
        all_strict = np.all(z > v, axis=1)
        no_lower = np.all(z >= v, axis=1)
        strict[i] = all_strict.sum()
        # If a score can tie, a later key cannot force this candidate out.
        beats[i] = strict[i] + np.sum(no_lower[:i] & ~all_strict[:i])
        same[i] = np.sum(np.all(z == v, axis=1)) - 1
    return pd.DataFrame({"strict": strict, "beats": beats, "identical": same})


def replay(x, g, fam, y, archive, log):
    """Retain training-only winners and return all tested rules, including losers."""
    start, keep = mix.starts(FEATURES, search.GROUPS, [])
    ab = m.pairs(g, fam, y)

    def score(u):
        return search.quality(x @ u.T, g, ab, y, False)

    initial = score(start)
    w, b, ids = it.retain(start, initial)
    if not np.array_equal(initial, archive["score"]) or not np.array_equal(
        ids, archive["elite"]
    ):
        raise ValueError("Starting rule drift")
    data = []

    def track(method, base, r, weights, scores, idx, outside=None):
        for j, (u, s) in enumerate(zip(weights, scores, strict=True)):
            data.append(
                {
                    "method": method,
                    "seed": base,
                    "round": r,
                    "draw": j,
                    "utility": s,
                    "hits_train": int(s),
                    "retained": bool(j in idx),
                    "top": bool(j == idx[0]),
                    "vector": u,
                    "unprojected": outside[j] if outside is not None else None,
                }
            )

    track(BASE, 0, 0, start, initial, ids)
    winners = {BASE: w[0]}
    for base in m.SEEDS:
        pool = {k: (w, b) for k in METHODS}
        for r in range(1, ROUNDS + 1):
            seed = base + 10000 * (r - 1)
            random = np.random.default_rng(seed)
            proposals = {}
            edited = {}
            for method in [PG, FIXED]:
                if method == FIXED and r == 1:
                    proposals[method] = proposals[PG]
                    edited[method] = edited[PG]
                    continue
                a, origin, scale = search.encode(
                    pool[method][0] if method == PG else w, True
                )
                _, sample = it.run_fit(
                    a, seed, archive["runs"][str(seed) + "-" + method]
                )
                if sample is None:
                    raise ValueError("Missing full-data draw")
                raw = sample * scale + origin
                proposals[method] = mix.project(raw, keep)
                edited[method] = raw
            proposals[RANDOM] = mix.fresh(random, SIZE, keep)
            v = pool[LOCAL][0]
            raw = v[random.integers(0, SIZE, SIZE)] + random.normal(0, 0.05, v.shape)
            proposals[LOCAL] = mix.project(raw, keep)
            v = pool[COV][0]
            mean = v.mean(0)
            proposals[COV] = mix.project(
                mean
                + random.normal(size=(SIZE, SIZE)) @ (v - mean) / np.sqrt(SIZE - 1),
                keep,
            )
            for method, u in proposals.items():
                prev, s = pool[method]
                val = score(u)
                nxt, obj, idx = it.retain(np.vstack([prev, u]), np.r_[s, val])
                row = log.loc[(method, base, r)]
                if (
                    row.best != obj[0]
                    or row.new_examples != np.sum(idx >= SIZE)
                    or row.before != s[0]
                ):
                    raise ValueError("Different training history")
                pool[method] = nxt, obj
                track(method, base, r, u, val, idx - SIZE, edited.get(method))
                if r == ROUNDS:
                    winners[method, base] = nxt[0]
    for name in METHODS:
        winners[name] = np.mean([winners[name, b] for b in m.SEEDS], axis=0)
    return data, winners


def record(c, scores, te):
    ix = order(scores)
    cutoff = scores[ix[PER - 1]]
    return {
        **c,
        "tie": bool(cutoff == scores[ix[PER]]),
        "gap": cutoff - scores[ix[PER]],
        **{f"pick{i + 1}": te[j] for i, j in enumerate(ix[:PER])},
    }


def policy(t, study, labels, k, log, scores):
    tr, te = study.split(k, 1)
    g, fam = study.group[tr], study.family[tr]
    if (
        not t.key.iloc[te].is_monotonic_increasing
        or not t.key.iloc[tr].is_monotonic_increasing
        or k in g
        or set(fam) & set(study.family[te])
        or not np.array_equal(t.fold, study.group)
    ):
        raise ValueError("Different family split or tie order")
    x, z, v = old.cf.load_scores(k, 1, False, tr, te, t)
    arch = it.read(old.file(k, 1, False))
    q = log[(log.fold == k) & (log.fraction == 1) & ~log.shuffled].set_index(
        ["method", "seed", "round"], verify_integrity=True
    )
    attempts, chosen = replay(x, g, fam, labels[tr, 0], arch, q)
    ref = scores[scores.fraction.eq(1)].reset_index(drop=True).iloc[te]
    if not np.array_equal(ref.key, v.key):
        raise ValueError("Different held order")
    rows = []
    for j, r in enumerate(attempts):
        vector = r.pop("vector")
        before = r.pop("unprojected")
        moved = (
            bool(set(order(z @ before)[:PER]) != set(order(z @ vector)[:PER]))
            if before is not None
            else None
        )
        rows.append(
            record(
                dict(
                    fold=k,
                    idx=j,
                    **r,
                    changed_by_projection=moved,
                    nonzero=np.count_nonzero(vector),
                    weight_hash=mix.digest(vector),
                ),
                z @ vector,
                te,
            )
        )
    decisions = []
    for name, w in chosen.items():
        method, base = name if isinstance(name, tuple) else (name, 0)
        pred = z @ w
        rule = method + (" " + str(base) if base else "")
        if (not base or method == PG) and not np.array_equal(pred, ref[rule]):
            raise ValueError("Different held score for " + rule)
        decisions.append(record({"fold": k, "method": method, "seed": base}, pred, te))
    decisions.append(
        record(
            {"fold": k, "method": it.SHUFFLE, "seed": 0}, ref[it.SHUFFLE].to_numpy(), te
        )
    )
    raw = table(old.data.filename(k, 1, False))
    train = raw.loc[raw.training, FEATURES].to_numpy()
    u = v[FEATURES].to_numpy()
    channels = []
    for j, name in enumerate(FEATURES):
        for kind, vals in [("raw", u[:, j]), ("rank", z[:, j])]:
            channels.append(
                record(
                    {
                        "fold": k,
                        "channel": name,
                        "scale": kind,
                        "above": int((u[:, j] > train[:, j].max()).sum()),
                        "below": int((u[:, j] < train[:, j].min()).sum()),
                        "n": len(z),
                        "distinct": len(np.unique(vals)),
                    },
                    vals,
                    te,
                )
            )
    dom = dominance(z).assign(fold=k, idx=te, key=v.key)
    return pd.DataFrame(rows), pd.DataFrame(decisions), pd.DataFrame(channels), dom


OUTPUTS = ["rules.csv.gz", "selected.csv", "channels.csv", "dominance.csv.gz"]


def receipt():
    files = [
        HERE / "CHOICE_PLAN.md",
        HERE / "choice_replay.py",
        old.P / "lock.json",
    ] + [P / f for f in OUTPUTS]
    return {str(f.relative_to(HERE)): stamp(f) for f in files}


def run(check):
    t, study, _, labels = old.data.frozen()
    if old.receipt() != json.loads(
        (old.P / "lock.json").read_text()
    ) or old.cf.receipt() != json.loads((old.data.P / "lock.json").read_text()):
        raise ValueError("Different samples")
    scores = table(old.P / "scores.csv.gz")
    log = table(old.P / "training.csv")
    v = [policy(t, study, labels, k, log, scores) for k in range(4)]
    for path, a in zip(OUTPUTS, zip(*v, strict=True), strict=True):
        save(P / path, pd.concat(a, ignore_index=True), check)
    save(P / "lock.json", receipt(), check)
    print(D, len(v), len(v[0][0]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
