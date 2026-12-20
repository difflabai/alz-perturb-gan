"""Evaluate a fixed number of checks and order within study groups. Resample clusters, not pairs."""

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, rankdata


def indices(t, truth):
    family = t.family.to_numpy()
    fold = t.fold.to_numpy()
    i, j = np.flatnonzero(truth), np.flatnonzero(~truth)
    a, b = np.where((fold[i, None] == fold[j]) & (family[i, None] != family[j]))
    return i[a], j[b]


def ordered(t, x, k):
    if (
        not t.key.is_unique
        or not t.key.is_monotonic_increasing
        or len(x) != len(t)
        or not np.isfinite(x).all()
        or not t.index.equals(pd.RangeIndex(len(t)))
        or t[["key", "family", "fold"]].isna().any().any()
    ):
        raise ValueError("Keys, groups or scores changed")
    for f in sorted(set(t.fold)):
        ix = np.flatnonzero(t.fold == f)
        if len(ix) < k:
            raise ValueError("Group below capacity")
        yield f, ix[np.argsort(-x[ix], axis=0, kind="stable")]


def association(x, y):
    def norm(a):
        r = rankdata(a, axis=0)
        m = r - r.mean(axis=0)
        size = np.linalg.norm(m, axis=0)
        return np.divide(
            m, size, where=size > 0, out=np.full_like(m, np.nan, dtype=float)
        )

    return norm(y) @ norm(x)


def fixed(t, x, y, truth, labels, k=5):
    if (
        y.shape != (len(t),)
        or not np.isfinite(y).all()
        or truth.dtype != bool
        or truth.shape != y.shape
        or x.shape != (len(t), len(labels))
    ):
        raise ValueError("Invalid endpoints")
    ranks = list(ordered(t, x, k))
    i, j = indices(t, truth)
    if not len(i):
        raise ValueError("No positive versus negative comparisons")
    credits = (1 + np.sign(x[i] - x[j])) / 2
    detail = []
    chance = np.array([1.0])
    p = 0
    for f, rank in ranks:
        rows = rank[:, 0]
        positives = int(truth[rows].sum())
        chance = np.convolve(
            chance, hypergeom.pmf(np.arange(k + 1), len(rows), positives, k)
        )
        p += positives * k / len(rows)
        keep = t.fold.to_numpy()[i] == f
        detail.append(
            pd.DataFrame(
                {
                    "rule": labels,
                    "fold": f,
                    "n": len(rows),
                    "positive": positives,
                    "hits": truth[rank[:k]].sum(0),
                    "rho": association(x[rows], y[rows]),
                    "pairs": keep.sum(),
                    "correct": credits[keep].mean(0) if keep.any() else np.nan,
                }
            )
        )
    table = pd.concat(detail, ignore_index=True)
    selected = np.vstack([r[:k] for _, r in ranks])
    hits = truth[selected].sum(0)
    result = pd.DataFrame(
        {
            "rule": labels,
            "n": len(t),
            "families": t.family.nunique(),
            "positives": truth.sum(),
            "positive_families": t.family[truth].nunique(),
            "expected": p,
            "budget": len(selected),
            "hits": hits,
            "tail": np.cumsum(chance[::-1])[::-1][hits],
            "pairs": len(i),
            "correct": credits.mean(0),
            "rho": table.groupby("rule").rho.mean().loc[labels].to_numpy(),
        }
    )
    return table, result, selected, (ranks, i, j, credits)


def resamples(t, field, within, n, seed):
    groups, id = np.unique(t[field], return_inverse=True)
    if t[field].isna().any() or not len(groups):
        raise ValueError("Incomplete clusters")
    fold = t.fold.to_numpy() if within else np.zeros(len(t), int)
    counts = np.zeros((n, len(groups)), dtype=np.int32)
    seen = set()
    rng = np.random.default_rng(seed)
    for g in sorted(set(fold)):
        take = np.unique(id[fold == g])
        if not seen.isdisjoint(take):
            raise ValueError("Cluster split across strata")
        seen.update(take)
        counts[:, take] = rng.multinomial(
            len(take), np.full(len(take), 1 / len(take)), size=n
        )
    return counts, id


def weighted_hits(counts, id, truth, ranks, k):
    # Start with a prefix, expanding only when repeated zero weights exhaust it.
    hits = np.zeros((len(counts), ranks[0][1].shape[1]), int)
    ok = np.ones(len(counts), bool)
    for _, order in ranks:
        for col, rows in enumerate(order.T):
            g = id[rows]
            length = min(len(g), max(20, 3 * k))
            todo = np.arange(len(counts))
            while len(todo):
                w = counts[todo[:, None], g[None, :length]]
                used = np.minimum(k, np.cumsum(w, axis=1, dtype=np.int32))
                enough = used[:, -1] == k
                w0 = np.diff(used, axis=1, prepend=0)
                hits[todo[enough], col] += w0[enough] @ truth[rows[:length]].astype(int)
                todo = todo[~enough]
                if length == len(g):
                    ok[todo] = False
                    break
                length = min(len(g), 2 * length)
    return hits, ok


def weighted_order(counts, id, i, j, credits):
    # Aggregate repeated cluster pairs before multiplying by resampling weights.
    g = counts.shape[1]
    a, b = id[i].astype(np.int64), id[j].astype(np.int64)
    codes, idx, freq = np.unique(
        np.minimum(a, b) * g + np.maximum(a, b), return_inverse=True, return_counts=True
    )
    row, col = np.divmod(codes, g)
    compressed = np.column_stack([np.bincount(idx, weights=q) for q in credits.T])
    out = []
    for p in range(0, len(counts), 64):
        take = counts[p : p + 64]
        weight = (take[:, row] * take[:, col]).astype(float)
        total = weight @ freq
        section = np.divide(
            weight @ compressed,
            total[:, None],
            where=total[:, None] > 0,
            out=np.full((len(weight), credits.shape[1]), np.nan),
        )
        out.append(section)
    return np.vstack(out)


def uncertainty(t, truth, stats, main, field, within, n, seed, k=5):
    ranks, i, j, credits = stats
    counts, id = resamples(t, field, within, n, seed)
    hits, ok = weighted_hits(counts, id, truth, ranks, k)
    order = weighted_order(counts, id, i, j, credits)
    table = {}
    for key, values, mask in [
        ("hits", hits, ok),
        ("correct", order, np.isfinite(order).all(1)),
    ]:
        v = values[mask]
        if not len(v):
            raise ValueError("No usable resamples")
        table[key + "_draws"] = len(v)
        for tag, block in [(key, v), (key + "_gain", v[:, [main]] - v)]:
            table[tag + "_low"], table[tag + "_high"] = np.quantile(
                block, [0.025, 0.975], axis=0
            )
    return pd.DataFrame(table)


def check_selected(t, labels, selected, top):
    if (
        set(labels) != set(top.rule)
        or top.duplicated(["rule", "key"]).any()
        or len(top) != selected.size
    ):
        raise ValueError("Selection mismatch")
    for method, loc in zip(labels, selected.T, strict=True):
        u = top[top.rule == method].sort_values(["fold", "position"])
        if not np.array_equal(t.key.to_numpy()[loc], u.key):
            raise ValueError("Changed shortlist")
