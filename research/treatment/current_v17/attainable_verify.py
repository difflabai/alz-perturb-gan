"""Verify reachability and exclusion proofs using integer dot products, without an optimizer."""

import gzip
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from attainable_inputs import LOCK, P, inputs, receipt, save


def ranking(x, i, w):
    if (
        not isinstance(w, list)
        or len(w) != x.shape[1]
        or any(type(v) != int or v < 0 for v in w)
        or not sum(w)
    ):
        raise ValueError("Invalid weights")
    total = x.astype(object) @ np.array(w, object)
    ahead = np.sum(total > total[i])
    rank = 1 + ahead + np.sum(total[:i] == total[i])
    last = ahead + np.sum(total == total[i])
    return int(rank), int(last)


def conflict(x, i, group):
    """Check that at least one member beats row i under every permitted weight."""
    if not group or any(not isinstance(p, list) or len(p) != 2 for p in group):
        raise ValueError("Empty or malformed proof")
    ids = [p[0] for p in group]
    w = [p[1] for p in group]
    if (
        any(type(j) != int or j == i or not 0 <= j < len(x) for j in ids)
        or len(set(ids)) != len(ids)
        or any(type(v) != int or v <= 0 for v in w)
    ):
        raise ValueError("Invalid rival or coefficient")
    d = x[ids].astype(object) - x[i].astype(object)
    c = np.array(w, object) @ d
    # All ties favoring the target are possible if a zero column survives
    # and the group consists entirely of later rivals.
    if min(c) < 0 or (min(c) == 0 and min(ids) >= i):
        raise ValueError("Group cannot prove exclusion")
    return frozenset(ids)


def cannot_cover(groups, seats):
    """Is it impossible to put one or more rivals from every set in seats places?"""
    if not groups:
        return False
    order = sorted(groups, key=lambda a: (len(a), sorted(a)))
    masks = {}
    for bit, edge in enumerate(order):
        for key in edge:
            masks[key] = masks.get(key, 0) | (1 << bit)

    @lru_cache(None)
    def verify(bits, n):
        if bits == 0:
            return False
        if n == 0:
            return True
        group = order[(bits & -bits).bit_length() - 1]
        return all(verify(bits & ~masks[j], n - 1) for j in group)

    return verify((1 << len(order)) - 1, seats)


def validate(x, i, proof, k=5):
    if (
        x.ndim != 2
        or not np.issubdtype(x.dtype, np.signedinteger)
        or not 0 <= i < len(x)
        or k < 1
    ):
        raise ValueError("Expected integer scores and valid target")
    if set(proof) == {"weights"}:
        w = proof["weights"]
        pos, last = ranking(x, i, w)
        if pos > k:
            raise ValueError("Target misses the cut")
        return {
            "status": "possible",
            "position": pos,
            "tied_cut": last > k,
            "features": sum(a > 0 for a in w),
            "groups": 0,
        }
    if set(proof) == {"groups"}:
        groups = [conflict(x, i, g) for g in proof["groups"]]
        if not cannot_cover(groups, k - 1):
            raise ValueError("Insufficient exclusion proof")
        return {
            "status": "excluded",
            "position": 0,
            "tied_cut": False,
            "features": 0,
            "groups": len(groups),
        }
    if proof != {"open": True}:
        raise ValueError("Unrecognized certificate")
    return {
        "status": "open",
        "position": 0,
        "tied_cut": False,
        "features": 0,
        "groups": 0,
    }


def verify(k, order, x, n):
    if len(x) != len(order):
        raise ValueError("Missing candidate")
    proofs = json.loads(gzip.decompress((P / f"proofs-{k}.json.gz").read_bytes()))
    if len(proofs) != len(order) or set(proofs) != set(order.key):
        raise ValueError("Bad key set")
    results = []
    for i, r in enumerate(order.itertuples()):
        diff = x - x[i]
        better = np.min(diff, axis=1)
        same = np.max(diff, axis=1)
        if (
            r.strict != np.sum(better > 0)
            or r.beats != r.strict + np.sum(better[:i] == 0)
            or r.identical != np.sum((better == 0) & (same == 0)) - 1
            or k != r.fold
        ):
            raise ValueError("Individual dominance changed")
        entry = validate(x, i, proofs[r.key])
        if r.beats >= 5 and entry["status"] != "excluded":
            raise ValueError("Missing basic proof")
        results.append(
            dict(
                key=r.key,
                idx=r.Index,
                fold=k,
                row=i,
                training=n,
                strict=r.strict,
                beats=r.beats,
                **entry,
            )
        )
    return pd.DataFrame(results)


def run(check=True):
    q = pd.concat([verify(*item) for item in inputs()], ignore_index=True).sort_values(
        "idx"
    )
    if not q.key.is_unique or not np.array_equal(q.idx, np.arange(len(q))):
        raise ValueError("Incomplete panel")
    save(P / "results.csv.gz", q, check)
    save(LOCK, receipt(), check)
    print(q.groupby(["status", "tied_cut"]).size())
    return q


if __name__ == "__main__":
    run()
