"""Find integer witnesses and disjunctive exclusions for a top-five linear blend."""

import argparse
import math
from functools import reduce

import numpy as np
from scipy.optimize import linprog

import attainable_verify as checkproof
from attainable_inputs import P, inputs, save


def coprime(w):
    den = reduce(math.gcd, w)
    if den == 0:
        raise ValueError("No positive coefficients")
    return [int(a) // den for a in w]


def rounded(v):
    for factor in (1_000_000, 1_000_000_000_000):
        w = np.rint(factor * np.maximum(v, 0)).astype(np.int64).tolist()
        if any(w):
            yield coprime(w)


def candidates(x, i, ids):
    """Propose a witness or a group that forces a branch. Verify before accepting."""
    diff = x[ids] - x[i]
    size = x.shape[1]
    c = np.r_[np.zeros(size), -1.0]
    eq = np.ones((1, size + 1))
    eq[0, -1] = 0
    for slacks in (np.ones(len(ids)), (ids < i).astype(float)):
        if not np.any(slacks):
            continue
        opt = linprog(
            c,
            A_ub=np.column_stack([diff, slacks]),
            b_ub=np.zeros(len(ids)),
            A_eq=eq,
            b_eq=[1.0],
            bounds=[(0, None)] * size + [(None, None)],
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1.0e-9,
                "dual_feasibility_tolerance": 1.0e-9,
            },
        )
        if not opt.success:
            continue
        for weights in rounded(opt.x[:-1]):
            yield "w", weights
        y = -opt.ineqlin.marginals
        if np.max(y) <= 0:
            continue
        for m in rounded(y / np.max(y)):
            group = [[int(j), v] for j, v in zip(ids, m, strict=True) if v]
            try:
                checkproof.conflict(x, i, group)
            except ValueError:
                continue
            yield "g", group
            return


def search(x, i, k=5, budget=3000):
    rivals = np.arange(len(x))
    d = x - x[i]
    floor = np.min(d, axis=1)
    forced = np.flatnonzero((floor > 0) | ((floor == 0) & (rivals < i)))
    removed = frozenset(forced)
    groups = [[[int(j), 1]] for j in forced[:k]]
    if len(forced) >= k:
        return {"groups": groups}
    # Prefer a witness that avoids relying on the tie order.
    unit = np.eye(x.shape[1], dtype=np.int64)
    partial = None
    for row in [np.ones(x.shape[1], dtype=int), *unit]:
        w = row.tolist()
        hits = d @ row
        if np.count_nonzero(hits >= 0) <= k:
            return {"weights": w}
        if np.count_nonzero(hits > 0) + np.count_nonzero(hits[:i] == 0) < k:
            partial = w
    if partial is not None:
        return {"weights": partial}
    if len(x) <= k:
        return {"weights": [1] * x.shape[1]}
    # Try disjoint groups before branching. Reuse every discovered conflict across subtrees.
    forced_set = set(removed) | {i}

    def blocked(exempt):
        return next((g for g in groups if all(j not in exempt for j, _ in g)), None)

    def test(ignored):
        ids = np.array(
            [j for j in range(len(x)) if j not in ignored and j != i], dtype=int
        )
        if not len(ids):
            return None, None
        for kind, z in candidates(x, i, ids):
            if kind == "w":
                if checkproof.ranking(x, i, z)[0] <= k:
                    return z, None
            else:
                groups.append(z)
                return None, z
        return None, None

    for step in range(len(removed), k):
        w, g = test(forced_set)
        if w is not None:
            return {"weights": w}
        if not g:
            break
        forced_set.update(j for j, _ in g)
    if len(groups) == k:
        return {"groups": groups}
    seen = set()

    def find(exempt):
        if exempt in seen:
            return None
        if len(seen) >= budget:
            raise RuntimeError("Search budget")
        seen.add(exempt)
        g = blocked(exempt)
        if g is None:
            w, g = test(exempt)
            if w is not None:
                return w
            if g is None:
                return None
        if len(exempt) == k - 1:
            return None
        for j, _ in sorted(g, key=lambda a: -a[1]):
            w = find(exempt | {j})
            if w is not None:
                return w
        return None

    try:
        w = find(removed)
    except RuntimeError:
        w = None
    if w is not None:
        return {"weights": w}
    if checkproof.cannot_cover([frozenset(j for j, _ in g) for g in groups], k - 1):
        return {"groups": groups}
    return {"open": True}


def run(check):
    for k, order, x, _ in inputs():
        proofs = {}
        for i, key in enumerate(order.key):
            proof = search(x, i)
            checkproof.validate(x, i, proof)
            proofs[key] = proof
        print(
            k,
            len(order),
            "open",
            sum("open" in v for v in proofs.values()),
            "max groups",
            max(len(v.get("groups", [])) for v in proofs.values()),
            flush=True,
        )
        save(P / f"proofs-{k}.json.gz", proofs, check)
    checkproof.run(check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
