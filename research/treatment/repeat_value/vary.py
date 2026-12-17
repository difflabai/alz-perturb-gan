"""Vary which plate comes first, retaining shared plates in the second replay."""

import argparse

import numpy as np
import pandas as pd

from evaluate import FAVORITES, load, outcome
from roster import STUDY, dump

RULES = FAVORITES[:-1]
K = [*range(1, 11), 15, 20]
ALL = "Every positive"


def rank_cdf(prob):
    # Convolve Bernoulli variables. The coefficient of x^j in the product
    # is the probability that exactly j other medicines would rank higher.
    result = np.ones(1)
    for p in prob:
        if p < 0 or p > 1:
            raise ValueError("probability")
        if p > 0:
            result = np.convolve(result, [1 - p, p])
    return np.cumsum(result)


def independent(z):
    good = z[z.hit.eq(1)].copy()
    good["weight_first"] = 1 / good.plates
    good["both"] = good.weight_first * good.next_hit
    good["clear"] = good.both * good.growth.eq("clear")
    good["warning"] = good.both * good.growth.eq("warning")
    stats = good[["weight_first", "both", "clear", "warning"]].to_numpy()
    allpos = stats.sum(0)

    def result(rule, k, v):
        return {
            "method": rule,
            "budget": k,
            "tests": v[0],
            "available": allpos[1],
            "both": v[1],
            "clear": v[2],
            "warning": v[3],
            "missed": max(0, allpos[1] - v[1]),
            "retained": v[1] / allpos[1] if allpos[1] else np.nan,
        }

    rows = [result(ALL, 0, allpos)]
    ids, numbers = np.unique(good.key, return_inverse=True)
    weights = good.weight_first.to_numpy()
    for rule in RULES:
        scores = good[rule].to_numpy()
        table = np.zeros((len(K), 4))
        for i, j in enumerate(numbers):
            higher = (scores > scores[i]) | ((scores == scores[i]) & (numbers < j))
            p = np.bincount(numbers, weights=weights * higher, minlength=len(ids))
            p[j] = 0
            cdf = rank_cdf(np.minimum(p, 1.0))
            table += cdf[np.minimum(np.array(K) - 1, len(cdf) - 1), None] * stats[i]
        rows.extend(result(rule, k, v) for k, v in zip(K, table, strict=True))
    return pd.DataFrame(rows)


def orders(z, n, seed=171206):
    # For a shared ranking all drugs assayed on the same two plates
    # necessarily see them in the same relative order.
    labels, code = np.unique(z.rna_plate, return_inverse=True)
    rng = np.random.default_rng(seed)
    order = np.vstack([rng.permutation(len(labels)) for _ in range(n)])
    i, j = [], []
    for _, g in z.groupby("key", sort=True):
        at = g.index.to_numpy()
        ranks = order[:, code[at]]
        idx = np.argpartition(ranks, 1, axis=1)[:, :2]
        i.append(at[idx[:, 0]])
        j.append(at[idx[:, 1]])
    return np.array(i).T, np.array(j).T


def shared(z, n=5000):
    first, second = orders(z, n)
    hit = z.hit.to_numpy(dtype=bool)
    keep = hit[first]
    possible = keep & hit[second]
    totals = possible.sum(1)
    clear = possible & z.growth.eq("clear").to_numpy()[first]
    warning = possible & z.growth.eq("warning").to_numpy()[first]

    def counts(mask, rule, plan):
        seen = (mask & possible).sum(1)
        lost = totals - seen
        lo, hi = np.quantile(lost, [0.025, 0.975])
        return {
            "method": rule,
            "policy": plan,
            "orders": n,
            "tests": mask.sum(1).mean(),
            "available": totals.mean(),
            "both": seen.mean(),
            "missed": lost.mean(),
            "low": lo,
            "high": hi,
            "any_loss": (lost > 0).mean(),
            "clear": (mask & clear).sum(1).mean(),
            "warning": (mask & warning).sum(1).mean(),
            "retained": seen.sum() / totals.sum() if totals.sum() else np.nan,
        }

    result = [counts(keep, ALL, ALL)]
    for rule in RULES:
        score = z[rule].to_numpy()[first]
        rank = np.argsort(
            np.argsort(np.where(keep, -score, np.inf), axis=1, kind="stable"), axis=1
        )
        for cap, policy in [
            (10, "Up to ten"),
            ((keep.sum(1, keepdims=True) + 1) // 2, "Half"),
        ]:
            result.append(counts(keep & (rank < cap), rule, policy))
    return pd.DataFrame(result)


def run(check):
    df, _ = load()
    z = outcome(df[df.pert_dose.eq(10) & df.common], False).reset_index(drop=True)
    a = independent(z)
    b = shared(z)
    dump("expected.csv", a, check)
    dump("shuffles.csv", b, check)
    print(STUDY, a.iloc[0].available, b.iloc[0].available)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
