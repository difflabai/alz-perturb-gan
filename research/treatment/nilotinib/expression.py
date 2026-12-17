"""Participant-level label tests on public, already normalized measurements."""

from __future__ import annotations

import argparse
from itertools import combinations, islice
from math import comb
from pathlib import Path

import numpy as np

from samples import ARMS, audit, changes, records, study_data
from sources import save


def adjust(p):
    order = np.argsort(p)
    q = np.empty_like(p, dtype=float)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    return q


def held_out_order(gram, treatment):
    """For each split, score the two held-out people by relative squared distance.

    The difference of their scores cancels both centroid norms. Each arm's
    training sum excludes that arm's held-out person. Use the Gram matrix to
    evaluate the same refits for batches of permutations without copying RNA.
    """
    n = treatment.sum(axis=1)[0]
    m = len(gram) - n
    active = treatment @ gram
    other = gram.sum(axis=0) - active
    diag = gram.diagonal()
    diff_active = (active[:, :, None] - active[:, None, :] - diag[:, None] + gram) / (
        n - 1
    )
    diff_other = (other[:, :, None] - other[:, None, :] + diag[None, :] - gram) / (
        m - 1
    )
    delta = diff_active - diff_other
    eligible = treatment[:, :, None] * (1 - treatment[:, None, :])
    return ((delta > 1e-9) * eligible + 0.5 * (abs(delta) <= 1e-9) * eligible).sum(
        axis=(1, 2)
    )


def batches(total, n, exact, size=1536):
    if exact:
        it = combinations(range(total), n)
        while batch := list(islice(it, size)):
            z = np.zeros((len(batch), total))
            z[np.arange(len(batch))[:, None], np.array(batch)] = 1
            yield z
    else:
        rng = np.random.default_rng(17122026)
        for start in range(0, 100_000, size):
            b = min(100_000 - start, size)
            z = np.zeros((b, total))
            order = np.argsort(rng.random(z.shape), axis=1)
            z[np.arange(b)[:, None], order[:, :n]] = 1
            yield z


def test_arms(a, b):
    n, m = len(a), len(b)
    if min(n, m) < 5:
        raise ValueError("Too few participants per arm")
    x = np.vstack([a, b])
    gram = x @ x.T
    trial = np.array([[1.0] * n + [0.0] * m])
    score = held_out_order(gram, trial)[0]
    absolute = np.abs(a.mean(axis=0) - b.mean(axis=0))
    exact = comb(n + m, n) <= 250_000
    counts = np.zeros_like(absolute, dtype=int)
    hits = total = 0
    for z in batches(n + m, n, exact):
        perm = (z / n - (1 - z) / m) @ x
        counts += (np.abs(perm) >= absolute - 1e-10).sum(axis=0)
        hits += int((held_out_order(gram, z) >= score).sum())
        total += len(z)
    offset = int(not exact)
    prob = (counts + offset) / (total + offset)
    fdr = adjust(prob)
    summary = {
        "method": "exact" if exact else "random",
        "assignments": total,
        "raw_below_05": int((prob < 0.05).sum()),
        "adjusted_below_05": int((fdr < 0.05).sum()),
        "min_p": round(prob.min(), 8),
        "min_adjusted": round(fdr.min(), 8),
        "ordered": score,
        "comparisons": n * m,
        "correct_fraction": round(score / (n * m), 6),
        "order_p": round((hits + offset) / (total + offset), 8),
    }
    return summary, prob, fdr


def marginal(data, labels, visit):
    def mean(arm, t):
        return data[np.array(labels) == f"{arm}-{t}m"].mean(axis=0)

    first, second = [mean(arm, visit) - mean(arm, 0) for arm in ARMS]
    return first - second


def recover(cache):
    names, labels, features, data, within, mentioned = study_data(cache)
    matches = audit(names, labels, list(records(cache)))
    if not mentioned.issubset(features):
        raise ValueError("Check mentioned feature names")
    summaries = []
    out = []
    for month in (12, 6):
        full = marginal(data, labels, month)
        for rule in ("standard", "two_edits", "literal"):
            a, b = changes(data, matches[rule], month)
            if min(len(a), len(b)) < 5:
                continue
            summary, p, q = test_arms(a, b)
            first = a.mean(axis=0)
            second = b.mean(axis=0)
            median = np.median(a, axis=0) - np.median(b, axis=0)
            summaries.append(
                dict(
                    month=month,
                    link=rule,
                    nil_records=len(a),
                    placebo_records=len(b),
                    features=len(p),
                    **summary,
                )
            )
            for i, name in enumerate(features):
                row = {
                    "month": month,
                    "link": rule,
                    "microRNA": name,
                    "mentioned": int(name in mentioned),
                    "nil_change": first[i],
                    "placebo_change": second[i],
                    "difference": first[i] - second[i],
                    "median_difference": median[i],
                    "all_column_difference": full[i],
                    "p": p[i],
                    "adjusted": q[i],
                    "sheet_nil_12m_fdr": within[i, 1],
                    "sheet_placebo_12m_fdr": within[i, 0],
                }
                out.append(
                    {
                        k: float(f"{v:.9g}") if isinstance(v, np.floating) else v
                        for k, v in row.items()
                    }
                )
    save("rna.csv", out)
    save("separation.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    recover(parser.parse_args().cache)
