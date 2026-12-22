"""Aggregate previously frozen lists. No tuning or use of trial outcomes."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import preference_rank as a
require_local(a)
f, s, r, D, K = a.f, a.s, a.r, a.D, a.K
P = a.P
OUT = P / "groups.csv"
LOCK = P / "groups.json"
SEEDS = tuple(map(str, f.SEEDS))
OPTIONS = ("rank", "votes", "rank6", "votes6")


def key(item):
    return tuple(item[k] for k in r.KEYS)


def place(values):
    x = np.round(np.asarray(values, dtype=float), 12)
    order = r.cut(x, K)
    share = np.zeros(len(x))
    for i, c in order:
        share[i] = float(c["share"])
    gap = x[None, :] - x[:, None]
    return np.stack(
        [0.5 + (gap > 0).sum(axis=1) + 0.5 * (gap == 0).sum(axis=1), share]
    ), [i for i, c in order if c["picked"]]


def sort_key(row):
    return (
        -round(float(row["agreement"]), 12),
        -round(float(row["margin"]), 12),
        int(row["proposal"]),
    )


def bank(rows, held, opps):
    roster, x, _ = held
    if len(rows) != 24 or sorted(int(k["proposal"]) for k in rows) != list(
        range(1, 25)
    ):
        raise ValueError("Expected every proposal")
    data = []
    for q in sorted(rows, key=sort_key):
        d = f.unit(np.array([float(q[t]) for t in s.FEATURES]))
        result, indices = place(x @ d)
        if q["method"] != "examples":
            predicted = "|".join(roster[j]["parent"] for j in indices)
            if opps.pop((*key(q), q["proposal"])) != predicted:
                raise ValueError("Changed shortlist")
        data.append(result)
    return np.stack(data)


def combine(stats, vote):
    rank, votes = np.round(stats, 12)
    if not vote:
        return -rank
    # Dense ranks on ordered pairs keep frequency ahead of every tie-break.
    pairs = list(zip(votes, -rank, strict=True))
    codes = {v: i for i, v in enumerate(sorted(set(pairs)))}
    return np.array([codes[v] for v in pairs], dtype=float)


def entries(meta, banks, roster):
    scope, method, step = meta
    seeds = {k: [v] for k, v in banks.items()}
    if set(banks) == set(SEEDS):
        seeds["both"] = [banks[k] for k in SEEDS]
    for run, tables in seeds.items():
        for rule in OPTIONS:
            n = 6 if rule.endswith("6") else 24
            group = r.group(scope, method + "_" + rule, run, step)
            stats = np.mean([t[:n].mean(axis=0) for t in tables], axis=0)
            for i, c in r.cut(combine(stats, rule.startswith("votes")), K):
                q = roster[i]
                yield dict(
                    **group,
                    **c,
                    parent=q["parent"],
                    name=q["name"],
                    trial=q["trial"],
                    mean_rank=r.compact(stats[0, i]),
                    selection_share=r.compact(stats[1, i]),
                )


def calculate():
    a.locked()
    held = f.make_blocks(s.locked()[0])[D]
    offers = s.read(P / "opportunities.csv")
    actual = {(*key(q), q["proposal"]): q["parents"] for q in offers}
    if len(actual) != len(offers):
        raise ValueError("Duplicated opportunity")
    grouped = defaultdict(list)
    for q in s.read(P / "proposals.csv"):
        if q["scope"] != "synthetic":
            grouped[key(q)].append(q)
    for q in s.read(P / "starts.csv"):
        if q["scope"] != "synthetic" and q["elite"] == "True":
            g = r.group(q["scope"], "examples")
            grouped[key(g)].append(
                dict(
                    **g,
                    **{k: q[k] for k in [*s.FEATURES, "agreement", "margin"]},
                    proposal=q["rank"],
                )
            )
    by_group = defaultdict(dict)
    for (scope, method, run, step), rows in grouped.items():
        by_group[scope, method, step][run] = bank(rows, held, actual)
    if actual:
        raise ValueError("Not all shortlists checked")
    return [row for g, draw in by_group.items() for row in entries(g, draw, held[0])]


def receipt():
    return {
        "held": D,
        "inputs": r.coordinates([Path(__file__), a.LOCK, a.HERE / "BATCH_PLAN.md"]),
        "predictions": s.digest(OUT),
    }


def locked():
    a.locked()
    s.store_json(LOCK, receipt(), True)
    return s.read(OUT)


def freeze(check):
    new = calculate()
    s.save(OUT, new, check)
    s.store_json(LOCK, receipt(), check)
    print(D, len(locked()) // s.COUNT[D], "pooled lists")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    freeze(cli.parse_args().check)
