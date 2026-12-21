"""Aggregate held picks without reading held grades."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import signed_fit as fit
    from signed_fit import HERE, D, it, old, save, sg, stamp, table
require_local(fit, old, it, sg)
P = HERE / "agreement"
ROUND = HERE.parents[1] / "rounds/2026-12-21-agreement"
MAIN = it.PG
RAW = "Signed winner"
INITIAL = "Initial agreement"
PICKS = [f"pick{i + 1}" for i in range(sg.PER)]
SHUFFLED = "Shuffled change"
FILES = ["scores.csv.gz", "choices.csv.gz", "additional.csv.gz", "support.csv"]


def slot(a):
    return MAIN if a == it.PG else a + " change"


def tally(p, ix, starting=False):
    if starting:
        if (
            len(p) != 64
            or p.seed.ne(0).any()
            or p["round"].ne(0).any()
            or p.draw.nunique() != 64
        ):
            raise ValueError("Starting lists")
    elif (
        len(p) != 192
        or set(p.seed) != set(sg.m.SEEDS)
        or set(p["round"]) != {1, 2, 3, 4}
        or set(p.draw) != set(range(24))
        or p.duplicated(["seed", "round", "draw"]).any()
    ):
        raise ValueError("Incomplete proposal lists")
    picks = p[PICKS].to_numpy()
    if (
        not np.issubdtype(picks.dtype, np.integer)
        or not np.isin(picks, ix).all()
        or (np.diff(np.sort(picks), axis=1) == 0).any()
    ):
        raise ValueError("Proposals outside group or duplicate picks")
    x = p.melt(["seed", "round"], PICKS, value_name="idx")
    x["points"] = x.variable.map(dict(zip(PICKS, range(5, 0, -1), strict=True)))
    out = x.groupby("idx").agg(
        votes=("points", "size"),
        points=("points", "sum"),
        seeds=("seed", "nunique"),
        rounds=("round", "nunique"),
    )
    out = out.reindex(ix, fill_value=0)
    if (
        out.votes.sum() != len(p) * 5
        or out.points.sum() != len(p) * 15
        or (out.votes > len(p)).any()
    ):
        raise ValueError("Inconsistent support")
    return out


def order(stats, score, mask):
    if (
        not stats.index.is_unique
        or not score.index.equals(stats.index)
        or not np.isfinite(score).all()
        or not np.all(np.diff(stats.index) > 0)
        or len(score) < 5
    ):
        raise ValueError("Scores not ordered by unique key")

    def sort(*cols):
        return (
            stats.assign(score=score, key=stats.index)
            .sort_values(
                [*cols, "score", "key"], ascending=[False] * (len(cols) + 1) + [True]
            )
            .index.tolist()
        )

    base = sort()
    votes = sort("votes", "points")
    points = sort("points", "votes")
    novel = [
        i
        for i in votes
        if i not in mask and i not in base[:5] and stats.votes.at[i] > 0
    ]
    keep = base.copy()
    if novel:
        keep.insert(4, keep.pop(keep.index(novel[0])))
    return base, votes, points, keep, novel


def transform(ix, order):
    if len(ix) != len(order) or set(ix) != set(order):
        raise ValueError("Not a permutation")
    return pd.Series(range(len(ix), 0, -1), index=order).loc[ix].to_numpy()


def runfold(q, p, k, sh, extra, rows):
    ix = q.index[q.fold.eq(k)]
    if not q.key.is_monotonic_increasing or not q.key.is_unique:
        raise ValueError("Unsorted keys")
    b = p[p.method.eq(it.BASE)]
    initial = tally(b, ix, True)
    excluded = set(ix[initial.votes.gt(0)])
    if not sh:
        _, init, *_ = order(initial, q.loc[ix, it.BASE], set())
        q.loc[ix, INITIAL] = transform(ix, init)
    for name in [it.PG] if sh else sg.METHODS:
        g = p[p.method.eq(name)]
        stats = tally(g, ix)
        col = it.SHUFFLE if sh else RAW if name == it.PG else name
        base, votes, points, keep, novel = order(stats, q.loc[ix, col], excluded)
        rule = SHUFFLED if sh else slot(name)
        q.loc[ix, rule] = transform(ix, keep)
        if not sh:
            for label, permutation in [(" votes", votes), (" points", points)]:
                q.loc[ix, name + label] = transform(ix, permutation)
        meta = {
            "method": name,
            "fraction": q.fraction.iloc[0],
            "fold": k,
            "shuffled": sh,
        }
        rows.append(
            dict(
                **meta,
                start=len(excluded),
                reached=int(stats.votes.gt(0).sum()),
                eligible=len(novel),
                replaced=bool(novel),
                previous=q.key.at[base[4]],
                now=q.key.at[keep[4]],
                best_votes=int(stats.votes.at[keep[4]]) if novel else 0,
            )
        )
        for place, i in enumerate(novel, 1):
            extra.append(
                dict(
                    **meta,
                    position=place,
                    key=q.key.at[i],
                    prior=base.index(i) + 1,
                    **stats.loc[i].to_dict(),
                )
            )


def receipt():
    paths = [
        fit.P / "lock.json",
        HERE / "agreement_fit.py",
        HERE / "AGREEMENT_PLAN.md",
        *(P / n for n in FILES),
        ROUND / "round.json",
        ROUND / "picks.json",
    ]
    return {str(x.relative_to(HERE.parents[1])): stamp(x) for x in paths}


def frozen():
    if json.loads((P / "lock.json").read_bytes()) != receipt():
        raise ValueError("Choice changed")
    t, q, x, y, z, _c = fit.frozen()
    a = table(P / "scores.csv.gz")
    b, ids = old.select(t, a)
    save(P / "choices.csv.gz", b, True)
    save(ROUND / "picks.json", ids, True)
    pd.testing.assert_frame_equal(
        a[z.rename(columns={it.PG: RAW}).columns],
        z.rename(columns={it.PG: RAW}),
        check_exact=True,
    )
    return t, q, x, y, a, b


def run(check):
    t, *_, z, c = fit.frozen()
    proposals = table(fit.P / "proposals.csv.gz")
    if set(proposals.method) != {it.BASE, *sg.METHODS} or len(proposals) != 16 * (
        64 + 5 * 192
    ):
        raise ValueError("Study incomplete")
    frames = []
    extra = []
    rows = []
    for frac in old.FRAC:
        q = z[z.fraction.eq(frac)].reset_index(drop=True).rename(columns={it.PG: RAW})
        for k, f, sh in (a for j in range(4) for a in fit.data.jobs(j) if a[1] == frac):
            v = proposals.loc[
                proposals.fold.eq(k)
                & proposals.fraction.eq(f)
                & (proposals.shuffled == sh)
            ]
            runfold(q, v, k, sh, extra, rows)
        frames.append(q)
    scores = pd.concat(frames, ignore_index=True)
    choices, ids = old.select(t, scores)
    if len(ids) != len(c.rule.unique()) + 17 or len(rows) != 64:
        raise ValueError("Incomplete comparison")
    for name, v in json.loads((fit.ROUND / "picks.json").read_bytes()).items():
        if ids[RAW if name == it.PG else name] != v:
            raise ValueError("Lost an original pick")
    for file, a in zip(
        FILES, [scores, choices, pd.DataFrame(extra), pd.DataFrame(rows)], strict=True
    ):
        save(P / file, a, check)
    desc = json.loads((fit.ROUND / "round.json").read_bytes())
    desc.update(
        title="Testing a fifth choice by agreement",
        source="research/treatment/current_v17/AGREEMENT_PLAN.md",
    )
    save(ROUND / "round.json", desc, check)
    save(ROUND / "picks.json", ids, check)
    save(P / "lock.json", receipt(), check)
    print(D, len(scores), len(ids), len(extra), len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
