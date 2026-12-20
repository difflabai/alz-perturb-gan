"""Uncertain tests keep their slots. A shared inconclusive submission cancels in paired bounds."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

import family_metrics as fm
import recheck_fit as fit
from recheck_read import HEAD, NO, OPEN, YES, D, P, ids, save, stamp, table
from three_fit import method
from three_search import BASE, LOCAL, PG, RANDOM

CORE = [HEAD[0], fit.SMALL, fit.LOG, fit.RIDGE, fit.RF, BASE, RANDOM, LOCAL]
OTHER = [method(k) for k in fit.ARMS if k not in ("All", "Shuffled")]
N = 10000
K = 5


def pairs(x):
    y = x.result.to_numpy()
    a, b = np.flatnonzero(y == YES), np.flatnonzero(y == NO)
    g, f = x.fold.to_numpy(), x.family.to_numpy()
    i, j = np.where((g[a, None] == g[b]) & (f[a, None] != f[b]))
    return a[i], b[j]


def draw_bounds(x, rank, main):
    """Worst gain gives every new unknown choice to the comparator, once per key."""
    labels = x.result.to_numpy()
    win = (labels[rank] == YES).sum(0)
    unresolved = (labels[rank] == OPEN).sum(0)
    both = np.isin(rank, rank[:, main])
    shared = ((labels[rank] == OPEN) & both).sum(0)
    gain = win[main] - win
    return {
        "hits": win,
        "unknown": unresolved,
        "failed": len(rank) - win - unresolved,
        "upper": win + unresolved,
        "overlap": both.sum(0),
        "common_open": shared,
        "extra": gain,
        "worst": gain - unresolved + shared,
        "best": gain + unresolved[main] - shared,
    }


def intervals(x, ranks, pairdata, j, n):
    counts, id = fm.resamples(x, "family", True, n, 20261220)
    hits, ok = fm.weighted_hits(counts, id, x.result.eq(YES).to_numpy(), ranks, K)
    delta = hits[ok]
    if not len(delta):
        raise ValueError("No valid resample")
    a = {"draws": len(delta)}
    a["hits_low"], a["hits_high"] = np.quantile(delta, [0.025, 0.975], axis=0)
    a["gain_low"], a["gain_high"] = np.quantile(
        delta[:, [j]] - delta, [0.025, 0.975], axis=0
    )
    i, k, credits = pairdata
    if len(i):
        b = fm.weighted_order(counts, id, i, k, credits)
        b = b[np.isfinite(b).all(1)]
        if len(b):
            a["order_low"], a["order_high"] = np.quantile(b, [0.025, 0.975], axis=0)
            a["order_gain_low"], a["order_gain_high"] = np.quantile(
                b[:, [j]] - b, [0.025, 0.975], axis=0
            )
            a["pair_draws"] = len(b)
    return pd.DataFrame(a)


def evaluate(x, z, c, part, frac, n=N):
    labels = fit.rules(z)
    if (
        not np.array_equal(x.key, z.key)
        or not np.array_equal(x.fold, z.fold)
        or not x.result.isin([YES, NO, OPEN]).all()
    ):
        raise ValueError("Different keys")
    j = labels.index(PG)
    scores = z[labels].to_numpy(float)
    ranks = list(fm.ordered(x, scores, K))
    idx = np.vstack([a[:K] for k, a in ranks])
    if part == "Full":
        fm.check_selected(x, labels, idx, c)
    a, b = pairs(x)
    credits = (1 + np.sign(scores[a] - scores[b])) / 2
    dist = np.ones(1)
    groups = []
    truth = x.result.eq(YES).to_numpy()
    open_ = x.result.eq(OPEN).to_numpy()
    expected = 0.0
    for k, r in ranks:
        available = r[:, 0]
        m = truth[available].sum()
        expected += m * K / len(available)
        dist = np.convolve(dist, hypergeom.pmf(np.arange(K + 1), len(available), m, K))
        keep = x.fold.to_numpy()[a] == k
        tied = (
            scores[r, np.arange(len(labels))]
            == scores[r[K - 1], np.arange(len(labels))]
        )
        groups.append(
            pd.DataFrame(
                dict(
                    fold=k,
                    rule=labels,
                    n=len(available),
                    positive=m,
                    inconclusive=open_[available].sum(),
                    budget=K,
                    **draw_bounds(x, r[:K], j),
                    tied=tied.sum(0),
                    places=tied[:K].sum(0),
                    spanning=tied[K:].any(0),
                    pairs=keep.sum(),
                    order=credits[keep].mean(0) if keep.any() else np.nan,
                )
            )
        )
    groups = pd.concat(groups, ignore_index=True)
    fam = x.family.to_numpy()
    win = draw_bounds(x, idx, j)
    counts = np.array([len(set(fam[ii[truth[ii]]])) for ii in idx.T])
    df = pd.DataFrame(
        dict(
            rule=labels,
            n=len(x),
            families=x.family.nunique(),
            positive=int(truth.sum()),
            inconclusive=int(open_.sum()),
            negative=int((~truth & ~open_).sum()),
            positive_families=x.family[truth].nunique(),
            budget=len(idx),
            **win,
            expected=expected,
            tail=np.cumsum(dist[::-1])[::-1][win["hits"]],
            hit_families=counts,
            extra_families=counts[j] - counts,
            selected_families=[len(set(fam[ii])) for ii in idx.T],
            groups_tied=groups.groupby("rule")
            .spanning.sum()
            .reindex(labels)
            .to_numpy(),
            pairs=len(a),
            order=credits.mean(0) if len(a) else np.nan,
            first_and_later=(x["first"].eq(YES).to_numpy()[idx] & truth[idx]).sum(0),
            revised_and_later=(x.revised.eq(YES).to_numpy()[idx] & truth[idx]).sum(0),
        )
    )
    if part == "Full" and frac == 1:
        df = pd.concat([df, intervals(x, ranks, (a, b, credits), j, n)], axis=1)
    meta = {"subset": part, "fraction": frac}
    return df.assign(**meta), groups.assign(**meta)


def decision(q):
    v = q[q.subset.eq("Full") & q.fraction.eq(1)].set_index("rule")
    b = v.loc[CORE + OTHER].reset_index()
    b["met"] = (
        (b.extra >= 2) & (b.gain_low > 0) & (b.extra_families >= 0) & (b.worst > 0)
    )
    return b, {
        "core": CORE,
        "advance": bool(b[b.rule.isin(CORE)].met.all()),
        "by_comparison": {k: bool(m) for k, m in zip(b.rule, b.met, strict=True)},
        "hits": int(v.at[PG, "hits"]),
        "unknown": int(v.at[PG, "unknown"]),
    }


def merged(t, q, x, y):
    z = t.merge(x, on=["sid", "cid"], validate="1:1", sort=False).merge(
        y, on=["sid", "cid"], validate="1:1", sort=False
    )
    z = z.merge(
        q[
            [
                "key",
                "missing",
                "lossless",
                "connectivity_seen",
                "neural_known",
                "published_collision",
            ]
        ],
        validate="1:1",
        on="key",
        sort=False,
    )
    if not z.key.equals(t.key) or not z.sid.equals(t.sid):
        raise ValueError("Sample mapping")
    return z


def subsets(x):
    keep = ~x.connectivity_seen & x.missing.eq(0)
    return {
        "Full": x.key.notna(),
        "Resolved": x.result.ne(OPEN),
        "First": x["first"].eq(YES),
        "Recorded duplicates": x.revised.eq(YES),
        "No prior network match": keep,
        "Largest removed": x.family.ne(x.family.value_counts().idxmax()),
        "Known tokens": x.missing.eq(0),
    }


def materials(t):
    u = table(P / "materials.csv.gz", dtype={"cid": str})
    f = table(P / "first.csv.gz", dtype={"cid": str})
    y = table(P / "answers.csv", dtype={"cid": str})
    b = table(P / "later.csv.gz")
    b = b.pivot(
        index="sid",
        columns="aid",
        values=["call", "qualifier", "concentration", "activity", "phenotype"],
    )
    b.columns = [str(i) + "_" + k for k, i in b.columns]
    u = u.merge(f.drop(columns=["first"]), on=["sid", "cid"], validate="1:1").merge(
        y, on=["sid", "cid"], validate="1:1"
    )
    u = u.merge(b, on="sid", validate="1:1")
    if not np.array_equal(u.sid, ids.frozen().sid) or set(u.sid[u.include]) != set(
        t.sid
    ):
        raise ValueError("Wrong material")
    u["disagreement"] = u.groupby("key").result.transform("nunique").gt(1)
    u["joint"] = [
        ids.calls.require([a, b]) for a, b in zip(u["first"], u.result, strict=True)
    ]
    u["updated_joint"] = [
        ids.calls.require([a, b]) for a, b in zip(u.revised, u.result, strict=True)
    ]
    return u


def grading(t, x, z, c):
    results = []
    coverage = []
    for name, keep in subsets(x).items():
        u = x[keep].reset_index(drop=True)
        count = u.fold.value_counts().reindex(range(4), fill_value=0)
        eligible = bool(count.min() >= K)
        coverage.append(
            dict(
                subset=name,
                n=len(u),
                families=u.family.nunique(),
                possible=eligible,
                positive=int(u.result.eq(YES).sum()),
                unknown=int(u.result.eq(OPEN).sum()),
                **{"group" + str(k): int(m) for k, m in count.items()},
            )
        )
        if not eligible:
            continue
        for f in fit.FRAC if name == "Full" else [1.0]:
            scores = z[z.fraction.eq(f) & z.key.isin(u.key)].reset_index(drop=True)
            results.append(evaluate(u, scores, c[c.fraction.eq(f)], name, f))
    data, groups = [pd.concat(q, ignore_index=True) for q in zip(*results, strict=True)]
    return data, groups, pd.DataFrame(coverage)


def run(check):
    t, q, a, y, z, c = fit.frozen()
    x = merged(t, q, a, y)
    u = materials(t)
    b, g, h = grading(t, x, z, c)
    picks = c.merge(x, on=["key", "fold"], validate="m:1")
    if len(picks) != len(c):
        raise ValueError("Incomplete selection")
    tests, act = decision(b)
    act["inputs"] = stamp(P / "lock.json")
    tag = fit.identifier(t)
    outs = pd.DataFrame({"id": tag, "outcome": x.result})
    raw = table(P / "raw.csv.gz")
    coverage = raw.groupby("fraction")[fit.FEATURES + fit.ADDED].count().reset_index()
    for dest, rows in [
        ("subsets.csv", h),
        ("orders.csv.gz", b),
        ("groups.csv.gz", g),
        ("tests.csv", tests),
        ("network_coverage.csv", coverage),
        ("results.csv.gz", u),
        ("chosen.csv.gz", picks),
        ("decision.json", act),
        (fit.ROUND / "outcomes.csv", outs),
    ]:
        save(P / dest, rows, check)
    print(D, act["advance"], act["hits"], act["unknown"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
