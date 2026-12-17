"""Evaluate historical selections and frozen common top tens. No fitting."""

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from common import HERE, emit, read
from measure import verify
from summary import levels


def outcomes(x, panel):
    chosen = read("roster.csv")
    y = chosen[chosen.panel.eq(panel)]
    d = x.set_index("id")
    rows = []
    for r in y.itertuples(index=False):
        a = d.loc[[r.id1, r.id2] if r.id2 else [r.id1]]
        assert a.dose.eq(10).all() and a.key.eq(r.key).all()
        v = a.iloc[0]
        rows.append(
            dict(
                **r._asdict(),
                name=v["name"],
                family=v.family,
                in_range=v.within,
                complete=a.eligible.all(),
                missing_before=v.result == "Too little data",
                hit=a.pass_direct.all(),
                possible=~(a.eligible & ~a.pass_direct).any(),
                left=a.direct.iloc[0],
                right=a.direct.iloc[1] if r.id2 else np.nan,
                weaker=a.direct.min() if a.eligible.all() else np.nan,
                old_replicated=v.same_replicated,
                old_hit=v.old_positive,
            )
        )
    return pd.DataFrame(rows).set_index("key").sort_index()


def evaluate(x, panel, picks, ranks):
    y = outcomes(x, panel)
    pick = picks[panel]
    methods = list(pick)
    assert y.index.is_unique
    ranks = ranks.loc[y.index]
    previous = picks["original"]
    flags = pd.DataFrame({m: y.index.isin(pick[m]) for m in methods}, index=y.index)
    assert flags.sum().eq(10).all()
    y["picked"] = flags.sum(axis=1)
    y["first_choices"] = [sum(k in previous[m] for m in methods) for k in y.index]
    assert (y.hit <= y.possible).all()
    metrics = []
    for m in methods:
        data = ranks[m].astype(float)
        rho = (
            data.corr(y.weaker, method="spearman")
            if data[y.complete].nunique() > 1
            else np.nan
        )
        for stage, keys in [("original", previous[m]), ("common", pick[m])]:
            f = y[y.index.isin(keys)]
            complete = f[f.complete]
            metrics.append(
                {
                    "panel": panel,
                    "stage": stage,
                    "method": m,
                    "roster": len(y),
                    "scored": int(y.complete.sum()),
                    "chosen": len(keys),
                    "covered": len(f),
                    "choices_scored": len(complete),
                    "missing": len(keys) - len(complete),
                    "confirmed": int(f.hit.sum()),
                    "upper": int(f.possible.sum()) + len(keys) - len(f),
                    "in_range": int(f.in_range.sum()),
                    "old_confirmed": int((f.hit & f.old_hit & f.in_range).sum()),
                    "mean_weaker": complete.weaker.mean(),
                    "rho": rho,
                }
            )
    family, labels = pd.factorize(y.family, sort=True)
    n = len(labels)
    # Draw families once. Every comparison in a panel sees the same draws.
    rng = np.random.default_rng(17122026)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=5000)[:, family]

    def interval(delta):
        return np.quantile(weights @ delta, [0.025, 0.975])

    rows = []
    for a, b in itertools.combinations(methods, 2):
        left = flags[a].to_numpy()
        right = flags[b].to_numpy()
        delta = left.astype(float) - right
        share = int(sum(left & right))
        # The outcome of a shared drug is identical even if unknown.
        lo = delta * np.where(delta >= 0, y.hit, y.possible)
        hi = delta * np.where(delta <= 0, y.hit, y.possible)
        bottom = interval(lo)[0]
        top = interval(hi)[1]
        mean = lower = upper = np.nan
        if y.complete[left | right].all():
            vec = delta * y.weaker.fillna(0).to_numpy() / 10
            mean = vec.sum()
            lower, upper = interval(vec)
        rows.append(
            {
                "panel": panel,
                "left": a,
                "right": b,
                "overlap": share,
                "low_hits": lo.sum(),
                "high_hits": hi.sum(),
                "low95": bottom,
                "high95": top,
                "mean_difference": mean,
                "low_mean95": lower,
                "high_mean95": upper,
            }
        )
    return y.reset_index(), pd.DataFrame(metrics), pd.DataFrame(rows)


def run(check):
    verify()
    x = levels()
    ranks = read("../repurpose/rankings.csv").set_index("key")
    picks = json.loads((HERE / "picks.json").read_text())
    items = [evaluate(x, p, picks, ranks) for p in ("paired", "T")]
    for name, g in zip(
        ["outcomes.csv", "methods.csv", "contrasts.csv.gz"],
        zip(*items, strict=True),
        strict=True,
    ):
        emit(name, pd.concat(g, ignore_index=True), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
