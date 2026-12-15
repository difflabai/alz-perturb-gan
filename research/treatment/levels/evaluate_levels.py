"""Unmask the registered readings and compare prediction and ranking errors."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from models import (
    ARCHIVE,
    BEST,
    HERE,
    PRIMARY,
    REPEAT,
    RIDGE,
    ROUND,
    digest,
    one_per_drug,
)
from prepare import packed


def unmask():
    m = json.loads((HERE / "freeze.json").read_text())
    if m["picks"] != digest(ROUND / "picks.json") or any(
        digest(HERE / f) != v for f, v in m["inputs"].items()
    ):
        raise ValueError("Frozen files changed")
    picks = json.loads((ROUND / "picks.json").read_text())
    p = pd.read_csv(HERE / "predictions.csv.gz", float_precision="round_trip")
    t = p[p.role == "listed"].copy()
    q = p[p.role == "query"]
    observed = pd.read_csv(
        ARCHIVE / "concentrations.csv", float_precision="round_trip"
    ).rename(columns={"pert_dose": "level"})
    available = observed[observed.level.between(0.01, 5)]
    if len(q.merge(available, on=["key", "level"])):
        raise ValueError("Query is already measured")
    d = t.merge(
        available[["key", "level", "score", "records", "observed"]],
        on=["key", "level"],
        validate="1:1",
    )
    if len(t) != len(d) or not np.isfinite(d.score).all() or not (d.observed > 0).all():
        raise ValueError("Missing held out measurement")
    selected = one_per_drug(d)
    if m["methods"] != list(picks):
        raise ValueError("Method names")
    for method, ids in picks.items():
        if (
            ids
            != selected.sort_values([method, "key"], ascending=[False, True])
            .key.head(10)
            .to_list()
        ):
            raise ValueError("Choices changed")
    return m, d, picks, selected, q


def errors(d, methods):
    diff = d[methods].subtract(d.score, axis=0).abs()
    by = diff.groupby([d.family, d.key]).mean()
    sums = by.groupby(level=0).sum()
    n = by.groupby(level=0).size().to_numpy()
    rng = np.random.default_rng(1512)
    count = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=2000)
    draws = count @ sums.to_numpy() / (count @ n)[:, None]
    return by, pd.DataFrame(draws, columns=methods)


def score():
    m, d, picks, selected, q = unmask()
    cutoff = m["cutoff"]
    answer = selected.set_index("key").score > cutoff
    take = {n: int(answer.loc[ids].sum()) for n, ids in picks.items()}
    labels = (
        answer.rename_axis("id")
        .map({True: "pass", False: "fail"})
        .rename("outcome")
        .reset_index()
    )
    out = {ROUND / "outcomes.csv": labels.to_csv(index=False).encode()}
    chosen = selected[
        ["key", "name", "family", "level", "peak", "score", "records", "observed"]
    ].copy()
    chosen["in_range"] = np.where(
        chosen.peak.isna(),
        "unknown",
        np.where(chosen.level <= chosen.peak, "yes", "no"),
    )
    out[HERE / "choices.csv"] = chosen.to_csv(
        index=False, float_format="%.17g"
    ).encode()
    methods = m["methods"]
    rows = []
    pairs = []
    within = d[d.level <= d.peak]
    for label, t in (("all", d), ("within peak", within)):
        if t.empty:
            continue
        by, draws = errors(t, methods)
        for name in methods:
            low, high = np.percentile(draws[name], [2.5, 97.5])
            r = (
                spearmanr(t.score, t[name])[0]
                if t[name].nunique() > 1 and t.score.nunique() > 1
                else np.nan
            )
            rows.append(
                {
                    "subset": label,
                    "method": name,
                    "drugs": len(by),
                    "families": t.family.nunique(),
                    "readings": len(t),
                    "mae": by[name].mean(),
                    "lower": low,
                    "upper": high,
                    "spearman": r,
                    "hits_in_ten": take[name] if label == "all" else None,
                }
            )
            for control in (
                BEST,
                RIDGE,
                "Copy 10 µM",
                "Mean",
                "Stack without generated cells",
            ):
                if control == name:
                    continue
                a, b = np.percentile(draws[name] - draws[control], [2.5, 97.5])
                pairs.append(
                    {
                        "subset": label,
                        "method": name,
                        "control": control,
                        "difference": (by[name] - by[control]).mean(),
                        "lower": a,
                        "upper": b,
                    }
                )
    pairs = pd.DataFrame(pairs)
    check = pairs[
        (pairs.subset == "all")
        & pairs.method.isin([PRIMARY, REPEAT])
        & pairs.control.isin([BEST, RIDGE])
    ]
    adopt = bool(
        len(check) == 4
        and (check.difference < 0).all()
        and (check.upper < 0).all()
        and min(take[PRIMARY], take[REPEAT]) >= max(take[BEST], take[RIDGE])
    )
    for f, table in (("paired", pairs), ("performance", pd.DataFrame(rows))):
        out[HERE / (f + ".csv")] = table.to_csv(
            index=False, float_format="%.12g"
        ).encode()
    out[HERE / "evaluation.csv.gz"] = packed(d)
    v = {
        "trained": m["best"],
        "adopt": adopt,
        "drugs": len(selected),
        "readings": len(d),
        "within_drugs": within.key.nunique(),
        "within": len(within),
        "positive": int(answer.sum()),
        "pairs_missing": q.key.nunique(),
        "hits_in_ten": take,
    }
    out[HERE / "results.json"] = (
        json.dumps(v, indent=2, ensure_ascii=False) + "\n"
    ).encode()
    return out, v


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    files, v = score()
    for path, raw in files.items():
        if args.check:
            if path.read_bytes() != raw:
                raise ValueError("Mismatch for " + path.name)
        else:
            path.write_bytes(raw)
    print(v)
