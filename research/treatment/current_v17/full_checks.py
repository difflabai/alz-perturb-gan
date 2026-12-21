"""Attach locked trial outcomes to the decoder diagnostics. No new pass rule."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import full_sensitivity as s
    from full_sensitivity import HERE, D, F, P, publish, r, read, stamp
require_local(r, s)
FIELDS = ["panel", "pool", "state", "cut", "rule"]
FILES = ["results.csv", "changed.csv.gz", "drugs.csv", "lengths.csv"]
LOCK = F / "summary.json"


def measurements(q, keys):
    x = q[q.parent.isin(keys)].copy()
    rows = []
    for (state, cut, rule, parent), v in x.groupby(["state", "cut", "rule", "parent"]):
        if set(v.seed) != set(r.SEEDS) or len(v) != 3:
            raise ValueError("Missing seeds")
        rows.append(
            {
                "state": state,
                "cut": cut,
                "rule": rule,
                "parent": parent,
                "empty": int(v["empty"].sum()),
                "beats": int(v.beats.sum()),
                "positive": int((v.score > 0).sum()),
                "above_gap": int(v.above_gap.sum()),
                "zero": int(v.zero.sum()),
                "score": v.score.median(),
                "worst": v.score.min(),
                "best": v.score.max(),
                "advantage": (v.score - v.no_drug).median(),
            }
        )
    return pd.DataFrame(rows)


def compare(ranks, saved):
    records = []
    labels = saved[saved.method == r.MAIN].set_index(
        ["panel", "parent", "trial", "drug"], verify_integrity=True
    )
    v = ranks.join(labels[["outcome"]], on=labels.index.names, validate="m:1")
    if not v.outcome.isin(["pass", "fail", "unknown"]).all():
        raise ValueError("Lost labels")
    primary = v[v.rule == "original"].set_index(
        [*FIELDS[:-1], "parent"], verify_integrity=True
    )
    v = v.join(
        primary[["rank", "picked"]].add_prefix("base_"),
        on=primary.index.names,
        validate="m:1",
    )
    if v.base_rank.isna().any():
        raise ValueError("Unpaired comparisons")
    v["shift"] = v.base_rank - v["rank"]
    for group, z in v.groupby(FIELDS):
        if not z.parent.is_unique or not np.array_equal(
            z["rank"].to_numpy(), np.arange(1, len(z) + 1)
        ):
            raise ValueError("Drug order")
        k = z.picked.sum()
        if k <= 0 or not z.base_picked.sum() == k:
            raise ValueError("Different budgets")
        d = z.picked.astype(int) - z.base_picked.astype(int)
        known = int(d[z.outcome == "pass"].sum())
        uncertain = d[z.outcome == "unknown"].to_numpy()
        q = z[z.picked]
        records.append(
            dict(
                **dict(zip(FIELDS, group, strict=True)),
                hits=int(q.outcome.eq("pass").sum()),
                miss=int(q.outcome.eq("fail").sum()),
                unresolved=int(q.outcome.eq("unknown").sum()),
                entered="|".join(z.loc[d == 1, "drug"]),
                removed="|".join(z.loc[d == -1, "drug"]),
                minimum=known + int(np.minimum(uncertain, 0).sum()),
                maximum=known + int(np.maximum(uncertain, 0).sum()),
                overlap=int((q.base_picked).sum()),
                ordered="|".join(q.drug),
            )
        )
    return pd.DataFrame(records), v


def lengths(t, original):
    parts = []
    org = original.copy()
    org["blank"] = org.key.isin(["blank1", "blank2"])
    for c in s.CUTS:
        prefix = "short_" if c == "short" else ""
        q = org[
            [
                "key",
                "state",
                "seed",
                "blank",
                *(
                    prefix + v
                    for v in [
                        "tokens",
                        "usable",
                        "unique",
                        "duplicates",
                        "opposed",
                        "truncated",
                        "nonzero",
                    ]
                ),
            ]
        ].rename(columns=lambda k: k.removeprefix("short_"))
        g = t[t.cut.eq(c)]
        q = q.merge(
            g, on=["state", "key", "seed"], how="outer", validate="1:1", indicator=True
        )
        if not q._merge.eq("both").all() or not q.nonzero.eq(q.original).all():
            raise ValueError("Draws changed")
        for (state, blank), d in q.groupby(["state", "blank"]):
            parts.append(
                dict(
                    cut=c,
                    state=state,
                    blank=blank,
                    n=len(d),
                    capped=int(d.truncated.sum()),
                    empty=int(d.nonzero.eq(0).sum()),
                    **{
                        k + "_median": d[k].median()
                        for k in [
                            "tokens",
                            "usable",
                            "unique",
                            "duplicates",
                            "opposed",
                            "original",
                            "first",
                            "consistent",
                            "different",
                            "opposite",
                        ]
                    },
                )
            )
    return pd.DataFrame(parts)


def receipt():
    files = [
        s.STAMP,
        HERE / "full_checks.py",
        P / "sources.json",
        P / "graded.csv.gz",
        P / "responses.csv",
        *[F / n for n in FILES],
    ]
    return {str(x.relative_to(HERE)): stamp(x) for x in files}


def run(check):
    duplicate, draw, ranks, stability = s.frozen()
    actual, change = compare(ranks, read(P / "graded.csv.gz"))
    results = stability.merge(actual, on=FIELDS, validate="1:1", how="outer")
    if (
        not results.shared.eq(results.overlap).all()
        or not results.ordered.eq(results.picks).all()
        or not results.k.eq(results.hits + results.miss + results.unresolved).all()
    ):
        raise ValueError("Missing comparison")
    results = results.drop(columns=["ordered", "overlap"])
    drugs = measurements(draw, ranks.parent.unique())
    length = lengths(duplicate, read(P / "responses.csv"))
    for filename, val in zip(FILES, [results, change, drugs, length], strict=True):
        publish(F / filename, val, check)
    publish(LOCK, receipt(), check)
    print(D, len(drugs), len(results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
