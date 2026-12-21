"""Grade the frozen rankings and keep measurement coverage and assay concerns separate."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import context_score as old
    import expanded_rank as r
    import inverse_eval as source
    from expanded_rank import HERE, MAIN, ROOT, D, K, P, emit, read, stamp
require_local(r, old, source)
if old.r is not r.c or source.SEED != r.e.SEED:
    raise ValueError("Wrong protocol")


def facts():
    data = old.observations()
    ref = read(HERE / "inverse/coverage.csv")
    a = data.merge(
        ref[["key", "status", "name", "near", "outcome", "flag", "strict"]].rename(
            columns={"status": "old_output"}
        ),
        on=["key", "name", "near", "outcome", "flag", "strict"],
        validate="1:1",
    )
    if len(a) != len(data):
        raise ValueError("Unmatched labels")
    if D == "alz":
        t = read(r.c.WIDE / "first_calls.csv")
        a = a.merge(
            t[t.direction.eq("A first")][["key", "tau_alone"]], on="key", validate="1:1"
        )
    a["in_output"] = a.old_output.eq("Mapped")
    return a


def add_lab(t, data):
    if D != "alz":
        return t
    # Report as a distinct assay-cost comparator. Both columns use part of the endpoint.
    extra = []
    for tag, z in t[t.method.eq(MAIN) & t.fraction.eq(1)].groupby("panel"):
        q = z.set_index("key", drop=False)
        q.index.name = None
        label = data.set_index("key").loc[q.index]
        tests = {
            "First lab reading": label.first_measurement_margin,
            "First tau alone": label.tau_alone,
        }
        u = r.before.selected(q, tests, tag, K)
        u["measured"] = q.loc[u.key, "measured"].to_numpy()
        extra.append(u)
    return pd.concat([t, *extra], ignore_index=True)


def labeled(t, data):
    q = t.merge(data, on=["key", "id", "name", "family"], how="left", validate="m:1")
    if (
        len(q) != len(t)
        or not q.outcome.isin(source.STATUS).all()
        or not q.measured.eq(q.near).all()
        or not q.loc[q.panel.str.startswith("strict"), "strict"].all()
        or not q.loc[q.panel.str.endswith("near"), "near"].all()
    ):
        raise ValueError("Mismatched RNA or lab labels")
    return q


def metrics(t):
    rows = []
    gaps = []
    for (panel, frac), part in t.groupby(["panel", "fraction"]):
        first = part[part.method.eq(MAIN)]
        for method, group in part.groupby("method"):
            if not (
                set(group.key) == set(first.key)
                and group.key.is_unique
                and sorted(group["rank"]) == list(range(1, len(group) + 1))
            ):
                raise ValueError("Mismatched rankings")
            ordered = group.sort_values("rank")
            known = (
                ordered.loc[ordered.outcome != "unknown", "outcome"]
                .eq("pass")
                .to_numpy()
            )
            ap = (
                (known * np.cumsum(known) / np.arange(1, len(known) + 1)).sum()
                / known.sum()
                if known.any()
                else np.nan
            )
            for k in [5, 10]:
                where = {"panel": panel, "fraction": frac, "method": method, "k": k}
                a = ordered.head(k)
                extra = {}
                if D == "alz":
                    extra = {
                        "later_known": a.later.notna().sum(),
                        "later_hits": a.later.eq(1).sum(),
                    }
                rows.append(
                    dict(
                        **where,
                        **source.summary(group, k),
                        measured=a.measured.sum(),
                        previous_output=a.in_output.sum(),
                        new_hits=(~a.in_output & a.outcome.eq("pass")).sum(),
                        ap=ap,
                        **extra,
                    )
                )
                if frac == 1:
                    gaps.append(
                        dict(**where, **source.compare(first[first["rank"] <= k], a))
                    )
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def decision(table, gaps):
    a = table[(table.panel == "all") & table.fraction.eq(1) & table.k.eq(K)].set_index(
        "method", verify_integrity=True
    )
    b = gaps[(gaps.panel == "all") & gaps.k.eq(K)].set_index(
        "method", verify_integrity=True
    )
    tests = {}
    for name in r.CONTROLS:
        tests[name] = {
            "extra": bool(b.at[name, "worst"] >= 2),
            "families": bool(a.at[MAIN, "families"] >= a.at[name, "families"]),
            "flags": bool(a.at[MAIN, "adverse"] <= a.at[name, "adverse"]),
            "interval": bool(b.at[name, "lower"] > 0),
        }
    matched = gaps[gaps.panel.eq("near") & gaps.k.eq(K) & gaps.method.eq(r.EARLIER)]
    tie = bool(matched.gain.item() >= 0)
    return {
        "retest": tie and all(all(item.values()) for item in tests.values()),
        "near": tie,
        "criteria": tests,
    }


def run(check):
    t = r.frozen()
    data = facts()
    scored = labeled(add_lab(t, data), data)
    tab, gaps = metrics(scored)
    gate = decision(tab, gaps)
    files = [
        r.LOCK,
        HERE / "expanded_eval.py",
        HERE / "inverse_eval.py",
        HERE / "context_score.py",
        HERE / "inverse/coverage.csv",
        ROOT.parent / "score.py",
        r.c.WIDE / "outcomes.csv",
    ]
    if D == "alz":
        files.append(r.c.WIDE / "first_calls.csv")
    for panel in r.PANELS:
        out = r.path(panel) / "outcomes.csv"
        truth = (
            scored[scored.panel.eq(panel)][["id", "outcome"]]
            .drop_duplicates()
            .sort_values("id")
        )
        if not truth.id.is_unique:
            raise ValueError("Conflicting labels")
        emit(out, truth, check)
        files.append(out)
        primary = tab[tab.panel.eq(panel) & tab.fraction.eq(1) & tab.k.eq(K)].set_index(
            "method", verify_integrity=True
        )
        for row in source.common.score(
            r.before.picks(t, panel), source.common.read_outcomes(out)
        ):
            a = primary.loc[row["method"]]
            if (a.slots, a.hits, a.unknown) != (
                row["budget"],
                row["hits"],
                row["unresolved"],
            ):
                raise ValueError("Score mismatch")
    pieces = scored[scored.fraction.eq(1)]
    panels = pieces[pieces.method.eq(MAIN) & pieces.panel.eq("all")].copy()
    panels["target"] = panels.outcome.eq("pass").astype(int)
    cover = (
        panels.groupby(["in_output", "measured"])
        .agg(n=("key", "size"), hits=("target", "sum"), flags=("flag", "sum"))
        .reset_index()
    )
    for file, values in [
        ("results.csv", tab),
        ("paired.csv", gaps),
        ("coverage.csv", cover),
        ("decision.json", gate),
        ("first_ten.csv.gz", pieces[pieces["rank"] <= 10]),
        ("signals.csv.gz", pieces[pieces.outcome.eq("pass")]),
    ]:
        dest = P / file
        emit(dest, values, check)
        files.append(dest)
    emit(
        P / "evaluation.json",
        {str(f.relative_to(ROOT.parent)): stamp(f) for f in files},
        check,
    )
    print("Graded", len(tab), "comparisons", D, "retest", gate["retest"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
