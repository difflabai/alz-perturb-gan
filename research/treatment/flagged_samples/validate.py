"""Compare locked predictions to passing plates on held chemical families."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from comparison import (
    FRACTIONS,
    KEY,
    STUDIES,
    chosen,
    groupings,
    identifier,
    output,
    read,
    sha,
    verify,
    weights,
)

ALTS = [
    "Mean",
    "Technical",
    "Flagged",
    "Linear",
    "Best component",
    "Stack without generated",
    "Stack",
]
ROUNDS = {"copd": "2026-12-16-flag-lung", "osteo": "2026-12-16-flag-bone"}


def check_lock():
    verify("INPUTS.sha256")
    verify("TRAINING.sha256")
    for path, val in json.loads(Path("freeze.json").read_text())["hashes"].items():
        if sha(path) != val:
            raise ValueError("Prediction changed")


def bootstrap(t, errs):
    # First average concentrations within medicine. Resample whole chemistry families.
    n = t[["family", "key"]].copy()
    temp = errs.groupby([n.family, n.key]).mean()
    by = temp.groupby("family")
    size = by.size().to_numpy()
    sums = by.sum().to_numpy()
    rng = np.random.default_rng(20261216)
    draws = rng.multinomial(len(size), np.full(len(size), 1 / len(size)), size=2000)
    return (draws @ sums) / (draws @ size)[:, None]


def sample(t, methods, frac, scope, outcome):
    t = t.copy().reset_index(drop=True)
    y = t[outcome].to_numpy()
    w = weights(t)
    if len(t) == 0 or not np.isfinite(y).all():
        raise ValueError("Missing reference")
    actual = y > t.cutoff.to_numpy()
    t["pass_target"] = actual
    z = t[methods].to_numpy()
    errors = (z - y[:, None]) ** 2
    mse = np.average(errors, axis=0, weights=w)
    errs = pd.DataFrame(errors, columns=methods, index=t.index)
    dev = t.study.iloc[0]
    base = {"study": dev, "percent": frac, "scope": scope, "target": outcome}
    picked = {}
    ids = {}
    for m in methods:
        a = chosen(t, m)
        ids[m] = [identifier(row) for row in a.itertuples()]
        picked[m] = int(a.pass_target.sum())
    positive_drugs = t[actual].key.nunique()
    rows = []
    for j, m in enumerate(methods):
        selected = ids[m]
        n = z[:, j]
        co = np.corrcoef(y, n)[0, 1] if min(np.ptp(n), np.ptp(y)) > 1e-14 else np.nan
        avg = (
            average_precision_score(actual, n, sample_weight=w)
            if actual.any()
            else np.nan
        )
        pos = n > t.cutoff.to_numpy()
        rows.append(
            {
                **base,
                "method": m,
                "levels": len(t),
                "drugs": t.key.nunique(),
                "families": t.family.nunique(),
                "above": int(actual.sum()),
                "positive_drugs": positive_drugs,
                "predicted_above": int(pos.sum()),
                "shared_positive": int((pos & actual).sum()),
                "mse": mse[j],
                "vs_mean": 1 - mse[j] / mse[0],
                "vs_technical": 1 - mse[j] / mse[1],
                "correlation": co,
                "average_precision": avg,
                "budget": len(selected),
                "hits": picked[m],
                "unknown": 0,
                "same_as_raw": len(set(ids["Flagged"]) & set(selected)),
                "same_as_stack": len(
                    set(ids["Stack without generated"]) & set(selected)
                ),
            }
        )
    pairs = []
    if frac == 100:
        mat = bootstrap(t, errs)
        for alt in ALTS:
            b = methods.index(alt)
            effect = mat - mat[:, b, None]
            ci = np.quantile(effect, [0.025, 0.975], axis=0)
            for j, name in enumerate(methods):
                if name == alt:
                    continue
                pairs.append(
                    {
                        **base,
                        "method": name,
                        "reference": alt,
                        "change": mse[j] - mse[b],
                        "lower": ci[0, j],
                        "upper": ci[1, j],
                        "hit_change": picked[name] - picked[alt],
                        "common_levels": len(set(ids[name]) & set(ids[alt])),
                    }
                )
    return rows, pairs, ids


def audit_lists(d, scope, ids, t):
    expected = read("shortlists.csv.gz")
    g = expected[(expected.study == d) & expected.scope.eq(scope)]
    if set(g.method) != set(ids):
        raise ValueError("Lists")
    for label, x in g.groupby("method"):
        if ids[label] != x.sort_values("rank").id.tolist():
            raise ValueError("Reordering")
    if scope == "in range":
        file = Path("../../rounds") / ROUNDS[d] / "picks.json"
        if json.loads(file.read_text()) != ids or min(map(len, ids.values())) != 10:
            raise ValueError("Registration")


def assess(check):
    check_lock()
    ref = read("reference.csv")
    rows = []
    pairs = []
    for f in FRACTIONS:
        levels = read(f"predictions_{f}.csv.gz")
        methods = read(f"weights_{f}.csv").method.tolist()
        test = levels[levels.available.gt(0)].merge(
            ref, on=KEY + ["available"], validate="1:1", how="left"
        )
        if len(test) != len(ref[ref.study.isin(STUDIES)]) or test.direct.isna().any():
            raise ValueError("Unmatched held results")
        for d in STUDIES:
            g = test[test.study.eq(d)]
            for scope, t in groupings(g).items():
                if f != 100 and scope not in {"in range", "all"}:
                    continue
                r, b, ids = sample(t, methods, f, scope, "direct")
                rows.extend(r)
                pairs.extend(b)
                if f == 100:
                    audit_lists(d, scope, ids, t)
                    if scope == "in range":
                        outcomes = pd.DataFrame(
                            {
                                "id": [identifier(z) for z in t.itertuples()],
                                "outcome": np.where(t.above.eq(1), "pass", "fail"),
                            }
                        )
                        output(
                            "../../rounds/" + ROUNDS[d] + "/outcomes.csv",
                            outcomes.sort_values("id"),
                            check,
                        )
            if f == 100:
                for scope in ["all", "in range"]:
                    sub = groupings(g)[scope]
                    for target in ["unshared", "rest"]:
                        v = sub[sub[target].notna()].copy()
                        if v.empty:
                            continue
                        here = methods
                        if target == "rest":
                            v["First passing"] = v.initial
                            here = [*methods, "First passing"]
                        r, b, _ = sample(v, here, 100, scope, target)
                        rows.extend(r)
                        pairs.extend(b)
    table = pd.DataFrame(rows)
    output("performance.csv", table, check)
    output("intervals.csv.gz", pd.DataFrame(pairs), check)
    core = table[
        (table.percent.eq(100))
        & table.target.eq("direct")
        & table.scope.isin(["all", "in range"])
        & table.method.isin(
            [
                "Mean",
                "Technical",
                "Flagged",
                "Stack",
                "Stack without generated",
                "Precision check",
                "Precision check repeat",
            ]
        )
    ]
    output("comparison.csv", core, check)
    print(
        core[core.method.eq("Stack")][
            ["study", "scope", "levels", "positive_drugs", "vs_mean", "hits"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    assess(p.parse_args().check)
