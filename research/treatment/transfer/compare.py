"""Compare only locked lists, with the same unknown patient outcomes for every ranking."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from cohort import PROJECTS, folder, therapy
from transfer import METHODS, PRIMARY, SLOTS, choices, freeze, round_dir

# isort: off
from retrieve import OUTCOMES, allocate, average, leave_out, limits, save
# isort: on


def subsets(t):
    for label, frame in leave_out(t):
        if label != "covered":
            yield label, frame
    yield "different_target", t[t.target == 0]
    yield "outside_tau_training", t[~t.tau_train]
    yield "both_exclusions", t[(t.target == 0) & ~t.tau_train]


def bounds(y, a, b):
    miss = np.flatnonzero(np.isnan(y))
    if len(miss) > 5:
        raise ValueError("Unexpected number of unknowns")
    deltas = []
    for v in product([0, 1], repeat=len(miss)):
        z = y.copy()
        z[miss] = v
        deltas.append(z @ (a - b))
    pair = limits(y, a, b)
    np.testing.assert_allclose([min(deltas), max(deltas)], pair, atol=1e-12)
    return pair


def eval_scope(t, name, k, mode="outcome"):
    y = t[mode].map(OUTCOMES).to_numpy(float)
    n = len(t)
    info = {
        "subset": name,
        "label": mode,
        "n": n,
        "positive": int(sum(y == 1)),
        "negative": int(sum(y == 0)),
        "unknown": int(sum(np.isnan(y))),
        "k": k,
        "enough_slots": n >= k,
    }
    if n < k:
        return [], [], {**info, "met": False}
    scores = {m: allocate(t[m], t.parent, k) for m in METHODS}
    scores["uniform"] = (np.full(n, k / n),) * 2
    hp, sp = scores[PRIMARY]
    main_ap = average(y, t[PRIMARY])
    rows = []
    details = []
    for key, (hard, soft) in scores.items():
        lo, hi = bounds(y, hp, hard)
        sl, sh = bounds(y, sp, soft)
        ap = average(y, t[key]) if key != "uniform" else np.nan
        row = {
            **info,
            "rule": key,
            "pass": hard[y == 1].sum(),
            "fail": hard[y == 0].sum(),
            "missing": hard[np.isnan(y)].sum(),
            "tie_pass": soft[y == 1].sum(),
            "tie_unknown": soft[np.isnan(y)].sum(),
            "ap": ap,
            "ap_delta": main_ap - ap,
            "gain_min": lo,
            "gain_max": hi,
            "tie_min": sl,
            "tie_max": sh,
        }
        rows.append(row)
        if name == "all" and key != "uniform" and mode == "outcome":
            for j in range(n):
                r = t.iloc[j]
                details.append(
                    {
                        "rule": key,
                        "parent": r.parent,
                        "trial": r.trial,
                        "name": r["name"],
                        "score": r[key],
                        "chosen": int(hard[j]),
                        "tie_weight": soft[j],
                        "outcome": r.outcome,
                        "shared_target": int(r.target),
                        "assay_training": r.tau_train,
                    }
                )
    by = {r["rule"]: r for r in rows}
    controls = set(METHODS) - {PRIMARY}
    checks = {
        "more_five": min(info["positive"], info["negative"]) >= 5,
        "gain_two": all(by[m]["gain_min"] >= 2 for m in controls),
        "tie_improvement": all(by[m]["tie_min"] > 1e-10 for m in controls),
        "ap_improvement": all(by[m]["ap_delta"] > 1e-10 for m in controls),
        "beats_chance": by["uniform"]["gain_min"] > 1e-10,
        "beats_measured_and_action": all(
            by[m]["gain_min"] > 0 for m in ["measured_mix", "action"]
        ),
    }
    # Uniform reference with unresolved comparisons receiving no hit credit.
    p = hypergeom.sf(int(by[PRIMARY]["pass"]) - 1, n, info["positive"], k)
    return (
        rows,
        details,
        {
            **info,
            **checks,
            "chance_at_least_as_many_known": p,
            "met": all(checks.values()),
        },
    )


def analyze(study, write):
    root = folder(study)
    base = therapy(study)
    df = freeze(study, False)
    k = SLOTS[study]
    rd = round_dir(study)
    sel = json.loads((rd / "picks.json").read_text())
    if sel != choices(df, k):
        raise ValueError("Changed ranking")
    y = pd.read_csv(base / "adjudicated.csv", keep_default_na=False)
    z = pd.read_csv(root / "chemistry.csv", keep_default_na=False).rename(
        columns={"key": "parent"}
    )
    t = df.merge(
        y[["parent", "trial", "outcome", "first_coding"]],
        on=["parent", "trial"],
        validate="1:1",
    ).merge(z[["parent", "tau_train"]], on="parent", validate="1:1")
    if len(t) != len(df) or not t.outcome.isin(OUTCOMES).all():
        raise ValueError("Dropped outcome")
    t["strict_sensitivity"] = t.first_coding.mask(t.trial == "NCT00430300", "unknown")
    rows = []
    details = []
    gates = []
    for name, frame in subsets(t):
        for mode in ["outcome", "strict_sensitivity"] if name == "all" else ["outcome"]:
            a, b, c = eval_scope(frame, name, k, mode)
            rows += a
            details += b
            gates.append(c)
    checks = pd.DataFrame(gates)
    stringent = checks.subset != "all"
    checks["larger_test"] = (
        (checks.subset == "all")
        & checks.met
        & bool(checks.loc[stringent, "beats_measured_and_action"].eq(True).all())
    )
    summary = pd.DataFrame(rows)
    save(root / "comparison.csv", summary, write)
    ranked = pd.DataFrame(details)
    save(root / "ranks.csv", ranked, write)
    save(root / "decision.csv", checks, write)
    known = set().union(*(set(v) for v in sel.values()))
    out = (
        t[t.parent.isin(known)][["parent", "outcome"]]
        .rename(columns={"parent": "id"})
        .sort_values("id")
    )
    if set(out.id) != known:
        raise ValueError("Missing outcome")
    save(rd / "outcomes.csv", out, write)
    print(study, "larger test", checks.larger_test.any(), flush=True)
    print(
        summary.query("subset=='all' and label=='outcome'")[
            ["rule", "pass", "missing", "tie_pass", "ap", "gain_min", "gain_max"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for s in PROJECTS:
        analyze(s, args.write)
