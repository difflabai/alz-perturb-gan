"""Evaluate one vote per drug pair, then correct the three primary questions together."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import diabetes_events as e
    import diabetes_meps as s
    import diabetes_rank as r
require_local(e, s, r, e.math)
P, HERE, D, publish, read, stamp = r.P, r.HERE, r.D, r.publish, r.read, r.stamp
FOCUS = e.CLINICAL[0]
SUMMARY = P / "summary.json"
OUT = ("comparisons", "omissions", "directions", "accuracy")
CROSS = ("alz", "copd", "osteo")
M = {
    "alz": "Dementia Alzheimer's type",
    "copd": "Chronic obstructive pulmonary disease",
    "osteo": "Hip fracture",
}


def trial(row):
    values = [float(getattr(row, k)) for k in ("a", "n", "b", "m")]
    if not all(np.isfinite(v) and v.is_integer() for v in values):
        raise ValueError("Invalid participant counts")
    return e.math.Trial(*map(int, values))


def combine(v, kind, first, second, omitted=""):
    if v.trial.duplicated().any() or v.term.nunique() > 1:
        raise ValueError("Do not pool persons or terms")
    terms = v.loc[v.status == "complete"]
    items = [trial(row) for row in terms.itertuples()]
    exact = e.math.conditional(items)
    if exact["informative"] != v.informative.sum():
        raise ValueError("Unmatched support")
    sign = exact["direction"]
    preference = (
        first
        if sign < 0
        else second
        if sign > 0
        else "unknown"
        if not np.isfinite(sign)
        else "tie"
    )
    return dict(
        group=kind,
        first=first,
        second=second,
        omitted=omitted,
        trials=len(v),
        complete=len(items),
        missing=int((v.status == "absent").sum()),
        incomplete=int((v.status == "incomplete").sum()),
        outside=int((v.informative & ~v.previous).sum()),
        preferred=preference,
        **exact,
    )


def subsets(v):
    yield "all", *r.CLASS, v
    yield "outside previous 97", *r.CLASS, v[~v.previous]
    yield "without two short trials", *r.CLASS, v[~v.trial.isin(e.SHORT)]
    for first, second in r.PAIRS:
        yield "pair", first, second, v[(v["first"] == first) & (v["second"] == second)]


def scores(v, choices, omit=""):
    # One comparison per pair after conditioning on the randomized trial.
    g = v[v.trial != omit]
    rows = [
        combine(part, kind, a, b, omit)
        for kind, a, b, part in subsets(g)
        if kind in ("pair", "all")
    ]
    evidence = pd.DataFrame(rows)
    actual = evidence[evidence.group == "pair"][
        ["first", "second", "preferred", "informative"]
    ].rename(columns={"preferred": "observed"})
    detail = choices[choices["first"] != r.CLASS[0]].merge(
        actual, on=["first", "second"], validate="m:1"
    )
    if len(detail) != len(choices) - choices.groupby(["arm", "method"]).ngroups:
        raise ValueError("Missing pair")
    detail["omitted"] = omit
    detail["usable"] = ~detail.observed.isin(["unknown", "tie"])
    detail["correct"] = detail.usable & detail.preferred.eq(detail.observed)
    detail["tie"] = detail.usable & detail.preferred.eq("tie")
    summary = detail.groupby(["arm", "method"], as_index=False)[
        ["usable", "correct", "tie"]
    ].sum()
    summary["omitted"] = omit
    return rows[0], detail, summary


def model_gate(summary):
    wins = []
    for _, v in summary[summary.method == "balanced"].groupby("omitted", dropna=False):
        u = v.set_index("arm", verify_integrity=True).loc[list(r.BASIC)]
        if u.usable.nunique() != 1:
            raise ValueError("Unfair availability")
        wins.append(
            u.iloc[0].usable >= 3 and u.iloc[0].correct > u.iloc[1:].correct.max()
        )
    return bool(wins and all(wins))


def trial_pass(row, omitted):
    return bool(
        row["informative"] >= 3
        and row["outside"] >= 1
        and (row["high"] < 1 or row["low"] > 1)
        and len(omitted) == row["trials"]
        and all(x["direction"] == row["direction"] for x in omitted)
    )


def results(events, choices):
    comparisons = []
    for term in e.TERMS:
        q = events[events.term == term]
        for kind, a, b, part in subsets(q):
            comparisons.append(dict(term=term, **combine(part, kind, a, b)))
    main = events[events.term == FOCUS]
    grades = [scores(main, choices, omit) for omit in ["", *sorted(main.trial)]]
    full = grades[0][0]
    omissions = [row for row, _, _ in grades[1:]]
    summary = pd.concat([data for _, _, data in grades], ignore_index=True)
    data = [pd.DataFrame(comparisons), pd.DataFrame(omissions), grades[0][1], summary]
    return data, full, trial_pass(full, omissions), model_gate(summary)


def short(full, eligible, advantage, survey, omitted):
    if FOCUS != M[D]:
        raise ValueError("Wrong target")
    main = survey[survey.kind == "group"]
    if len(main) != 1:
        raise ValueError("Class comparison required")
    row = main.iloc[0]
    complete = row.decision == "comparable"
    if complete:
        exclude = omitted[omitted.kind == "group"]
        if len(exclude) != 1 or exclude.iloc[0].panels != row.panels:
            raise ValueError("Missing year checks")
        sustained = bool(
            exclude.iloc[0].stable and (float(row.low) > 0 or float(row.high) < 0)
        )
    else:
        sustained = False
    return {
        "disease": D,
        "term": FOCUS,
        "trial_p": float(full["p"]) if full["informative"] else 1.0,
        "trial_pass": bool(eligible),
        "trial_direction": int(full["direction"]) if full["informative"] else 0,
        "survey_p": float(row.p) if complete else 1.0,
        "survey_pass": sustained,
        "survey_direction": int(np.sign(float(row.difference))) if complete else 0,
        "ranking_lead": bool(advantage),
    }


def family(rows):
    x = pd.DataFrame(rows).sort_values("disease").reset_index(drop=True)
    if tuple(x.disease) != CROSS or list(x.term) != [M[k] for k in CROSS]:
        raise ValueError("Need the three primary diseases")
    for kind in ("trial", "survey"):
        if not np.isfinite(x[kind + "_p"]).all():
            raise ValueError("Missing p value")
        x[kind + "_holm"] = e.math.holm(x[kind + "_p"].to_numpy())
        if not x[kind + "_direction"].isin([-1, 0, 1]).all():
            raise ValueError("Invalid comparison")
    x["advance"] = (
        x.trial_pass
        & x.survey_pass
        & (x.trial_holm < 0.05)
        & (x.survey_holm < 0.05)
        & x.trial_direction.eq(x.survey_direction)
        & x.trial_direction.ne(0)
    )
    return x


def receipt(outcome):
    files = [
        Path(__file__),
        r.LOCK,
        e.RECEIPT,
        s.RECEIPT,
        *(P / (k + ".csv") for k in OUT),
    ]
    return {
        "outcome": outcome,
        "files": {str(p.relative_to(HERE)): stamp(p) for p in files},
    }


def run(check, peers=None):
    data, full, eligible, advantage = results(e.frozen(), r.frozen()["choices"])
    survey = s.frozen()
    report = short(full, eligible, advantage, survey["survey"], survey["omitted"])
    for k, table in zip(OUT, data, strict=True):
        publish(P / (k + ".csv"), table, check)
    publish(SUMMARY, receipt(report), check)
    print(D, report, flush=True)
    if peers:
        rows = [json.loads(p.read_bytes()) for p in [SUMMARY, *peers]]
        combined = family([v["outcome"] for v in rows])
        publish(P / "family.json", {v["outcome"]["disease"]: v for v in rows}, check)
        publish(P / "family.csv", combined, check)
    elif check and (P / "family.json").exists():
        saved = json.loads((P / "family.json").read_bytes())
        if saved[D] != receipt(report):
            raise ValueError("Outdated primary results")
        publish(P / "family.csv", family([v["outcome"] for v in saved.values()]), True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--peers", type=Path, nargs=2)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
