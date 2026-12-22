"""Post-selection check of recall, learning and real-world limitations. Aggregate only."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_background as br
    import blood_pressure_sensitivity as s
require_local(br, s)
h, b, ex, n, fx = br.h, br.b, br.ex, br.n, br.fx
P = br.P
if h.D != "alz" or ex.STUDY != "alz":
    raise ValueError("Wrong question")
PLAN = h.HERE / "BLOOD_PRESSURE_RECALL_PLAN.md"
PAIR = ("hydrochlorothiazide", "losartan")
ADDED = ("third", "delay_minus_third", "naming", "coding")
EXTRA = "CFDAPP CFDAST CFDDPP CFDDS"
OUT = (
    "recall_tasks",
    "recall_weights",
    "recall_influence",
    "recall_sensitivity",
    "recall_panels",
)
LOCK = P / "recall.json"


def match(table, survey, check):
    t = table.loc[
        table.survey.eq(survey)
        & table["check"].eq(check)
        & table["first"].eq(PAIR[0])
        & table.second.eq(PAIR[1])
    ]
    if len(t) != 1 or t.iloc[0].decision != "comparable":
        raise ValueError("Original comparison unavailable")
    # The saved CSV also carries suppression markers for unsupported comparisons.
    row = next(t.itertuples())
    keys = ["difference", "unadjusted", "after"]
    if survey == br.HOME:
        keys.extend(["first_pct", "second_pct"])
    return row._replace(**{key: float(getattr(row, key)) for key in keys})


def confirm(row, ref):
    for key in (
        "first_n",
        "second_n",
        "difference",
        "low",
        "high",
        "p",
        "unadjusted",
        "after",
        "first_effective",
        "second_effective",
    ):
        np.testing.assert_allclose(
            float(row[key]), float(getattr(ref, key)), rtol=0, atol=1e-9
        )


def measurements(v, key):
    """Do not score records missing the main test or with an incomplete practice test."""
    if key == "delay":
        return v.y
    if key == "learning":
        return v.other
    if key == "third":
        return v.CFDCST3.where(v.complete)
    if key == "delay_minus_third":
        return (v.y - v.CFDCST3).where(v.complete)
    code, value = {"naming": ("CFDAPP", "CFDAST"), "coding": ("CFDDPP", "CFDDS")}[key]
    return v[value].where(v.complete & v[code].eq(1) & v[value].ge(0))


def subset(v, key):
    y = measurements(v, key)
    ok = v.complete & y.notna()
    return b.shared(v.assign(y=y, complete=ok), ok)


def exam_result(g, clusters):
    if min(g["first"].eq(k).sum() for k in (1, 0)) < 50:
        return {"decision": "few users"}
    return ex.check(g, clusters, "all", [])


def probabilities(df):
    if list(df.task) != ["delay", "learning", *ADDED]:
        raise ValueError("Incomplete set of recall checks")
    idx = df.task.isin(ADDED)
    ok = df.decision.eq("comparable")
    p = pd.to_numeric(df.loc[idx, "p"].where(ok, 1.0), errors="raise")
    if not p.between(0, 1).all():
        raise ValueError("Missing probability")
    df = df.copy()
    df.loc[idx, "holm_four"] = ex.holm(p.to_numpy())
    df.loc[~ok, "holm_four"] = np.nan
    return df


def recall_tasks(v, clusters, ref):
    rows = []
    for key in ("delay", "learning", *ADDED):
        frame = subset(v, key)
        row = exam_result(frame, clusters)
        if key == "delay":
            confirm(row, ref)
        if key == "learning":
            np.testing.assert_allclose(
                row["difference"], float(ref.second_measure), atol=1e-9, rtol=0
            )
        columns = [
            "decision",
            "first_n",
            "second_n",
            "first_effective",
            "second_effective",
            "first_mean",
            "second_mean",
            "before",
            "after",
            "unadjusted",
            "difference",
            "low",
            "high",
            "p",
        ]
        rows.append({"task": key, **{k: row.get(k) for k in columns}})
    if rows[2]["decision"] == "comparable" and rows[3]["decision"] == "comparable":
        np.testing.assert_allclose(
            rows[0]["difference"] - rows[2]["difference"],
            rows[3]["difference"],
            atol=1e-10,
            rtol=0,
        )
    return probabilities(pd.DataFrame(rows))


def exam_weights(g, ref):
    frame = g.loc[g.complete]
    a = frame["first"].to_numpy()
    y = frame.y.to_numpy()
    raw = ex.features(frame)
    x = ex.standard(raw)
    survey = frame.weight.to_numpy()
    for key in ("no weighting", "survey", "equal start", "full"):
        w = (
            np.ones_like(survey)
            if key in ("no weighting", "equal start")
            else survey.copy()
        )
        final = w.copy()
        if key in ("equal start", "full"):
            p = ex.score_fit(x, a, w)[1]
            final *= np.where(a, 1 - p, p)
        row = {
            "outcome": "delay",
            "method": key,
            "balance": float(ex.balance(raw, a, w, final).after.max()),
        }
        for label, k in (("first", 1), ("second", 0)):
            wt = final[a == k]
            row[label + "_value"] = np.average(y[a == k], weights=wt)
            row[label + "_effective"] = ex.effective(wt)
            row[label + "_largest_pct"] = 100 * wt.max() / wt.sum()
        row["difference"] = row["first_value"] - row["second_value"]
        if key in ("survey", "full"):
            np.testing.assert_allclose(
                row["difference"],
                float(ref.unadjusted if key == "survey" else ref.difference),
                atol=1e-9,
                rtol=0,
            )
        yield row


def range_only(rows, base):
    """No identity, subgroup count or unaccepted estimate in the output."""
    ok = [r for r in rows if r["decision"] == "comparable"]
    diff = [r["difference"] for r in ok]
    return {
        "tried": len(rows),
        "usable": len(ok),
        "low_estimate": min(diff, default=None),
        "high_estimate": max(diff, default=None),
        "reversed": sum(x * base <= 0 for x in diff),
        "covers_zero": sum(r["low"] <= 0 <= r["high"] for r in ok),
    }


def leave_cluster(g, clusters, ref):
    # Fix the original companion set. A deletion is a perturbation within this sample.
    code = g.groupby(ex.CLUSTER).ngroup()
    if code.isna().any():
        raise ValueError("Incomplete cluster data")
    checks = [
        exam_result(g.loc[~code.eq(k)], clusters) for k in code[g.complete].unique()
    ]
    threshold = lambda r: min(r["first_effective"], r["second_effective"]) >= 40
    return {
        "task": "delay",
        **range_only(checks, float(ref.difference)),
        "stronger_pass": min(float(ref.first_effective), float(ref.second_effective))
        >= 40,
        "stronger_usable": sum(
            r["decision"] == "comparable" and threshold(r) for r in checks
        ),
    }


def examine(cache, values):
    ref = match(values["background"], br.EXAM, "all")
    n.sources(cache)
    people, rx, clusters = n.select.cohorts(cache)
    sample, _ = b.roster(people, rx, True)
    with patch.dict(n.select.MODULES, {"CFQ": n.select.MODULES["CFQ"] + " " + EXTRA}):
        tests = n.select.read_module(cache, "CFQ")
    v = ex.attach(b.contrast(sample, *PAIR, n.select.KEYS), tests)
    if v.duplicated(n.select.KEYS).any():
        raise ValueError("Duplicate person")
    tasks = recall_tasks(v, clusters, ref)
    g = subset(v, "delay")
    influence = leave_cluster(g, clusters, ref)
    return tasks, list(exam_weights(g, ref)), influence


def shared(v, mode):
    g = h.split(v, mode)
    risk, y = fx.endpoint(g, mode)
    return b.shared(g, risk & y.notna())


def panel_check(v, clusters, ref):
    years = list(h.base.files.YEARS)
    if not set(v.year) <= set(years) or len(set(years)) != 16:
        raise ValueError("Unexpected start years")
    rows = []
    for year in years:
        frame = shared(v.loc[v.year.ne(year)].copy(), ref.check)
        rows.append(fx.estimate(frame, clusters, ref.check, {"kind": "background"}))
    return {"task": ref.check, **range_only(rows, float(ref.difference))}


def sensitivities(values):
    tables = values["background_checks"]
    q = tables[tables.survey.eq(br.HOME)].copy()
    expected = {(a, z, mode) for a, z in h.PAIRS for mode in (*h.ALL[1:], "separate")}
    if (
        len(q) != 90
        or set(q[["first", "second", "check"]].itertuples(index=False, name=None))
        != expected
    ):
        raise ValueError("Missing a background sensitivity")
    ok = q.decision.eq("comparable")
    p = pd.to_numeric(q.p.where(ok, 1.0), errors="raise")
    if not p.between(0, 1).all():
        raise ValueError("Missing p")
    q["holm_90"] = ex.holm(p.to_numpy())
    q.loc[~ok, "holm_90"] = np.nan
    return q[
        [
            "first",
            "second",
            "check",
            "decision",
            "difference",
            "low",
            "high",
            "p",
            "holm_90",
        ]
    ]


def household(cache, values):
    fx.verify(cache)
    people, rx, clusters = fx.inputs(cache, True)
    sample, _ = b.roster(fx.supplement(cache, people), rx, False)
    v = b.contrast(sample, *PAIR, h.base.KEY)
    weights = []
    panels = []
    for mode in ("main", "assistance", "severe"):
        ref = match(
            values["background" if mode == "main" else "background_checks"],
            br.HOME,
            mode,
        )
        g = shared(v, mode)
        row = fx.estimate(g, clusters, mode, {"kind": "background"})
        confirm(row, ref)
        for result in s.weightings(g, mode, ref, {"outcome": mode}):
            if result["method"] in (
                "no weighting",
                "survey",
                "equal start",
                "full",
                "trim high weights",
            ):
                for which in ("first", "second"):
                    result[which + "_value"] = result.pop(which + "_pct")
                weights.append(result)
        panels.append(panel_check(v, clusters, ref))
    return weights, panels


def proof():
    paths = [
        Path(__file__),
        Path(s.__file__),
        br.LOCK,
        PLAN,
        h.RECEIPT,
        n.LOCK,
        *(P / (k + ".csv") for k in OUT),
    ]
    return {
        "exploratory": True,
        "first": PAIR[0],
        "second": PAIR[1],
        "files": {str(p.relative_to(h.HERE)): h.stamp(p) for p in paths},
    }


def frozen():
    br.frozen()
    if json.loads(LOCK.read_bytes()) != proof():
        raise ValueError("Changed recall inputs")
    return {k: h.read(P / (k + ".csv")) for k in OUT}


def run(meps, cache, check):
    values = br.frozen()
    secondary = sensitivities(values)
    tasks, examrows, influence = examine(cache, values)
    print("Verified exam, tasks, exclusions and refits", flush=True)
    weights, panels = household(meps, values)
    tables = [
        tasks,
        pd.DataFrame([*examrows, *weights]),
        pd.DataFrame([influence]),
        secondary,
        pd.DataFrame(panels),
    ]
    for key, t in zip(OUT, tables, strict=True):
        if set(t) & set(
            h.base.KEY
            + n.select.KEYS
            + ex.CLUSTER
            + ["age", "year", "companions", "combo"]
        ):
            raise ValueError("No participant rows")
        h.publish(P / (key + ".csv"), t, check)
    h.publish(LOCK, proof(), check)
    print({k: len(v) for k, v in frozen().items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("meps", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
