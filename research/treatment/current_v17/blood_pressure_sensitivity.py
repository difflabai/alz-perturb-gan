"""Audit all secondary survey estimates after seeing the first COPD results. No new selection."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_meps as h
require_local(h)
D, P, HERE, fx, sx = h.D, h.P, h.HERE, h.fx, h.sx
METHODS = (
    "no weighting",
    "survey",
    "equal start",
    "age sex year",
    "no year",
    "trim high weights",
    "full",
)
KEY = ["first", "second", "check"]
OUTPUT = ("audit", "reweight", "refit")
LOCK = P / "audit.json"


def adjust(checks):
    expected = {(a, b, c) for a, b in h.PAIRS for c in h.ALL[1:]}
    if set(checks[KEY].itertuples(index=False, name=None)) != expected or len(
        checks
    ) != len(expected):
        raise ValueError("Expected each secondary comparison once")
    rows = checks.copy()
    ok = rows.decision.eq("comparable")
    # A numeric column mixed with suppressed cells is parsed as text.
    for k in (
        "p",
        "low",
        "high",
        "first_events",
        "second_events",
        "first_pct",
        "second_pct",
        "difference",
        "after",
        "unadjusted",
    ):
        if k in rows:
            values = pd.to_numeric(rows[k].replace("", np.nan), errors="raise")
            if not np.isfinite(values[ok]).all():
                raise ValueError("Incomplete comparable result")
            rows[k] = values
    p = rows.get("p", pd.Series("", index=rows.index)).where(ok, 1.0).astype(float)
    if not p.between(0, 1).all():
        raise ValueError("Missing probability")
    rows["across_all"] = fx.exams.holm(p.to_numpy())
    rows["available_only"] = ""
    if ok.any():
        rows.loc[ok, "available_only"] = fx.exams.holm(p[ok].to_numpy()).astype(object)
    rows.loc[~ok, "across_all"] = np.nan
    return rows


def weightings(v, mode, z, info):
    risk, y = fx.endpoint(v, mode)
    frame = v.loc[risk & y.notna()].copy()
    frame["event"] = y.loc[frame.index].astype(float) * 100
    if not sx.supported(frame):
        raise ValueError("Unsupported cells")
    for method in METHODS:
        row = sx.report(frame, mode, method)
        if method == "full":
            np.testing.assert_allclose(
                [
                    row["first_pct"],
                    row["second_pct"],
                    row["difference"],
                    row["balance"],
                ],
                [z.first_pct, z.second_pct, z.difference, z.after],
                atol=1e-9,
                rtol=0,
            )
        elif method == "survey":
            np.testing.assert_allclose(
                row["difference"], z.unadjusted, atol=1e-9, rtol=0
            )
        eff = min(row["first_effective"], row["second_effective"])
        worked = eff >= 25 and row["balance"] <= 0.15
        # Descriptive and unbalanced estimates remain visible only for diagnosing sensitivity.
        yield dict(
            **info,
            **row,
            passes_balance=bool(worked),
            same_direction=bool(row["difference"] * z.difference > 0),
        )


def omit(v, clusters, z, info, years):
    if len(set(years)) != len(years) or not set(v.year) <= set(years):
        raise ValueError("Incomplete years")
    matched = []
    for year in years:
        q = fx.estimate(v.loc[v.year != year], clusters, z.check, {"kind": "common"})
        if q["decision"] == "comparable":
            matched.append(q)
    vals = [q["difference"] for q in matched]
    # Only aggregate ranges. Never report year-level counts, events, or participant rows.
    return dict(
        **info,
        total=len(years),
        usable=len(vals),
        reversed=sum(v * z.difference <= 0 for v in vals),
        smallest=min(vals, default=""),
        largest=max(vals, default=""),
        crosses_zero=sum(q["low"] <= 0 <= q["high"] for q in matched),
    )


def extra(v, clusters, checks):
    summary = adjust(checks)
    weights = []
    refits = []
    for z in summary.loc[summary.decision == "comparable"].itertuples():
        info = {k: getattr(z, k) for k in KEY}
        g = h.split(h.pair(v, z.first, z.second), z.check)
        full = fx.estimate(g, clusters, z.check, {"kind": "common"})
        if full["decision"] != "comparable":
            raise ValueError("Missing earlier result")
        for key in ("difference", "p", "low", "high", "first_events", "second_events"):
            np.testing.assert_allclose(full[key], getattr(z, key), rtol=0, atol=1e-9)
        weights.extend(weightings(g, z.check, z, info))
        refits.append(omit(g, clusters, z, info, list(h.base.files.YEARS)))

    def output(rows):
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=KEY)

    return {"audit": summary, "reweight": output(weights), "refit": output(refits)}


def run(cache, check):
    survey = h.frozen()
    fx.verify(cache)
    people, rx, clusters = fx.inputs(cache, True)
    v = h.roster(fx.supplement(cache, people), rx)
    tables = extra(v, clusters, survey["checks"])
    for name in OUTPUT:
        if set(h.base.KEY + ["year", "age", "SDMVPSU", "SDMVSTRA"]) & set(tables[name]):
            raise ValueError("No participants")
        h.publish(P / (name + ".csv"), tables[name], check)
    files = [Path(__file__), h.RECEIPT, *(P / (k + ".csv") for k in OUTPUT)]
    h.publish(
        LOCK,
        {
            "study": D,
            "post_hoc": True,
            "files": {str(t.relative_to(HERE)): h.stamp(t) for t in files},
        },
        check,
    )
    print(
        D,
        "secondary checks",
        len(tables["audit"]),
        "assessable",
        len(tables["refit"]),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
