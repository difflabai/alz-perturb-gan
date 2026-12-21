"""Map reviewed protocol contrasts to the correct result, safety and flow groups."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import comparators_collect as col
    from comparators_rank import ADDED, HERE, D, P, publish, read, stamp
with local_imports():
    import everyday_read as old
    from everyday_read import (
        COUNT,
        LIMITS,
        NAN,
        NEGATIVE,
        POSITIVE,
        adjusted,
        arm,
        at,
        categories,
        number,
        resolve,
    )
require_local(col, old)

FILES = ["results.csv", "harms.csv", "population.csv"]
SOURCES = [
    "comparators_choices.csv",
    "comparators_read.py",
    "comparators_collect.py",
    "everyday_read.py",
]


def fold(x):
    return re.sub("[^a-z0-9]", "", x.lower())


def choices():
    t = read(P / "protocols.csv")
    c = pd.read_csv(
        HERE / "comparators_choices.csv",
        keep_default_na=False,
        dtype={
            "estimate": str,
            "p": str,
            "lower": str,
            "upper": str,
            "level": str,
            "sample": str,
            "data": str,
            "baseline": str,
        },
    )
    if not (
        t.trial.equals(c.trial)
        and c.trial.is_unique
        and c.note.ne("").all()
        and c.population.ne("").all()
    ):
        raise ValueError("Missing adjudication")
    if D == "copd" and c.smoking.eq("").any():
        raise ValueError("Smoking eligibility")
    for field in ["source", "context", "risk_link", "evidence"]:
        if not c[field].str.startswith(("https://",)).eq(c[field].ne("")).all():
            raise ValueError("Source URL")
    if not c.risk_link.ne("").equals(c.warning.ne("")):
        raise ValueError("Missing warning source")
    return c


def flow(r, sec, x):
    z = sec.get("participantFlowModule", {})
    e = x["protocolSection"]["eligibilityModule"]
    out = {
        "trial": r.trial,
        "population": r.population,
        "smoking": r.smoking,
        "sex": e.get("sex", ""),
        "min_age": e.get("minimumAge", ""),
        "max_age": e.get("maximumAge", ""),
        "context": r.context,
        "eligibility": "https://clinicaltrials.gov/study/"
        + r.trial
        + "#participation-criteria",
    }
    u = at(z["periods"], r.period) if r.period else {}
    out["period"] = u.get("title", "")
    for field, i in (("a", r.flow_a), ("b", r.flow_b)):
        g = at(z["groups"], i) if i else {}
        out["group_" + field] = g.get("title", "")
        for mark in ("STARTED", "COMPLETED"):
            values = [
                b.get("numSubjects")
                for f in u.get("milestones", [])
                if f["type"] == mark
                for b in f["achievements"]
                if b["groupId"] == g.get("id")
            ]
            if len(values) > 1:
                raise ValueError("Ambiguous flow")
            out[mark.lower() + "_" + field] = number(values[0]) if values else NAN
    return out


def get_test(r, u, ida, idb):
    e, l, h, level = map(number, (r.estimate, r.lower, r.upper, r.level))
    result = {
        "test_source": "",
        "kind": r.kind,
        "parameter": "",
        "estimate": e,
        "p": r.p,
        "lower": l,
        "upper": h,
        "level": level,
        "testing_note": "",
        "analysis_details": "",
    }
    if r.analysis:
        if r.source or r.p or np.isfinite([e, l, h, level]).any():
            raise ValueError("Two tests")
        q = at(u["analyses"], r.analysis)
        if len(q["groupIds"]) != 2 or set(q["groupIds"]) != {ida, idb}:
            raise ValueError("Different arms")
        if q.get("ciNumSides", "TWO_SIDED") != "TWO_SIDED" or q.get(
            "testedNonInferiority", False
        ):
            raise ValueError("No two-sided superiority test")
        if re.search(
            r"one[- ]sided|credible|non[- ]?inferiority margin", str(q), re.IGNORECASE
        ):
            raise ValueError("Review test")
        what = q.get("paramType", "")
        if (what == "Effect Size") != (r.kind == "standardized"):
            raise ValueError("Wrong effect scale")
        if ("ratio" in what.lower() and r.kind != "ratio") or (
            "difference" in what.lower() and r.kind != "difference"
        ):
            raise ValueError("Wrong test scale")
        result.update(
            test_source="registry",
            parameter=what,
            estimate=number(q.get("paramValue")),
            p=q.get("pValue", ""),
            lower=number(q.get("ciLowerLimit")),
            upper=number(q.get("ciUpperLimit")),
            level=number(q.get("ciPctValue")),
            testing_note=q.get("pValueComment", ""),
            analysis_details=" ".join(
                q.get(k, "")
                for k in ("estimateComment", "groupDescription", "statisticalMethod")
            ).strip(),
        )
    elif r.source:
        result.update(test_source="report")
    elif r.p or r.kind or np.isfinite([e, l, h, level]).any():
        raise ValueError("Missing source")
    if result["test_source"] and r.kind not in ("difference", "ratio", "standardized"):
        raise ValueError("Unspecified test scale")
    return result


def decision(favor, raw, z, sign):
    ratio = z["kind"] == "ratio"
    e = z["estimate"]
    if sign not in (-1, 1) or (ratio and np.isfinite(e) and e <= 0):
        raise ValueError("Sign or ratio")
    null = float(ratio)
    passed = adjusted(z["p"], z["lower"], z["upper"], z["level"], null)
    delta = (e - null) * sign if np.isfinite(e) else raw
    if np.isfinite([raw, delta]).all() and raw * delta < 0:
        raise ValueError("Direction conflict")
    if passed and (not math.isfinite(delta) or delta == 0):
        raise ValueError("No direction")
    oriented = favor * delta
    direction = (
        "unknown"
        if not math.isfinite(oriented)
        else "left"
        if oriented > 0
        else "right"
        if oriented < 0
        else "tie"
    )
    winner = direction if passed else "neither" if passed is False else "unknown"
    amount = favor * (raw if ratio or z["kind"] == "standardized" else delta)
    return {
        "direction": direction,
        "winner": winner,
        "outcome": resolve(oriented, passed),
        "difference": amount,
    }


def compare(r, m, x):
    sec = x["resultsSection"]
    u = at(sec["outcomeMeasuresModule"]["outcomeMeasures"], r.result)
    if fold(u["title"]) != fold(m.measure):
        raise ValueError("Different instrument")
    if any(
        bool(i) != bool(j) or (i and i == j)
        for i, j in [
            (r.active, r.control),
            (r.harm_drug, r.harm_control),
            (r.flow_a, r.flow_b),
        ]
    ):
        raise ValueError("Incomplete pair")
    if bool(r.period) != bool(r.flow_a):
        raise ValueError("Missing period")
    t, c = at(categories(u), r.row) if r.row else ({}, {})
    label = " ".join(v.get("title", "") for v in (t, c)).strip()
    ida, a, sa, na, la = arm(u, c, r.active)
    idb, b, sb, nb, lb = arm(u, c, r.control)
    if r.data == "KRONOS":
        q = c["measurements"][0]
        if (
            r.trial != "NCT02497001"
            or u["description"] != "Change from BGF"
            or "GFF" not in u["groups"][0]["title"]
            or q["groupId"] != u["groups"][0]["id"]
            or u["dispersionType"] != "95% Confidence Interval"
            or any(
                number(q[k]) != number(v)
                for k, v in [
                    ("value", r.estimate),
                    ("lowerLimit", r.lower),
                    ("upperLimit", r.upper),
                ]
            )
        ):
            raise ValueError("Unexpected contrast")
        # Table 67 supplies the direction and rounded rates for this contrast-only row.
        la, lb, na, nb, a, b = "BGF 320", "GFF", 639, 625, 49.7, 43.7
    elif r.data:
        raise ValueError("Unknown data rule")
    unit = r.unit
    favor = 1 if m.benefit == "higher" else -1 if m.benefit == "lower" else 0
    if not favor or unit not in (POSITIVE if favor > 0 else NEGATIVE):
        raise ValueError("Wrong scale")
    na0, nb0 = na, nb
    if r.visit_n:
        na, nb = map(int, r.visit_n.split("/"))
        if min(na, nb) < 1 or na > na0 or nb > nb0:
            raise ValueError("Bad visit count")
    if unit in COUNT and np.isfinite([a, b]).all():
        if any(not 0 <= k <= n or int(k) != k or n <= 0 for k, n in [(a, na), (b, nb)]):
            raise ValueError("Counts")
        raw = 100 * (a / na - b / nb)
    else:
        raw = a - b
    z = get_test(r, u, ida, idb)
    dec = decision(favor, raw, z, r.sign)
    n0, s0, n1, s1, sd = old.baseline(r._replace(source=r.evidence or r.source), sec, u)
    rule, lo, hi, ni, nj = old.interval(r, u, a, b, na, nb, sa, sb, unit)
    value = dec["difference"]
    if unit in ("FAQ", "ADL", "loss"):
        value /= sd
    if unit not in LIMITS:
        value = NAN
    large = (
        "unknown"
        if not math.isfinite(value)
        else "yes"
        if value >= LIMITS[unit]
        else "no"
    )
    risk = old.harms(r, sec)
    if r.safety_scope != "matched":
        risk["missing_safety"] = "|".join(
            filter(None, [risk["missing_safety"], r.safety_scope])
        )
    risk.update(
        trial=r.trial,
        drug=m.left,
        warning=r.warning,
        source=r.risk_link,
        scope=r.safety_scope,
    )
    result = dict(
        trial=r.trial,
        design=m.design,
        drug=m.left,
        right=m.right,
        parent=m.parent,
        against=m.against,
        previous=m.previous,
        other_review=m.other_review,
        enrolled=m.enrolled,
        arms=m.arms,
        visit=m.visit,
        planned=m.scheduled,
        reported=u.get("timeFrame", ""),
        question=m.note,
        measure=m.measure,
        result_type=u["type"],
        row_label=label,
        population=u.get("populationDescription", ""),
        unit=unit,
        scale=m.benefit,
        reported_unit=u.get("unitOfMeasure", ""),
        statistic=u.get("paramType", ""),
        uncertainty=u.get("dispersionType", ""),
        protocol_left=m.active_label,
        protocol_right=m.control_label,
        active_id=ida,
        control_id=idb,
        active=la,
        control=lb,
        active_total=na0,
        control_total=nb0,
        active_n=na,
        control_n=nb,
        active_value=a,
        control_value=b,
        active_spread=sa,
        control_spread=sb,
        arm_difference=raw,
        **z,
        **dec,
        baseline_n_active=n0,
        baseline_sd_active=s0,
        baseline_n_control=n1,
        baseline_sd_control=s1,
        pooled_baseline_sd=sd,
        benefit=value,
        larger=large,
        interval=rule,
        interval_n_active=ni,
        interval_n_control=nj,
        crude_lower=lo,
        crude_upper=hi,
        registry="https://clinicaltrials.gov/study/" + r.trial + "?tab=results",
        report=r.source,
        evidence=r.evidence,
        note=r.note,
    )
    return result, risk, flow(r, sec, x)


def receipt():
    return {
        str(a.relative_to(HERE)): stamp(a)
        for a in [
            *[HERE / k for k in SOURCES],
            *(P / k for k in ["lock.json", "reports.csv", *FILES]),
        ]
    }


def frozen():
    if receipt() != json.loads((P / "review.json").read_bytes()):
        raise ValueError("Reviewed records changed")
    t = read(P / "results.csv")
    h = read(P / "harms.csv")
    return t.merge(
        h[
            [
                "trial",
                "safety_review",
                "missing_safety",
                "deaths_per_100",
                "serious_per_100",
                "warning",
            ]
        ],
        on="trial",
        validate="1:1",
    )


def run(cache, check):
    t = col.gather(cache, False, True)
    c = choices()
    groups = []
    for m, r in zip(t.itertuples(), c.assign(arm_counts="").itertuples(), strict=True):
        try:
            groups.append(compare(r, m, col.base.study(cache, m.trial)))
        except Exception as exc:
            raise ValueError(m.trial) from exc
    for name, values in zip(FILES, zip(*groups, strict=True), strict=True):
        u = pd.DataFrame(values)
        if name == "results.csv":
            selected = (
                u[u.design.isin(ADDED)]
                .sort_values(["enrolled", "trial"], ascending=[False, True])
                .drop_duplicates("parent")
            )
            u["selected"] = u.trial.isin(selected.trial)
        publish(P / name, u, check)
    publish(P / "review.json", receipt(), check)
    print(D, frozen().groupby(["design", "winner"]).size().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", nargs="?", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.cache:
        run(a.cache, a.check)
    elif a.check:
        frozen()
    else:
        p.error("Supply public cache or --check to replay the review")
