"""Read only adjudicated arm pairs, separating registered tests, additional reports and crude intervals."""

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from everyday_collect import gather, study
from everyday_screen import OUT, D, read, save

UNKNOWN = "unknown"
NAN = float("nan")
POSITIVE = {"ADL", "respond_n", "respond_pct"}
NEGATIVE = {
    "points",
    "median",
    "FAQ",
    "loss",
    "people",
    "person_year",
    "events",
    "risk",
}
COUNT = {"respond_n", "people"}
LIMITS = {
    "ADL": 0.2,
    "loss": 0.2,
    "FAQ": 0.2,
    "points": 4,
    "people": 1,
    "person_year": 1,
    "risk": 1,
    "respond_n": 5,
    "respond_pct": 5,
}


def number(x):
    if x in ("", "NA", "N/A", None):
        return NAN
    n = float(x)
    if not np.isfinite(n):
        raise ValueError("invalid value")
    return n


def adjusted(p, lo, hi, level, null=0):
    """Two-sided nominal evidence only. None indicates an unresolved test."""
    by_p = by_ci = None
    if p != "":
        m = re.fullmatch(r"([<=>]?)([0-9.]+)", str(p).replace(" ", ""))
        if m is None:
            raise ValueError(f"Check inequality {p}")
        op = m.group(1)
        v = float(m.group(2))
        if not 0 <= v <= 1:
            raise ValueError("Bad probability")
        if op == "<":
            by_p = True if 0 < v <= 0.05 else None
        elif op == ">":
            by_p = False if v >= 0.05 else None
        else:
            by_p = v < 0.05
    if level == 95 and np.isfinite([lo, hi]).all():
        if lo > hi:
            raise ValueError("Inverted interval")
        by_ci = bool(hi < null or lo > null)
    if by_p is not None and by_ci is not None and by_p != by_ci:
        return None
    return by_p if p != "" else by_ci


def resolve(direction, test):
    if test is None or not math.isfinite(direction):
        return UNKNOWN
    return "pass" if test and direction > 0 else "fail"


def welch(a, b, na, nb, sa, sb):
    if min(na, nb) <= 1 or min(sa, sb) < 0 or not np.isfinite([a, b, sa, sb]).all():
        raise ValueError("Ineligible summary")
    x, y = sa**2 / na, sb**2 / nb
    df = (x + y) ** 2 / (x * x / (na - 1) + y * y / (nb - 1))
    d = t.ppf(0.975, df) * math.sqrt(x + y)
    return a - b - d, a - b + d


def wilson(a, n):
    if not 0 <= a <= n or n <= 0 or a != int(a):
        raise ValueError("Not a count")
    z = norm.ppf(0.975)
    middle = (a + z**2 / 2) / (n + z**2)
    radius = z * math.sqrt(a * (1 - a / n) + z**2 / 4) / (n + z**2)
    return middle - radius, middle + radius


def newcombe(a, b, na, nb):
    """Difference in percentages, using Wilson limits without continuity correction."""
    l, u = wilson(a, na)
    h, k = wilson(b, nb)
    p, q = a / na, b / nb
    return 100 * (p - q - math.hypot(p - l, k - q)), 100 * (
        p - q + math.hypot(u - p, q - h)
    )


def at(values, j):
    if j < 1:
        raise ValueError("Missing group")
    return values[j - 1]


def lookup(values, key):
    (item,) = [s for s in values if s["groupId"] == key]
    return item


def participants(data, gid):
    return int(lookup(data["denoms"][0]["counts"], gid)["value"])


def categories(u):
    return [(k, c) for k in u.get("classes", []) for c in k["categories"]]


def arm(u, cat, i):
    if not i:
        return "", NAN, NAN, NAN, ""
    g = at(u["groups"], i)
    key = g["id"]
    m = lookup(cat["measurements"], key) if cat else {}
    n = participants(u, key) if u.get("denoms") else NAN
    label = g["title"]
    return key, number(m.get("value")), number(m.get("spread")), n, label


def baseline(r, section, u):
    if not r.basis:
        return [NAN] * 5
    if r.basis == "paper":
        na, sa, nb, sb = map(float, r.baseline.split("/"))
        if not r.source:
            raise ValueError("Missing source")
    elif r.basis == "row":
        title, cat = categories(u)[0]
        if (
            "baseline" not in title["title"].lower()
            or u["dispersionType"] != "Standard Deviation"
        ):
            raise ValueError("Check initial score")
        _, _, sa, na, _ = arm(u, cat, r.active)
        _, _, sb, nb, _ = arm(u, cat, r.control)
    elif r.basis == "registry":
        z = section["baselineCharacteristicsModule"]
        (q,) = [
            x
            for x in z["measures"]
            if re.search(
                r"ADL|activit|dementia assessment|disability|FAQ|\bDAD\b",
                x["title"],
                re.IGNORECASE,
            )
        ]
        if q.get("dispersionType") != "STANDARD_DEVIATION":
            raise ValueError("Need SD")
        ((c, m),) = categories(q)
        den = next(v for v in (m, c, q, z) if v.get("denoms"))

        def values(i):
            key = at(z["groups"], i)["id"]
            return participants(den, key), number(
                lookup(m["measurements"], key)["spread"]
            )

        na, sa = values(r.active)
        nb, sb = values(r.control)
        if r.trial == "NCT00762411":
            if "(n=505, 529)" not in q["title"]:
                raise ValueError("Check n")
            na, nb = 505, 529
    else:
        raise ValueError("Check source")
    if min(na, nb) <= 1 or min(sa, sb) <= 0:
        raise ValueError("Bad baseline")
    pooled = math.sqrt(((na - 1) * sa**2 + (nb - 1) * sb**2) / (na + nb - 2))
    return na, sa, nb, sb, pooled


def harms(r, section):
    e = section.get("adverseEventsModule", {})
    out = {
        "period": e.get("timeFrame", ""),
        "safety_population": e.get("description", ""),
    }
    for i, key in [(r.harm_drug, "active"), (r.harm_control, "control")]:
        m = at(e["eventGroups"], i) if i else {}
        out["event_group_" + key] = m.get("title", "")
        for v in ["deaths", "serious"]:
            n = m.get(v + "NumAtRisk", NAN)
            cases = m.get(v + "NumAffected", NAN)
            if cases > n:
                raise ValueError("Invalid harms")
            out[v + "_" + key] = cases
            out[v + "_n_" + key] = n
            out[v + "_pct_" + key] = 100 * cases / n if n > 0 else NAN
    concerns = []
    for v, threshold in [("deaths", 1), ("serious", 2)]:
        diff = out[v + "_pct_active"] - out[v + "_pct_control"]
        out[v + "_per_100"] = diff
        if diff >= threshold:
            concerns.append(v)
    if r.warning:
        concerns.append("specific")
    out["safety_review"] = "|".join(concerns)
    out["missing_safety"] = "|".join(
        k for k in ["serious", "deaths"] if not math.isfinite(out[k + "_per_100"])
    )
    return out


def interval(r, u, a, b, na, nb, sa, sb, unit):
    rule = ""
    lo = hi = NAN
    use_a = use_b = NAN
    if r.arm_counts:
        if unit != "person_year" or not r.source:
            raise ValueError("Check absolute risk")
        a, na, b, nb = map(int, r.arm_counts.split("/"))
        rule = "Newcombe from paper"
        unit = "people"
    elif r.sample:
        if r.sample != "table":
            na, nb = map(int, r.sample.split("/"))
    else:
        return rule, lo, hi, use_a, use_b
    if unit in COUNT:
        lo, hi = newcombe(a, b, na, nb)
        rule = rule or "Newcombe"
    elif (
        u["paramType"] == "MEAN"
        and u["dispersionType"] == "Standard Deviation"
        and unit in {"ADL", "FAQ", "points"}
    ):
        lo, hi = welch(a, b, na, nb, sa, sb)
        rule = "Welch"
    else:
        raise ValueError("Ineligible reconstruction")
    return rule, lo, hi, na, nb


def analysis(r, u, ida, idb):
    if r.analysis:
        if r.kind:
            raise ValueError("Two primary estimates")
        q = at(u["analyses"], r.analysis)
        if len(q["groupIds"]) != 2 or set(q["groupIds"]) != {ida, idb}:
            raise ValueError("Wrong comparison")
        if q.get("ciNumSides", "TWO_SIDED") != "TWO_SIDED":
            raise ValueError("One sided")
        if any(
            re.search("one[- ]sided|credible", str(x), re.IGNORECASE)
            for x in q.values()
        ):
            raise ValueError("Check sidedness")
        kind = (
            "ratio"
            if r.unit in {"people", "events", "risk", "person_year", "respond_pct"}
            and "paramValue" in q
            else "difference"
        )
        return (
            "registry",
            kind,
            number(q.get("paramValue")),
            q.get("pValue", ""),
            number(q.get("ciLowerLimit")),
            number(q.get("ciUpperLimit")),
            number(q.get("ciPctValue")),
            q.get("paramType", ""),
            q.get("pValueComment", ""),
        )
    if r.kind:
        if r.kind not in {
            "ratio",
            "difference",
            "percentage points",
        } or not r.source.startswith("https://"):
            raise ValueError("Review source")
        return (
            "report",
            r.kind,
            number(r.estimate),
            r.p,
            number(r.lower),
            number(r.upper),
            number(r.level),
            "",
            "",
        )
    return ("", "", NAN, "", NAN, NAN, NAN, "", "")


def outcome(r, m, section):
    u = at(section["outcomeMeasuresModule"]["outcomeMeasures"], r.result)

    def fold(x):
        return re.sub("[^a-z0-9]", "", x.lower())

    if fold(u["title"]) != fold(m.measure):
        raise ValueError("Different outcome")
    if (
        bool(r.active) != bool(r.control)
        or bool(r.harm_drug) != bool(r.harm_control)
        or (r.active and r.active == r.control)
    ):
        raise ValueError("Unmatched arms")
    cat, c = at(categories(u), r.row) if r.row else ({}, {})
    ida, a, sa, na, label_a = arm(u, c, r.active)
    idb, b, sb, nb, label_b = arm(u, c, r.control)
    unit = r.unit
    favor = 1 if unit in POSITIVE else -1 if unit in NEGATIVE else NAN
    raw = 100 * (a / na - b / nb) if unit in COUNT else a - b
    source, kind, e, p, l, h, level, what, comment = analysis(r, u, ida, idb)
    ratio = kind == "ratio"
    if ratio and e <= 0:
        raise ValueError("Impossible ratio")
    test = adjusted(p, l, h, level, float(ratio))
    sign = r.sign
    if sign not in [-1, 0, 1] or (ratio and sign != 1):
        raise ValueError("Wrong sign")
    diff = e * sign if not ratio and sign and np.isfinite(e) else raw
    direction = favor * (e - 1 if ratio else diff)
    status = resolve(direction, test)
    if r.trial in {"NCT05310071", "NCT01409564"} and status != UNKNOWN:
        raise ValueError("Incompatible follow-up")
    if status == "pass" and (not np.isfinite(raw) or favor * raw <= 0):
        raise ValueError("Direction disagreement")
    if not sign:
        diff = NAN
    if (
        not r.row
        or not r.active
        or unit == "unclear"
        or r.trial in {"NCT05310071", "NCT01409564"}
    ):
        diff = NAN
    n0, s0, n1, s1, sd = baseline(r, section, u)
    rule, low, high, ni, nj = interval(r, u, a, b, na, nb, sa, sb, unit)
    benefit = favor * diff
    if r.arm_counts:
        va, an, vb, bn = map(int, r.arm_counts.split("/"))
        if (an, bn) != (na, nb):
            raise ValueError("Count denominators")
        benefit = 100 * (vb / bn - va / an)
    elif unit in ("person_year", "events", "median", "unclear"):
        benefit = NAN
    if unit in {"ADL", "loss", "FAQ"}:
        benefit /= sd
    large = (
        UNKNOWN
        if not math.isfinite(benefit)
        else ("yes" if benefit >= LIMITS[unit] else "no")
    )
    if p and not source:
        raise ValueError("Missing source")
    label = " ".join(s.get("title", "") for s in (cat, c)).strip()
    res = {
        "trial": r.trial,
        "drug": m.drug,
        "parent": m.parent,
        "selected": m.selected,
        "previous": m.previous or m.other_review,
        "enrolled": m.enrolled,
        "arms": m.arms,
        "result_type": u["type"],
        "planned": m.scheduled,
        "reported": u.get("timeFrame", ""),
        "measure": m.measure,
        "row_label": label,
        "population": u.get("populationDescription", ""),
        "units": u.get("unitOfMeasure", ""),
        "statistic": u.get("paramType", ""),
        "uncertainty": u.get("dispersionType", ""),
        "unit": unit,
        "active_id": ida,
        "control_id": idb,
        "active": label_a,
        "control": label_b,
        "active_n": na,
        "control_n": nb,
        "active_value": a,
        "control_value": b,
        "active_spread": sa,
        "control_spread": sb,
        "arm_difference": raw,
        "test_source": source,
        "kind": kind,
        "parameter": what,
        "estimate": e,
        "p": p,
        "lower": l,
        "upper": h,
        "level": level,
        "testing_note": comment,
        "active_minus_control": diff,
        "baseline_n_active": n0,
        "baseline_sd_active": s0,
        "baseline_n_control": n1,
        "baseline_sd_control": s1,
        "pooled_baseline_sd": sd,
        "benefit": benefit,
        "larger": large,
        "outcome": status,
        "interval": rule,
        "interval_n_active": ni,
        "interval_n_control": nj,
        "crude_lower": low,
        "crude_upper": high,
        "registry": "https://clinicaltrials.gov/study/" + r.trial + "?tab=results",
        "report": r.source,
        "note": " ".join(s for s in [r.note, r.extra, r.source_use] if s),
    }
    return res, dict(
        trial=r.trial,
        drug=m.drug,
        selected=m.selected,
        **harms(r, section),
        warning=r.warning,
        source=r.risk_link,
    )


def run(cache, check):
    gather(cache, False, True)
    q = read(OUT / "protocols.csv")
    rules = read(OUT.parent / "everyday_choices.csv")
    if not q.trial.equals(rules.trial):
        raise ValueError("Roster changed")
    evidence = []
    safety = []
    for r, m in zip(rules.itertuples(), q.itertuples(), strict=True):
        try:
            o, h = outcome(r, m, study(cache, r.trial)["resultsSection"])
        except Exception as exc:
            raise ValueError(f"Check study {r.trial}") from exc
        evidence.append(o)
        safety.append(h)
    scores = pd.DataFrame(evidence)
    save("results.csv", scores, check)
    save("harms.csv", pd.DataFrame(safety), check)
    print(
        D,
        scores.outcome.value_counts().to_dict(),
        scores[scores.selected].outcome.value_counts().to_dict(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.cache, a.check)
