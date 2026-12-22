"""Check the frozen shortlists against reported trial exits. Fit no models here."""

import argparse
import json
from collections import Counter
from itertools import combinations

from completion_data import HERE, OUT, interval, locked
from completion_source import LISTS, rows, save, stamp, write

EXTRA = OUT / "external.csv"


def recovered(data):
    reports = []
    added = {}
    for r in rows(EXTRA):
        trial = r["trial"]
        old = data[trial]
        vals = [int(r[k]) for k in ("active", "control", "n_active", "n_control")]
        if not r["url"].startswith("https://") or len(r["sha256"]) != 64:
            raise ValueError("Review source")
        delta, lo, hi = interval(*vals)
        item = dict(r, drug=old["drug"], difference=delta, lower=lo, upper=hi)
        reports.append(item)
        if r["measure"] != "exits":
            continue
        if trial in added:
            raise ValueError("Two sources for one exit record")
        if old["ae_per_100"] != "":
            if any(
                int(old[key]) != v
                for key, v in zip(
                    ("ae_active", "ae_control", "started_active", "started_control"),
                    vals,
                    strict=True,
                )
            ):
                raise ValueError("Published series differs")
            continue
        for i, key in enumerate(("active", "control")):
            if old["started_" + key] and (
                int(old["started_" + key]) != vals[i + 2]
                or int(old["left_" + key]) < vals[i]
            ):
                raise ValueError("Different starters")
        added[trial] = dict(
            old,
            ae_active=vals[0],
            ae_control=vals[1],
            started_active=vals[2],
            started_control=vals[3],
            ae_per_100=delta,
            ae_lower=lo,
            ae_upper=hi,
            missing="",
            period=r["period"],
            note=r["note"],
        )
    return reports, added


def counts(data, scope):
    records = []
    for name, criterion in [
        ("review", lambda r: bool(r["safety_review"])),
        (
            "numbers",
            lambda r: bool(set(r["safety_review"].split("|")) & {"serious", "deaths"}),
        ),
        (
            "both available",
            lambda r: bool(set(r["safety_review"].split("|")) & {"serious", "deaths"}),
        ),
        ("serious", lambda r: "serious" in r["safety_review"]),
    ]:
        active = list(data.values())
        if name == "both available":
            active = [
                r
                for r in active
                if r["deaths_per_100"] != "" and r["serious_per_100"] != ""
            ]
        eligible = [r for r in active if r["ae_per_100"] != ""]
        for cutoff in (1, 2, 5):
            excess = [r for r in eligible if float(r["ae_per_100"]) >= cutoff]
            flagged = [r for r in eligible if criterion(r)]
            missed = [r for r in excess if not criterion(r)]
            records.append(
                {
                    "scope": scope,
                    "rule": name,
                    "threshold": cutoff,
                    "eligible": len(eligible),
                    "missing": len(active) - len(eligible),
                    "above": len(excess),
                    "caught": len(excess) - len(missed),
                    "missed": len(missed),
                    "flagged": len(flagged),
                    "other_flags": len(flagged) - len(excess) + len(missed),
                    "absent_deaths": sum(r["deaths_per_100"] == "" for r in eligible),
                    "absent_serious": sum(r["serious_per_100"] == "" for r in eligible),
                    "missed_trials": "|".join(r["trial"] for r in missed),
                }
            )
    return records


def direction(r, side):
    if side not in {"left", "right"}:
        raise ValueError("Check orientation")
    values = [r["ae_" + k] for k in ("per_100", "lower", "upper")]
    if "" in values:
        return "", "", ""
    delta, lo, hi = map(float, values)
    if not lo <= delta <= hi:
        raise ValueError("Invalid interval")
    return (delta, lo, hi) if side == "left" else (-delta, -hi, -lo)


def grade(p, r, scope, cutoff):
    delta, lo, hi = direction(r, p["side"])
    benefit = r["outcome"]
    if p["side"] == "right":
        if r["winner"] in ("right", "left"):
            benefit = "pass" if r["winner"] == "right" else "fail"
        else:
            benefit = "unknown"
    if lo == "":
        exit_status = "unreported"
    elif hi < cutoff:
        exit_status = "below"
    elif lo >= cutoff:
        exit_status = "above"
    else:
        exit_status = "uncertain"
    combined = (
        "miss"
        if benefit == "fail" or exit_status == "above"
        else "met both"
        if benefit == "pass" and exit_status == "below"
        else "unresolved"
    )
    return dict(
        p,
        scope=scope,
        threshold=cutoff,
        benefit=benefit,
        exit_difference=delta,
        lower=lo,
        upper=hi,
        exit_status=exit_status,
        combined=combined,
    )


def rank(data, scope):
    choices = rows(LISTS)
    scored = []
    summaries = []
    overlap = []
    for k in (1, 2, 5):
        picked = {}
        for p in choices:
            result = grade(p, data[p["trial"]], scope, k)
            scored.append(result)
            if p["picked"] == "True":
                picked.setdefault(p["method"], []).append(result)
        for method, group in picked.items():
            outcome = Counter(g["combined"] for g in group)
            summaries.append(
                {
                    "scope": scope,
                    "method": method,
                    "threshold": k,
                    "slots": len(group),
                    "signals": sum(g["benefit"] == "pass" for g in group),
                    "missing_exits": sum(
                        g["exit_status"] == "unreported" for g in group
                    ),
                    "met_both": outcome["met both"],
                    "missed": outcome["miss"],
                    "unresolved": outcome["unresolved"],
                    "picks": "|".join(g["drug"] for g in group),
                }
            )
        if k == 2:
            for a, b in combinations(picked, 2):
                u, v = [{(g["trial"], g["drug"]) for g in picked[m]} for m in (a, b)]
                if not len(u) == len(v) == len(picked[a]) == len(picked[b]):
                    raise ValueError("Different budgets")
                overlap.append(
                    {"left": a, "right": b, "slots": len(u), "shared": len(u & v)}
                )
    return scored, summaries, overlap


def run(check):
    locked()
    data = {r["trial"]: r for r in rows(OUT / "outcomes.csv")}
    extra, added = recovered(data)
    tables = {"published": extra, "picks": [], "results": [], "screen": []}
    for scope, t in (("registry", data), ("with reports", data | added)):
        x, y, overlap = rank(t, scope)
        tables["picks"].extend(x)
        tables["results"].extend(y)
        tables["screen"].extend(counts(t, scope))
        tables["overlap"] = overlap
    for name, items in tables.items():
        save(OUT / (name + ".csv"), items, check)
    info = {
        "studies": len(data),
        "recorded": sum(r["ae_per_100"] != "" for r in data.values()),
        "added": sorted(added),
        "files": {
            p.name: stamp(p)
            for p in [
                HERE / "completion_audit.py",
                EXTRA,
                OUT / "inputs.json",
                *[OUT / (name + ".csv") for name in tables],
            ]
        },
    }
    write(
        OUT / "audit.json",
        (json.dumps(info, indent=2, sort_keys=True) + "\n").encode(),
        check,
    )
    print(
        info["recorded"],
        "from registry,",
        len(added),
        "additional reports,",
        info["studies"],
        "trials",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
