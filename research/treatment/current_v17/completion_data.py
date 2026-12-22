"""Link participant-flow periods by reviewed arm IDs. Keep drug safety tables separate."""

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import completion_source as source
from completion_source import HERE, OUT, rows, save, stamp, write

REVIEW = OUT / "review.csv"
RESULTS = OUT / "outcomes.csv"
REASONS = OUT / "reasons.csv"
TRAIN = OUT / "pairs.csv"
LOCK = OUT / "inputs.json"
LABELS = ("active", "control")
Z = NormalDist().inv_cdf(0.975)


def wilson(k, n):
    if not (0 <= k <= n and n > 0) or k != int(k) or n != int(n):
        raise ValueError("Expected subject counts")
    mid = (k + Z**2 / 2) / (n + Z**2)
    h = Z * math.sqrt(k * (1 - k / n) + Z**2 / 4) / (n + Z**2)
    return mid - h, mid + h


def interval(a, b, na, nb):
    """Newcombe independent-arm difference, in percentage points."""
    lo, hi = wilson(a, na)
    l2, h2 = wilson(b, nb)
    x, y = a / na, b / nb
    return tuple(
        v * 100
        for v in (
            x - y,
            x - y - math.hypot(x - lo, h2 - y),
            x - y + math.hypot(hi - x, y - l2),
        )
    )


def contrast(data, measure, events, totals):
    fields = [measure + "_" + x for x in ("per_100", "lower", "upper")]
    values = ("", "", "")
    if all(n != "" for n in (*events, *totals)) and all(totals):
        values = interval(*events, *totals)
    return dict(data, **dict(zip(fields, values, strict=True)))


def harms(meta, s):
    r = meta["harms"]
    data = {}
    for key in ("serious", "deaths"):
        cases = []
        totals = []
        for side, j in zip(LABELS, ["harm_drug", "harm_control"], strict=True):
            i = int(meta["choice"][j] or 0)
            if i < 0:
                raise ValueError("Invalid safety arm")
            g = (
                s.get("adverseEventsModule", {}).get("eventGroups", [])[i - 1]
                if i
                else {}
            )
            a, n = g.get(key + "NumAffected", ""), g.get(key + "NumAtRisk", "")
            if (
                g.get("title", "") != r["event_group_" + side]
                or str(a) != r[key + "_" + side]
                or str(n) != r[key + "_n_" + side]
            ):
                raise ValueError("Safety record mismatch")
            cases.append(a)
            totals.append(n)
            data[key + "_" + side] = a
            data[key + "_n_" + side] = n
        data = contrast(data, key, cases, totals)
        v = data[key + "_per_100"]
        if (v == "") != (r[key + "_per_100"] == "") or (
            v != "" and abs(float(r[key + "_per_100"]) - v) > 1e-10
        ):
            raise ValueError("Inconsistent difference")
    tags = []
    for key, limit in [("deaths", 1), ("serious", 2)]:
        value = r[key + "_per_100"]
        if value != "" and float(value) >= limit:
            tags.append(key)
    if r["warning"]:
        tags.append("specific")
    if r["safety_review"] != "|".join(tags):
        raise ValueError("Check the earlier review")
    return dict(
        data,
        safety_review=r["safety_review"],
        missing_safety=r["missing_safety"],
        concern=r["warning"],
        scope=r.get("scope", ""),
        safety_period=" ".join(r["period"].split()),
    )


def paired(items, field, ids):
    result = {}
    for item in items:
        kind = item["type"]
        if kind in result:
            raise ValueError("Duplicate category")
        by_id = {x["groupId"]: x for x in item[field]}
        if len(by_id) != len(item[field]):
            raise ValueError("Repeated group")
        values = [by_id.get(i, {}).get("numSubjects", "") for i in ids]
        if not all(str(x).isdigit() for x in values):
            raise ValueError("No subject count")
        result[kind] = tuple(map(int, values))
    return result


def exit_counts(a, b):
    started, completed, missing = [
        a[k] for k in ["STARTED", "COMPLETED", "NOT COMPLETED"]
    ]
    for i, n in enumerate(started):
        if completed[i] + missing[i] != n or (
            b and sum(v[i] for v in b.values()) != missing[i]
        ):
            raise ValueError("Reconcile participant flow")
    if min(started) == 0:
        return ("", ""), "", "No starters"
    # Use one explicit general category. Never infer an absent category from other reasons.
    for key in [
        "Adverse Event",
        "Adverse Event, non-fatal",
        "Clinical adverse experience",
    ]:
        if key in b:
            return b[key], key, ""
    if not any(missing):
        return (0, 0), "Everyone marked complete", ""
    return (
        tuple(0 if n == 0 else "" for n in missing),
        "",
        "No separate adverse-event reason",
    )


def extract(p, r, meta):
    ids = [r["first"], r["comparison"]]
    i = int(r["period"])
    if not i:
        if any(ids) or not r["note"]:
            raise ValueError("Explain exclusion")
        return (
            ["", ""],
            "",
            ("", ""),
            ("", ""),
            ("", ""),
            "",
            "Unmatched comparison",
            {},
        )
    if i < 1 or ids[0] == ids[1] or not all(ids):
        raise ValueError("Expected separate arms")
    names = {g["id"]: g["title"] for g in p["groups"]}
    if len(names) != len(p["groups"]) or not set(ids) <= set(names):
        raise ValueError("Review group IDs")
    period = p["periods"][i - 1]
    a = paired(
        [
            x
            for x in period["milestones"]
            if x["type"] in ("STARTED", "COMPLETED", "NOT COMPLETED")
        ],
        "achievements",
        ids,
    )
    b = paired(period.get("dropWithdraws", []), "reasons", ids)
    ae, label, why = exit_counts(a, b)
    if meta["panel"] == "comparators":
        c = meta["choice"]
        if i != int(c["period"]):
            raise ValueError("Changed period")
        for j, side in enumerate("ab"):
            if p["groups"][int(c["flow_" + side]) - 1]["id"] != ids[j]:
                raise ValueError("Changed arm")
            for field in ["started", "completed"]:
                val = meta["population"][field + "_" + side]
                if val and int(float(val)) != a[field.upper()][j]:
                    raise ValueError("Changed flow")
    return (
        [names[g] for g in ids],
        period["title"],
        a["STARTED"],
        a["NOT COMPLETED"],
        ae,
        label,
        why,
        b,
    )


def observation(n, meta, r, report):
    s = report["resultsSection"]
    titles, title, started, left, ae, label, why, reasons = extract(
        s["participantFlowModule"], r, meta
    )
    u = meta["result"]
    h = harms(meta, s)
    value = {
        "trial": n,
        "panel": meta["panel"],
        "drug": u["drug"],
        "parent": u["parent"],
        "design": u.get("design", "daily"),
        "outcome": u["outcome"],
        "winner": u.get("winner", ""),
        "period": title,
        "visit": " ".join(u["reported"].split()),
        "reason": label,
        "missing": why,
        "note": r["note"],
    }
    for i, side in enumerate(LABELS):
        for key, values in [
            ("title", titles),
            ("started", started),
            ("left", left),
            ("ae", ae),
        ]:
            value[key + "_" + side] = values[i]
    value = contrast(contrast(value, "all", left, started), "ae", ae, started)
    if r["narrow"] not in ("yes", "no"):
        raise ValueError("Review time windows")
    value.update(h)
    value["narrow"] = r["narrow"]
    other = [
        {
            "trial": n,
            "period": title,
            "reason": k,
            "active": v[0],
            "control": v[1],
            "used": (k == label),
        }
        for k, v in reasons.items()
    ]
    return value, other


def pairs(data):
    panel = []
    for r in data:
        if (
            r["panel"] != "everyday"
            or r["ae_per_100"] == ""
            or r["serious_per_100"] == ""
            or not r["parent"].startswith("CHEMBL")
        ):
            continue
        # Keep the isolated enantiomer with the racemate for every holdout.
        group = (
            "CHEMBL1256786"
            if r["parent"] == "CHEMBL1363" and r["drug"] == "arformoterol"
            else r["parent"]
        )
        panel.append(
            {
                "trial": r["trial"],
                "key": group,
                "drug": r["drug"],
                "x": r["serious_per_100"],
                "y": r["ae_per_100"],
                "narrow": r["narrow"],
            }
        )
    return panel


def manifest():
    return {
        p.name: stamp(p)
        for p in (
            source.INFO,
            REVIEW,
            HERE / "completion_data.py",
            RESULTS,
            REASONS,
            TRAIN,
        )
    }


def locked():
    source.frozen()
    if json.loads(LOCK.read_bytes()) != manifest():
        raise ValueError("Changed trial data")


def run(root, check):
    source.archive(root, True)
    roster = source.frozen()
    review = rows(REVIEW)
    if [r["trial"] for r in review] != list(roster):
        raise ValueError("Review coverage")
    results = []
    reasons = []
    for r in review:
        n = r["trial"]
        meta = roster[n]
        value, detail = observation(n, meta, r, source.source(root, n, meta))
        results.append(value)
        reasons.extend(detail)
    fit = pairs(results)
    for path, t in [(RESULTS, results), (REASONS, reasons), (TRAIN, fit)]:
        save(path, t, check)
    write(
        LOCK, (json.dumps(manifest(), sort_keys=True, indent=2) + "\n").encode(), check
    )
    locked()
    print(
        len(results),
        "comparisons,",
        sum(r["ae_per_100"] != "" for r in results),
        "with exits,",
        len(fit),
        "with both measures for",
        len({r["key"] for r in fit}),
        "drug groups",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    v = p.parse_args()
    run(v.root, v.check)
