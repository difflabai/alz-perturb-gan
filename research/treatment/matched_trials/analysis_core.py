"""Aggregate trial summaries and planned two-study sensitivity checks."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
Z = statistics.NormalDist().inv_cdf(0.975)
T1 = math.tan(0.475 * math.pi)
FIELDS = "NCTId,LastUpdatePostDate,HasResults,ParticipantFlowModule,AdverseEventsModule,OutcomeMeasuresModule"


def read(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}
            )


def registry(cache, number, digest):
    """Use the same reduced API fields and canonical serialization as direct_trials."""
    path = cache / (number + ".json")
    if not path.exists():
        with urllib.request.urlopen(
            "https://clinicaltrials.gov/api/v2/studies/"
            + number
            + "?format=json&fields="
            + FIELDS,
            timeout=90,
        ) as response:
            doc = json.load(response)
    else:
        doc = json.loads(path.read_text())
    raw = (
        json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode()
    if (
        hashlib.sha256(raw).hexdigest() != digest
        or doc["protocolSection"]["identificationModule"]["nctId"] != number
    ):
        raise ValueError(f"Check revision for {number} before rebuilding")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return doc["resultsSection"]


def counts(rows, field, group):
    (item,) = [x for x in rows if x["groupId"] == group]
    return int(item[field])


def participants(t, doc):
    flow = doc["participantFlowModule"]
    events = doc["adverseEventsModule"]
    (period,) = flow["periods"]
    marks = {m["type"]: m["achievements"] for m in period["milestones"]}
    for r in flow["groups"]:
        key = r["id"]
        (group,) = [g for g in events["eventGroups"] if g["title"] == r["title"]]
        start, finish, miss = [
            counts(marks[n], "numSubjects", key)
            for n in ("STARTED", "COMPLETED", "NOT COMPLETED")
        ]
        assert start == finish + miss
        yield {
            "trial": t,
            "group": group["id"],
            "arm": r["title"],
            "started": start,
            "completed": finish,
            "not_completed": miss,
            "serious_n": group.get("seriousNumAtRisk", ""),
            "serious": group.get("seriousNumAffected", ""),
            "deaths_n": group.get("deathsNumAtRisk", ""),
            "deaths": group.get("deathsNumAffected", ""),
        }


def chosen(key, compare=True):
    lists = json.loads(
        (ROOT / "../../rounds/2026-12-15-products/picks.json").read_text()
    )
    assert len(lists) == 33 and all(len(x) == len(set(x)) == 10 for x in lists.values())
    out = []
    for name, keys in lists.items():
        out.append(
            {
                "list": name,
                "rank": keys.index(key) + 1 if key in keys else "",
                "drug": key,
            }
        )
    if compare:
        for suffix in ("", " repeat"):
            assert (key in lists["ParticleGAN" + suffix]) == (
                key in lists["Measured substitute" + suffix]
            )
    write("picks.csv", out)


def study(
    label, name, level, estimate, low, high, scale="points", method="reported", se=None
):
    f = math.log if scale == "ratio" else float
    assert low < estimate < high and (scale != "ratio" or low > 0)
    if se is None:
        se = (f(high) - f(low)) / (2 * Z)
    assert se > 0
    return {
        "trial": label,
        "outcome": name,
        "strength": level,
        "scale": scale,
        "estimate": estimate,
        "low": low,
        "high": high,
        "method": method,
        "analysis_value": f(estimate),
        "standard_error": se,
    }


def average(name, rows):
    a, b = rows
    for key in ("scale", "strength", "outcome"):
        if a[key] != b[key]:
            raise ValueError("Incompatible estimates")
    if a["trial"] == b["trial"]:
        raise ValueError("Not independent trials")
    effect = [r["analysis_value"] for r in rows]
    var = [r["standard_error"] ** 2 for r in rows]
    back = math.exp if a["scale"] == "ratio" else float
    gap = effect[0] - effect[1]
    out = {
        "outcome": name,
        "strength": a["strength"],
        "scale": a["scale"],
        "first": a["trial"],
        "second": b["trial"],
        "first_vs_second": back(gap),
        "contrast_low": back(gap - Z * math.sqrt(sum(var))),
        "contrast_high": back(gap + Z * math.sqrt(sum(var))),
        "q": gap**2 / sum(var),
    }
    # In two independent studies Q(tau^2) = gap^2 / (v1 + v2 + 2*tau^2).
    tau2 = max(0.0, (gap**2 - sum(var)) / 2)
    out["tau_squared"] = tau2
    for prefix, v, mult in [("common", 0.0, Z), ("varying", tau2, T1)]:
        w = [1 / (s + v) for s in var]
        value = sum(x * y for x, y in zip(effect, w, strict=True)) / sum(w)
        q = sum(y * (x - value) ** 2 for x, y in zip(effect, w, strict=True))
        se = math.sqrt((1 if prefix == "common" else max(1.0, q)) / sum(w))
        out[prefix] = back(value)
        out[prefix + "_low"] = back(value - se * mult)
        out[prefix + "_high"] = back(value + se * mult)
        out[prefix + "_first_weight"] = w[0] / sum(w)
    return out
