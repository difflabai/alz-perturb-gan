"""PICASSO AD: extract aggregate arm effects and uncertainty sensitivity from one registry posting."""

import argparse
import csv
import hashlib
import io
import json
import math
from decimal import Decimal
from pathlib import Path
from statistics import NormalDist
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ID = "NCT03817684"
SHA = "d5b2329350784bed57056601aebccd443275ac34413e8296e53639d8e25d480b"
TITLES = ("BPN14770 10mg Bid", "BPN 14770 25mg Bid", "Placebo")
ARMS = ("10", "25", "placebo")
ENDPOINTS = [
    ("RBANS- DMI", 1),
    ("(RBANS) Total", 1),
    ("ADCS-ADL", 1),
    ("MMSE", 1),
    ("CDR-SB", -1),
    ("CGI-I", -1),
]
Z = NormalDist().inv_cdf(0.975)


def data(where):
    f = where / "plasticity" / (ID + ".json")
    if f.exists():
        b = f.read_bytes()
    else:
        with urlopen(
            "https://clinicaltrials.gov/api/v2/studies/" + ID, timeout=40
        ) as u:
            b = u.read()
    if hashlib.sha256(b).hexdigest() != SHA:
        raise ValueError("Unexpected study version")
    if not f.exists():
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(b)
    return json.loads(b)


def save(path, rows, write):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(
            {k: format(v, ".12g") if isinstance(v, float) else v for k, v in r.items()}
        )
    b = buf.getvalue().encode()
    if write:
        path.write_bytes(b)
    elif path.read_bytes() != b:
        raise ValueError("Changed output " + path.name)


def halfstep(x):
    return 0.5 * float(Decimal(10) ** Decimal(x).as_tuple().exponent)


def comparison(h, c, direction):
    # Displayed least squares means with marginal SEs. Adjusted means can covary.
    delta = float(Decimal(h["value"]) - Decimal(c["value"]))
    benefit = delta * direction
    s, t = [float(v["spread"]) for v in (h, c)]
    if min(s, t) <= 0 or direction not in (1, -1):
        raise ValueError("SE or direction")
    hw = Z * math.hypot(s, t)
    widest = Z * (s + t)
    rounding = sum(halfstep(v["value"]) + Z * halfstep(v["spread"]) for v in (h, c))
    rho = (s * s + t * t - (benefit / Z) ** 2) / (2 * s * t) if benefit > 0 else None
    return {
        "active_minus_placebo": delta,
        "benefit": benefit,
        "independent_lo": benefit - hw,
        "independent_hi": benefit + hw,
        "min_se": abs(s - t),
        "max_se": s + t,
        "wide_lo": benefit - widest,
        "wide_hi": benefit + widest,
        "rounding_inclusive_lo": benefit - widest - rounding,
        "rounding_inclusive_hi": benefit + widest + rounding,
        "rho_must_exceed_for_positive_lower_bound": rho,
    }


def wilson(x, n):
    if not 0 <= x <= n or n == 0:
        raise ValueError("Invalid participants")
    p = x / n
    den = 1 + Z**2 / n
    mid = (p + Z**2 / (2 * n)) / den
    half = Z * math.sqrt((p * (1 - p) + Z**2 / (4 * n)) / n) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def risk(x, n, y, m):
    lower1, upper1 = wilson(x, n)
    lower2, upper2 = wilson(y, m)
    p, q = x / n, y / m
    return {
        "affected": x,
        "n": n,
        "placebo_affected": y,
        "placebo_n": m,
        "rd": p - q,
        "lo": p - q - math.hypot(p - lower1, upper2 - q),
        "hi": p - q + math.hypot(upper1 - p, q - lower2),
    }


def index(groups):
    ids = {row["id"]: row["title"] for row in groups}
    if len(groups) != 3 or len(ids) != 3 or set(ids.values()) != set(TITLES):
        raise ValueError("Arms")
    return {key: ARMS[TITLES.index(title)] for key, title in ids.items()}


def reorder(ids, rows, field="groupId"):
    a = {ids[z[field]]: z for z in rows}
    if len(rows) != 3 or len(a) != 3:
        raise ValueError("Missing or repeated groups")
    return [a[k] for k in ARMS]


def extract(doc):
    p = doc["protocolSection"]
    if (
        p["identificationModule"]["nctId"] != ID
        or p["designModule"]["enrollmentInfo"]["count"] != 255
    ):
        raise ValueError("Study")
    r = doc["resultsSection"]
    flow = r["participantFlowModule"]
    ids = index(flow["groups"])
    (period,) = flow["periods"]
    x = {
        m["type"]: [int(v["numSubjects"]) for v in reorder(ids, m["achievements"])]
        for m in period["milestones"]
    }
    totals = x["STARTED"]
    safety = x["Safety Population"]
    losses = x["NOT COMPLETED"]
    if (
        sum(totals) != 255
        or sum(safety) != 251
        or len(x) != 4
        or any(j + k != n for j, k, n in zip(losses, x["COMPLETED"], totals))
    ):
        raise ValueError("Flow mismatch")
    scores = []
    items = r["outcomeMeasuresModule"]["outcomeMeasures"]
    if len(items) != 6:
        raise ValueError("Missing measure")
    reference = None
    for j, (m, (title, sign)) in enumerate(zip(items, ENDPOINTS)):
        if (
            title not in m["title"]
            or m["type"] != ("PRIMARY" if not j else "SECONDARY")
            or "Week 13" not in m["timeFrame"]
            or m["populationDescription"] != ("mITT Population" if not j else "mITT")
            or m["paramType"] != "LEAST_SQUARES_MEAN"
            or m["dispersionType"] != "Standard Error"
            or m.get("analyses")
        ):
            raise ValueError("Contrast changed")
        ids = index(m["groups"])
        (d,) = m["denoms"]
        n = [int(v["value"]) for v in reorder(ids, d["counts"])]
        if (
            d["units"] != "Participants"
            or sum(n) != 250
            or any(i > k for i, k in zip(n, safety))
            or (reference and reference != n)
        ):
            raise ValueError("Analysis denominator")
        reference = n
        (cl,) = m["classes"]
        (cat,) = cl["categories"]
        z = reorder(ids, cat["measurements"])
        for i in (1, 0):
            scores.append(
                dict(
                    endpoint=title,
                    mg_twice_daily=ARMS[i],
                    primary=not j,
                    positive_if_higher=sign > 0,
                    analyzed=n[i],
                    placebo_analyzed=n[2],
                    active=z[i]["value"],
                    active_se=z[i]["spread"],
                    placebo=z[2]["value"],
                    placebo_se=z[2]["spread"],
                    **comparison(z[i], z[2], sign),
                )
            )
    participants = [
        {
            "arm": k,
            "started": totals[i],
            "safety": safety[i],
            "analyzed": reference[i],
            "completed": x["COMPLETED"][i],
            "not_completed": losses[i],
        }
        for i, k in enumerate(ARMS)
    ]
    a = r["adverseEventsModule"]
    if str(a["frequencyThreshold"]) != "5" or a["timeFrame"] != "13 weeks":
        raise ValueError("Reporting")
    ids = index(a["eventGroups"])
    h = reorder(ids, a["eventGroups"], "id")
    risks = []

    def add(term, sub, counts, denoms):
        for i in (1, 0):
            risks.append(
                dict(
                    outcome=term,
                    category=sub,
                    mg_twice_daily=ARMS[i],
                    **risk(counts[i], denoms[i], counts[2], denoms[2]),
                )
            )

    add("Not completed", "Flow", losses, totals)
    for t, label in [
        ("deaths", "Death"),
        ("serious", "Any serious"),
        ("other", "Reported other"),
    ]:
        if [e[t + "NumAtRisk"] for e in h] != safety:
            raise ValueError("Safety denominator")
        add(label, "Summary", [e[t + "NumAffected"] for e in h], safety)
        for event in a.get(t + "Events", []):
            group = reorder(ids, event["stats"])
            if [e["numAtRisk"] for e in group] != safety:
                raise ValueError("Event denominator")
            add(event["term"], t, [e["numAffected"] for e in group], safety)
    return {"flow": participants, "scores": scores, "risks": risks}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    for name, rows in extract(data(a.data)).items():
        save(HERE / (name + ".csv"), rows, a.write)
        print(name, len(rows))
