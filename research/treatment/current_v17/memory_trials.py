"""Read trial outcomes by named groups. Keep raw values, model estimates and withdrawals distinct."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio

from iteration_scope import local_imports, require_local

with local_imports():
    import memory_records as src
    from memory_rank import HERE
    from memory_records import AVEC, CAL, CEDAR, P, publish, rank, stamp
require_local(src, rank)
CAN = "candesartan"
LIS = "lisinopril"
LABELS = {
    "candesartan": CAN,
    "lisinopril": LIS,
    "arb (candesartan)": CAN,
    "acei (lisinopril)": LIS,
    "hctz": "hctz",
    "placebo": "placebo",
}
N = {
    CAL: {CAN: 87, LIS: 89},
    AVEC: {CAN: 20, LIS: 18, "hctz": 15},
    CEDAR: {CAN: 38, "placebo": 39},
}
ENDPOINTS = {
    CAL: {
        0: ("Executive Function", "TMT B minus A"),
        1: ("EXAMINER", "EXAMINER"),
        2: ("Memory", "retention"),
    },
    AVEC: {
        0: ("Trail Making Test Part B", "TMT B"),
        3: ("Immediate Recall", "recall, conflicting definition"),
    },
    CEDAR: {
        0: ("a Hypotensive Episode", "low BP"),
        1: ("Symptoms of Hypotension", "symptoms"),
        2: ("Hypotensive Episodes and Symptoms", "low BP with symptoms"),
        3: ("Elevated Serum Creatinine", "creatinine"),
        4: ("Hyperkalemia", "potassium"),
        5: ("Discontinuing Study Medication", "stopped drug"),
        17: ("Dementia Rating", "dementia rating, uncertain scale"),
        18: ("EXAMINER", "EXAMINER"),
        19: ("Delayed Recall", "delayed recall"),
        20: ("Part B", "TMT B"),
        21: ("Part B - A", "TMT B minus A"),
    },
}
NAMES = ["flow.csv", "registered.csv", "reports.csv", "harms.csv"]
LOCK = P / "trials.json"
KEEP = {
    "falling",
    "fainting",
    "dizziness",
    "cough",
    "rash",
    "edema",
    "vasovagal syncope",
    "lightheadedness",
    "low potassium (<3.0)",
    "worsening renal function (serum creatinine >2.5)",
}


def arms(items, key):
    labels = {e["id"]: LABELS[e["title"].strip().lower()] for e in items}
    if (
        len(items) != len(labels)
        or len(labels) != len(N[key])
        or set(labels.values()) != set(N[key])
    ):
        raise ValueError("Incomplete assignments")
    return labels


def aligned(labels, s, field):
    ret = {labels[q["groupId"]]: int(q[field]) for q in s}
    if len(s) != len(labels) or len(ret) != len(labels) or min(ret.values()) < 0:
        raise ValueError("Invalid counts")
    return ret


def accountable(rows, key):
    g = arms(rows["groups"], key)
    (period,) = rows["periods"]
    a = {
        r["type"]: aligned(g, r["achievements"], "numSubjects")
        for r in period["milestones"]
    }
    if a["STARTED"] != N[key]:
        raise ValueError("Baseline changed")
    reasons = {
        u["type"]: aligned(g, u["reasons"], "numSubjects")
        for u in period.get("dropWithdraws", [])
    }
    out = []
    for arm, n in N[key].items():
        finished = a["COMPLETED"][arm]
        left = a["NOT COMPLETED"][arm]
        if n != finished + left or (
            reasons and sum(i[arm] for i in reasons.values()) != left
        ):
            raise ValueError("Inconsistent withdrawals")
        out.append(
            {
                "trial": key,
                "arm": arm,
                "started": n,
                "finished": finished,
                "left": left,
                "ae": reasons["Adverse Event"][arm] if reasons else np.nan,
                "other": left - reasons["Adverse Event"][arm] if reasons else np.nan,
            }
        )
    return out


def collect(key, idx, t, slug):
    tag, name = slug
    is_count = key == CEDAR and idx < 6
    if (
        tag not in t["title"]
        or t["paramType"]
        != ("COUNT_OF_PARTICIPANTS" if is_count else "LEAST_SQUARES_MEAN")
        or (not is_count and t["dispersionType"] != "Standard Error")
    ):
        raise ValueError("Endpoint changed")
    if key == CAL and (
        t["timeFrame"] != "12 months"
        or (idx == 2 and t["unitOfMeasure"] != "percentage of retention")
        or (idx == 0 and "B-A" not in t["description"])
    ):
        raise ValueError("Changed outcome")
    g = arms(t["groups"], key)
    (den,) = t["denoms"]
    counts = aligned(g, den["counts"], "value")
    if counts != N[key] or den["units"] != "Participants":
        raise ValueError("Analysis set changed")
    out = []
    for cat in t["classes"]:
        (values,) = cat["categories"]
        m = values["measurements"]
        if len(m) != len(g) or {x["groupId"] for x in m} != set(g):
            raise ValueError("Changed results")
        for x in m:
            arm = g[x["groupId"]]
            value = float(x["value"])
            if not np.isfinite(value) or (
                is_count and (not value.is_integer() or not 0 <= value <= counts[arm])
            ):
                raise ValueError("Invalid outcome")
            se = float(x["spread"]) if not is_count else np.nan
            if not is_count and not se > 0:
                raise ValueError("Invalid uncertainty")
            out.append(
                {
                    "trial": key,
                    "number": idx,
                    "measure": name,
                    "visit": cat.get("title", t["timeFrame"]),
                    "arm": arm,
                    "registered_n": counts[arm],
                    "statistic": t["paramType"],
                    "unit": t["unitOfMeasure"],
                    "value": value,
                    "se": se,
                }
            )
    return out


def reports(t, key):
    g = arms(t["eventGroups"], key)
    rows = []

    def push(label, j, a, n):
        if n != N[key][g[j]] or not 0 <= a <= n:
            raise ValueError("Event denominator mismatch")
        rows.append({"trial": key, "measure": label, "arm": g[j], "events": a, "n": n})

    for e in t["eventGroups"]:
        for metric in ["serious", "deaths"]:
            if metric + "NumAffected" in e:
                push(
                    metric, e["id"], e[metric + "NumAffected"], e[metric + "NumAtRisk"]
                )
    for e in t["otherEvents"]:
        if e["term"].lower() not in KEEP:
            continue
        for x in e["stats"]:
            push(e["term"], x["groupId"], x["numAffected"], x["numAtRisk"])
    return rows


def exact(a, n, b, m):
    tab = [[a, n - a], [b, m - b]]
    if min(a, b, n - a, m - b) < 0 or min(n, m) < 1:
        raise ValueError("Invalid arm")
    if a + b in [0, n + m]:
        return {"odds": np.nan, "low": 0.0, "high": np.inf, "p": 1.0}
    ans = odds_ratio(tab, kind="conditional")
    interval = ans.confidence_interval()
    return {
        "odds": ans.statistic,
        "low": interval.low,
        "high": interval.high,
        "p": fisher_exact(tab).pvalue,
    }


def safety(f, x, t):
    rows = []
    for y in f.itertuples():
        for measure in ["left", "ae"]:
            if not pd.isna(getattr(y, measure)):
                rows.append(
                    {
                        "trial": y.trial,
                        "measure": measure,
                        "arm": y.arm,
                        "events": int(getattr(y, measure)),
                        "n": y.started,
                    }
                )
    for y in x[x.statistic == "COUNT_OF_PARTICIPANTS"].itertuples():
        rows.append(
            {
                "trial": y.trial,
                "measure": y.measure,
                "arm": y.arm,
                "events": int(y.value),
                "n": y.registered_n,
            }
        )
    all_rows = pd.concat([t, pd.DataFrame(rows)])
    out = []
    for (key, item), v in all_rows.groupby(["trial", "measure"]):
        ref = "placebo" if key == CEDAR else LIS
        ix = v.set_index("arm", verify_integrity=True)
        if set(ix.index) != set(N[key]):
            raise ValueError("Missing arm")
        a, n = map(int, ix.loc[CAN, ["events", "n"]])
        b, m = map(int, ix.loc[ref, ["events", "n"]])
        out.append(
            dict(
                trial=key,
                measure=item,
                reference=ref,
                a=a,
                n=n,
                b=b,
                m=m,
                per_100=100 * (a / n - b / m),
                **exact(a, n, b, m),
            )
        )
    return pd.DataFrame(out)


def get(data):
    if set(data) != set(N):
        raise ValueError("Changed trial list")
    f = []
    q = []
    r = []
    for k, z in data.items():
        f.extend(accountable(z["participantFlowModule"], k))
        outcomes = z["outcomeMeasuresModule"]["outcomeMeasures"]
        for ix, desc in ENDPOINTS[k].items():
            q.extend(collect(k, ix, outcomes[ix], desc))
        r.extend(reports(z["adverseEventsModule"], k))
    f, q, r = map(pd.DataFrame, (f, q, r))
    if q.duplicated(["trial", "arm", "measure", "visit"]).any():
        raise ValueError("Repeated trial observation")
    return f, q, r, safety(f, q, r)


def receipt():
    paths = [
        rank.LOCK,
        src.SOURCES,
        HERE / "memory_records.py",
        HERE / "memory_trials.py",
        *[P / n for n in NAMES],
    ]
    return {str(x.relative_to(HERE)): stamp(x) for x in paths}


def frozen():
    if json.loads(LOCK.read_text()) != receipt():
        raise ValueError("Changed trial extraction")
    return [pd.read_csv(P / n, float_precision="round_trip") for n in NAMES]


def run(cache, check):
    rank.frozen()
    values = get(src.records(cache, True))
    for f, x in zip(NAMES, values, strict=True):
        publish(P / f, x, check)
    publish(LOCK, receipt(), check)
    t = frozen()[-1]
    print(
        t.loc[
            t.measure.isin(["left", "ae", "low BP", "low BP with symptoms"])
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
