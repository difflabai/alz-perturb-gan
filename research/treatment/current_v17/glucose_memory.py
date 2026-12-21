"""Follow two previously scored SGLT drugs to cognitive comparisons, not diagnosis codes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from iteration_scope import local_imports, require_local

with local_imports():
    import glucose_memory_records as raw
    from glucose_memory_records import DAPA, EMPA, HERE, P, publish, rank, stamp
    from metabolic_math import holm
require_local(rank, raw)
D = "dapagliflozin"
E = "empagliflozin"
I = "intranasal insulin"
B = "both"
V = "placebo"
N = {EMPA: {I: 14, E: 12, B: 11, V: 10}, DAPA: {D: 30, V: 16}}
LABEL = {
    "Intranasal Insulin and Empagliflozin Placebo": I,
    "Empagliflozin and Intranasal Insulin Placebo": E,
    "Intranasal Insulin and Empagliflozin": B,
    "Placebo": V,
    "Dapagliflozin": D,
    "Matching Placebo": V,
}
ADAS = "ADAS-Cog 14"
COG = "PACC5"
MEASURES = {
    DAPA: {0: ("Ratio of Cerebral", "NAA/Cr")},
    EMPA: {
        0: ("Treatment-Related Serious", "serious treatment-related"),
        1: ("PACC5", COG),
        2: ("14-item", ADAS),
    },
}
MISSING = {
    18: "Lean Mass",
    20: "ADAS-Cog 14",
    21: "Trailmaking B",
    22: "Stroop Word Color",
    23: "Logical Memory II",
    24: "Number of Adverse Events",
    25: "Number of Discontinuations",
}
OUT = [
    "participants.csv",
    "registry.csv",
    "availability.csv",
    "factorial.csv",
    "cognition.csv",
    "exposure.csv",
]
LOCK = P / "evidence.json"
# In order: single oral drug, placebo, both, insulin alone.
CONTRAST = {
    "no insulin": [1, -1, 0, 0],
    "with insulin": [0, 0, 1, -1],
    "equal average": [0.5, -0.5, 0.5, -0.5],
    "interaction": [-1, 1, 1, -1],
}


def labels(trial, arms):
    d = {q["id"]: LABEL[q["title"]] for q in arms}
    if (
        set(d.values()) != set(N[trial])
        or len(d) != len(arms)
        or len(d) != len(N[trial])
    ):
        raise ValueError("Unknown treatment")
    return d


def counts(labels, x, field):
    z = {labels[r["groupId"]]: int(r[field]) for r in x}
    if len(z) != len(x) or set(z) != set(labels.values()) or min(z.values()) < 0:
        raise ValueError("Incomplete table")
    return z


def flow(trial, r):
    f = r["participantFlowModule"]
    g = labels(trial, f["groups"])
    (p,) = f["periods"]
    checks = {
        q["type"]: counts(g, q["achievements"], "numSubjects") for q in p["milestones"]
    }
    if checks["STARTED"] != N[trial]:
        raise ValueError("Different registry denominator")
    arms = r["adverseEventsModule"]["eventGroups"]
    a = labels(trial, arms)
    out = []
    for group in arms:
        key = a[group["id"]]
        n = N[trial][key]
        finished = checks["COMPLETED"][key]
        randomized = 32 if trial == DAPA and key == D else n  # Burns et al. Figure 1
        if n - finished != checks["NOT COMPLETED"][key] or any(
            group[x + "NumAtRisk"] != n for x in ["serious", "other", "deaths"]
        ):
            raise ValueError("Denominator mismatch")
        out.append(
            {
                "trial": trial,
                "arm": key,
                "randomized": randomized,
                "registry_started": n,
                "completed": finished,
                "missing_vs_randomized": randomized - finished,
                "serious": group["seriousNumAffected"],
                "other": group["otherNumAffected"],
                "deaths": group["deathsNumAffected"],
            }
        )
    return out


def registry(data):
    out = []
    available = []
    enrolled = []
    if set(data) != set(N):
        raise ValueError("Different trials")
    for key, r in data.items():
        enrolled.extend(flow(key, r))
        om = r["outcomeMeasuresModule"]["outcomeMeasures"]
        if key == DAPA:
            for i, title in MISSING.items():
                if (
                    title not in om[i]["title"]
                    or om[i]["reportingStatus"] != "NOT_POSTED"
                    or om[i].get("classes")
                ):
                    raise ValueError("New data, re-evaluate")
                available.append(
                    {
                        "trial": key,
                        "number": i,
                        "label": om[i]["title"],
                        "status": "not posted",
                        "window": om[i]["timeFrame"],
                    }
                )
        for number, (tag, name) in MEASURES[key].items():
            j = om[number]
            stats = (key, number) != (EMPA, 0)
            expected = (
                "12 weeks"
                if key == DAPA
                else "Week 8"
                if number == 0
                else "Baseline to Week 4"
            )
            if (
                tag not in j["title"]
                or j["timeFrame"] != expected
                or j.get("reportingStatus") != "POSTED"
                or j["paramType"] != ("MEAN" if stats else "NUMBER")
                or (stats and j.get("dispersionType") != "Standard Deviation")
            ):
                raise ValueError("Unexpected calculation")
            available.append(
                {
                    "trial": key,
                    "number": number,
                    "label": j["title"],
                    "status": "posted",
                    "window": j["timeFrame"],
                }
            )
            g = labels(key, j["groups"])
            (denom,) = j["denoms"]
            den = counts(g, denom["counts"], "value")
            (cat,) = j["classes"]
            (c,) = cat["categories"]
            v = c["measurements"]
            if len(v) != len(g) or {i["groupId"] for i in v} != set(g):
                raise ValueError("Incomplete results")
            for item in v:
                a = g[item["groupId"]]
                n = den[a]
                mean = float(item["value"])
                sd = float(item["spread"]) if stats else np.nan
                if (
                    not (1 < n <= N[key][a])
                    or not np.isfinite(mean)
                    or (stats and not sd > 0)
                    or (not stats and (not mean.is_integer() or not 0 <= mean <= n))
                ):
                    raise ValueError("Bad values")
                out.append(
                    {
                        "trial": key,
                        "measure": name,
                        "arm": a,
                        "window": j["timeFrame"],
                        "n": n,
                        "unit": j["unitOfMeasure"],
                        "mean_or_count": mean,
                        "sd": sd,
                        "change": key == EMPA and stats,
                    }
                )
    return pd.DataFrame(enrolled), pd.DataFrame(out), pd.DataFrame(available)


def welch(y, s, n, c):
    y, s, n, c = (np.asarray(x, dtype=float) for x in [y, s, n, c])
    if (
        y.shape != s.shape
        or n.shape != s.shape
        or c.shape != n.shape
        or y.ndim != 1
        or not np.isfinite([y, s, n, c]).all()
        or np.any(s < 0)
        or np.any(n <= 1)
        or np.any(n != np.floor(n))
        or abs(sum(c)) > 1e-11
    ):
        raise ValueError("Invalid contrast")
    v = (s * c) ** 2 / n
    if v.sum() <= 0:
        raise ValueError("No variation")
    d = c @ y
    se = np.sqrt(v.sum())
    df = v.sum() ** 2 / np.sum(v * v / (n - 1))
    half = se * t.ppf(0.975, df)
    return {
        "estimate": d,
        "low": d - half,
        "high": d + half,
        "df": df,
        "se": se,
        "p": 2 * t.sf(abs(d) / se, df),
    }


def bounds(y, n, total, c, limit):
    # All signed changes are expressed as benefit. Each unknown change may take either extreme.
    y, n, total, c = (np.asarray(v) for v in [y, n, total, c])
    if (
        not n.shape == total.shape == y.shape == c.shape
        or not np.isfinite([y, n, total, c]).all()
        or np.any(n > total)
        or np.any(n < 1)
        or limit <= 0
        or np.any(abs(y) > limit)
    ):
        raise ValueError("Bad bounds")
    fraction = n / total
    expected = (y * fraction) @ c
    limit = limit * (1.0 - fraction) @ np.abs(c)
    return expected - limit, expected + limit


def interaction(v):
    rows = []
    for measure, sign in [(ADAS, -1), (COG, 1)]:
        q = (
            v[(v.trial == EMPA) & (v.measure == measure)]
            .set_index("arm", verify_integrity=True)
            .loc[[E, V, B, I]]
        )
        if not q.change.all():
            raise ValueError("Not a change score")
        y = sign * q.mean_or_count.to_numpy()
        n = q.n.to_numpy()
        for name, c in CONTRAST.items():
            row = dict(measure=measure, comparison=name, **welch(y, q.sd, n, c))
            if measure == ADAS:
                for cap in [90, 85]:
                    row["worst_" + str(cap)], row["best_" + str(cap)] = bounds(
                        y, n, [N[EMPA][k] for k in q.index], c, cap
                    )
            rows.append(row)
    return pd.DataFrame(rows)


def compare(d, e, ix):
    if (
        set(d.measure)
        != {
            ADAS,
            "Stroop interference",
            "Trail Making B",
            "Delayed logical memory",
            "NAA/Cr",
            "Fat-free lean mass",
        }
        or not d.measure.is_unique
    ):
        raise ValueError("Recheck table 5")
    if len(e) != 3 or set(e.measure) != {ADAS, "Modified PACC5", "Daily activities"}:
        raise ValueError("Recheck table 4")
    if not (
        e.empa_low.le(e.empa)
        & e.empa_high.ge(e.empa)
        & e.other_low.le(e.other)
        & e.other_high.ge(e.other)
    ).all():
        raise ValueError("Invalid marginal estimate")
    rows = []
    for q in d[d.higher_better != 0].itertuples():
        lo, hi = sorted([q.low * q.higher_better, q.high * q.higher_better])
        rows.append(
            {
                "drug": D,
                "measure": q.measure,
                "week": q.week,
                "unit": q.unit,
                "source": "Published adjusted change",
                "estimate": q.estimate * q.higher_better,
                "low": lo,
                "high": hi,
                "p": q.p,
            }
        )
    for q in ix[ix.comparison == "no insulin"].itertuples():
        rows.append(
            {
                "drug": E,
                "measure": q.measure,
                "week": 4,
                "unit": "points" if q.measure == ADAS else "z-score",
                "source": "Registry change",
                "estimate": q.estimate,
                "low": q.low,
                "high": q.high,
                "p": q.p,
            }
        )
    out = pd.DataFrame(rows)
    main = out.measure == ADAS
    if (
        main.sum() != 2
        or len(out) != 6
        or not ((out.low < out.estimate) & (out.high > out.estimate)).all()
    ):
        raise ValueError("Wrong test grid")
    out["family"] = np.where(main, "main", "other")
    for ids in [main, ~main]:
        out.loc[ids, "holm"] = holm(out.loc[ids, "p"])
    out["clear_positive"] = (out.holm < 0.05) & (out.low > 0)
    return out


def exposure():
    _, orders, _ = rank.frozen()
    table = rank.read(rank.P / "panel.csv").set_index("name", verify_integrity=True)
    rows = []
    for drug in [D, E]:
        q = orders[(orders.drug == drug) & (orders.panel == "molecule")]
        ref = table.loc[drug]
        if ref.um != 1:
            raise ValueError("Changed model concentration")
        total = 158000 / ref.weight if drug == D else 259
        free = total * (0.09 if drug == D else 0.14)

        def pos(k, q=q):
            return int(q.loc[q.method == k, "rank"].item())

        rows.append(
            {
                "drug": drug,
                "model_nm": ref.um * 1000,
                "approx_total_peak_nm": total,
                "free_peak_nm": free,
                "multiple": ref.um * 1000 / free,
                "particle": pos("balanced_generated"),
                "measured": pos("balanced_direct"),
                "compressed": pos("balanced_projected"),
            }
        )
    return pd.DataFrame(rows)


def receipt():
    files = [
        HERE / "GLUCOSE_MEMORY_PLAN.md",
        HERE / "glucose_memory_records.py",
        HERE / "glucose_memory.py",
        HERE / "metabolic_math.py",
        rank.LOCK,
        raw.SOURCES,
        P / "dapagliflozin.csv",
        P / "empagliflozin.csv",
        *[P / k for k in OUT],
    ]
    return {str(f.relative_to(HERE)): stamp(f) for f in files}


def frozen():
    if json.loads(LOCK.read_text()) != receipt():
        raise ValueError("Changed evidence")
    return [pd.read_csv(P / n, float_precision="round_trip") for n in OUT]


def run(cache, check):
    flow, v, a = registry(raw.records(cache, True))
    x = interaction(v)
    t = compare(
        pd.read_csv(P / "dapagliflozin.csv"), pd.read_csv(P / "empagliflozin.csv"), x
    )
    for k, q in zip(OUT, [flow, v, a, x, t, exposure()], strict=True):
        publish(P / k, q, check)
    publish(LOCK, receipt(), check)
    frozen()
    print(t.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
