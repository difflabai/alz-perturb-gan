"""Cross-check care needs, treatment attrition, deaths and common active controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from iteration_scope import local_imports, require_local

with local_imports():
    import dad_data as data
    from dad_data import GL, HERE, JP, OUT, RSG, SAM, arm, one, publish, read, stamp
require_local(data)
PATCH = "NCT00423085"
STUDIES = {GL: (1,), JP: (1, 2), PATCH: (1, 2), RSG: (3,), SAM: (4,)}
TREATMENTS = {
    GL: "galantamine",
    JP: "galantamine",
    PATCH: "rivastigmine",
    RSG: "donepezil",
    SAM: "donepezil",
}
FILES = ("safety", "events", "risks", "pool", "missing", "function", "care")
LOCK = OUT / "clinical.json"
Z = norm.ppf(0.975)


def wilson(x, n):
    if not 0 <= x <= n or n < 1:
        raise ValueError("Invalid count")
    p = x / n
    den = 1 + Z**2 / n
    mid = (p + Z**2 / (2 * n)) / den
    h = Z / den * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2))
    return mid - h, mid + h


def difference(x, n, y, m):
    p = x / n
    q = y / m
    a, b = wilson(x, n)
    c, d = wilson(y, m)
    delta = p - q
    return {
        "active": x,
        "n": n,
        "placebo": y,
        "m": m,
        "risk": p * 100,
        "control": q * 100,
        "extra": delta * 100,
        "low": 100 * (delta - np.hypot(p - a, d - q)),
        "high": 100 * (delta + np.hypot(q - c, b - p)),
    }


def safety(k, u, index):
    trial = u["participantFlowModule"]
    period = trial["periods"][0]
    events = u["adverseEventsModule"]
    g = f"FG{index:03d}"
    h = f"EG{index:03d}"
    group = one(trial["groups"], id=g)
    a = one(events["eventGroups"], id=h)
    label = TREATMENTS[k] if index else "placebo"
    if any(label not in r["title"].lower() for r in (group, a)):
        raise ValueError("Review arm")
    if k == SAM and not a["title"].endswith("Period 1"):
        raise ValueError("No crossover")
    if k == PATCH and "24 Weeks" not in a["title"]:
        raise ValueError("No extension")

    def count(name):
        z = one(period["milestones"], type=name)["achievements"]
        return int(one(z, groupId=g)["numSubjects"])

    n = count("STARTED")
    completed = count("COMPLETED")
    lost = count("NOT COMPLETED")
    reasons = {
        z["type"].lower(): int(one(z["reasons"], groupId=g)["numSubjects"])
        for z in period["dropWithdraws"]
    }
    if n != completed + lost or sum(reasons.values()) != lost:
        raise ValueError("Incomplete follow-up " + k)
    status = {
        f"death_{j}": a.get(j, "") for j in ["deathsNumAffected", "deathsNumAtRisk"]
    }
    if not all((x != "") == (k == RSG) for x in status.values()):
        raise ValueError("Review additional death totals")
    n_safe = int(a["seriousNumAtRisk"])
    bad = int(a["seriousNumAffected"])
    drops = reasons["adverse event"] + reasons.get("serious adverse event", 0)
    row = {
        "trial": k,
        "arm": index,
        "name": group["title"],
        "safety_group": a["title"],
        "drug": label,
        "entered": n,
        "completed": completed,
        "incomplete": lost,
        "adverse_exit": drops,
        "death_exit": reasons.get("death", reasons.get("death of par.", "")),
        "closure": reasons.get("early study closure", ""),
        "safety_n": n_safe,
        "serious": bad,
        "death_outcome": "",
        "hr": "",
        "hr_low": "",
        "hr_high": "",
        "hr_p": "",
    }
    if k == RSG:
        if n_safe != a["deathsNumAtRisk"]:
            raise ValueError("Review death denominator")
        row["death_outcome"] = a["deathsNumAffected"]
    row["death_source"] = {GL: "primary endpoint", RSG: "event group"}.get(
        k, "not reported"
    )
    if k == GL:
        measure = u["outcomeMeasuresModule"]["outcomeMeasures"][1]
        r = one(measure["analyses"], statisticalMethod="Regression, Cox")
        if (
            measure["type"] != "PRIMARY"
            or "Deaths" not in measure["title"]
            or n_safe
            != int(one(measure["denoms"][0]["counts"], groupId=arm(index))["value"])
        ):
            raise ValueError("Mortality denominator")
        row["death_outcome"] = int(
            one(
                measure["classes"][0]["categories"][0]["measurements"],
                groupId=arm(index),
            )["value"]
        )
        if index:
            row.update(
                hr=float(r["paramValue"]),
                hr_low=float(r["ciLowerLimit"]),
                hr_high=float(r["ciUpperLimit"]),
                hr_p=float(r["pValue"]),
            )
    checks = []
    for kind, terms in [
        ("seriousEvents", ["Syncope", "Fall", "Hip fracture", "Femoral neck fracture"]),
        (
            "otherEvents",
            ["Nausea", "Weight decreased", "Fall", "Diarrhoea", "Vomiting"],
        ),
    ]:
        for term in terms:
            eligible = [
                v
                for v in events.get(kind, [])
                if v["term"].casefold() == term.casefold()
            ]
            tag = {
                "trial": k,
                "arm": index,
                "name": group["title"],
                "kind": kind,
                "term": term,
            }
            if not eligible:
                checks.append(tag | {"count": "", "n": "", "percent": ""})
                continue
            (termdata,) = eligible
            stat = one(termdata["stats"], groupId=h)
            if not 0 <= stat["numAffected"] <= stat["numAtRisk"]:
                raise ValueError("Invalid event count")
            checks.append(
                tag
                | {
                    "count": stat["numAffected"],
                    "n": stat["numAtRisk"],
                    "percent": 100 * stat["numAffected"] / stat["numAtRisk"],
                }
            )
    return row, checks


def risks(x, events):
    out = []
    for key, g in x.groupby("trial", sort=False):
        rows = g.set_index("arm", verify_integrity=True)
        placebo = rows.loc[0]
        for j in STUDIES[key]:
            r = rows.loc[j]
            for field, den in [
                ("incomplete", "entered"),
                ("adverse_exit", "entered"),
                ("serious", "safety_n"),
                ("death_outcome", "safety_n"),
            ]:
                if r[field] == "":
                    continue
                diff = difference(r[field], r[den], placebo[field], placebo[den])
                out.append(
                    dict(
                        trial=key,
                        arm=j,
                        field=field,
                        review=field == "serious" and diff["extra"] >= 2,
                        **diff,
                    )
                )
            for (kind, term), v in events[events.trial == key].groupby(
                ["kind", "term"], sort=True
            ):
                u = v.set_index("arm", verify_integrity=True)
                if u.at[j, "count"] == "" or u.at[0, "count"] == "":
                    continue
                diff = difference(
                    u.at[j, "count"], u.at[j, "n"], u.at[0, "count"], u.at[0, "n"]
                )
                out.append(
                    dict(
                        trial=key, arm=j, field=kind + " " + term, review=False, **diff
                    )
                )
    return pd.DataFrame(out)


def weighted(e, se, tau):
    if (
        not len(e)
        or len(se) != len(e)
        or np.any(se <= 0)
        or tau < 0
        or not np.isfinite([e, se]).all()
    ):
        raise ValueError("Invalid uncertainty")
    w = 1 / (se**2 + tau**2)
    mean = w @ e / w.sum()
    error = 1 / np.sqrt(w.sum())
    return {
        "studies": len(e),
        "tau": tau,
        "estimate": mean,
        "se": error,
        "low": mean - Z * error,
        "high": mean + Z * error,
    }


def combine(p):
    z = p[p.role == "donepezil"].set_index("trial", verify_integrity=True)
    if (
        set(z.index) != {RSG, SAM}
        or not z.visit.eq("Week 24").all()
        or not z.y_level.astype(float).eq(95).all()
        or not z.drug.eq("donepezil").all()
    ):
        raise ValueError("Wrong studies or intervals")
    e = z.y.to_numpy(float)
    se = (z.y_high.to_numpy(float) - z.y_low.to_numpy(float)) / (2 * Z)
    if not np.allclose(
        (z.y_high.to_numpy(float) + z.y_low.to_numpy(float)) / 2, e, rtol=0, atol=0.06
    ):
        raise ValueError("Asymmetry")
    rows = []
    for omit in ("none", RSG, SAM):
        mask = z.index != omit
        for tau in [0, 0.5, 1, 1.5, 2, 2.5, 3] if omit == "none" else [0]:
            rows.append(dict(omitted=omit, **weighted(e[mask], se[mask], tau)))
    return pd.DataFrame(rows)


def sensitivity(p, safe):
    results = []
    s = safe.set_index(["trial", "arm"], verify_integrity=True)
    for r in p[p.trial.isin(STUDIES)].itertuples():
        if r.active_id not in STUDIES[r.trial]:
            continue
        a = s.loc[r.trial, r.active_id]
        b = s.loc[r.trial, 0]
        missing_a = 1 - a.completed / a.entered
        missing_b = 1 - b.completed / b.entered
        if missing_a <= 0 or missing_b <= 0:
            raise ValueError("No loss of follow-up")
        # Deliberate stress assumptions on the reported point differences only.
        # Completion is a proxy for observation. It is not identical to observation.
        results.append(
            dict(
                trial=r.trial,
                drug=r.drug,
                active_id=r.active_id,
                estimate=r.y,
                noncompletion_active=missing_a,
                noncompletion_control=missing_b,
                erase_active_only=r.y / missing_a,
                erase_symmetric=r.y / (missing_a + missing_b),
                **{f"deficit_{v}": r.y - missing_a * v for v in (2, 5, 10, 15, 20)},
            )
        )
    return pd.DataFrame(results)


def intervals(y, na, nb, sa, sb, source):
    va = sa**2 / na
    vb = sb**2 / nb
    df = (va + vb) ** 2 / (va**2 / (na - 1) + vb**2 / (nb - 1))
    width = t.ppf(0.975, df) * np.sqrt(va + vb)
    return {
        "source": source,
        "active_n": na,
        "control_n": nb,
        "sd_active": sa,
        "sd_control": sb,
        "estimate": y,
        "low": y - width,
        "high": y + width,
    }


def function(p):
    rows = []
    for r in p[p.trial.isin([GL, PATCH, JP])].itertuples():
        if r.y_spread != "Standard Deviation" or r.y_row_type != "change":
            raise ValueError("Wrong spread")
        meta = {"trial": r.trial, "active_id": r.active_id}
        rows.append(
            meta
            | intervals(
                r.y_display_difference,
                r.y_active_n,
                r.y_control_n,
                r.y_active_spread,
                r.y_control_spread,
                "registry",
            )
        )
        if r.trial == GL:
            # Hager et al., Figure 4 month 24 LOCF and results text.
            rows.append(
                meta
                | intervals(r.y_display_difference, 810, 822, 17.25, 18.27, "figure 4")
            )
    return pd.DataFrame(rows)


def care(m):
    rows = []
    for index, name in [(5, "care days"), (6, "institution")]:
        z = m[index]
        if (name == "care days" and z["unitOfMeasure"] != "Days") or (
            name == "institution" and "Institutional" not in z["title"]
        ):
            raise ValueError("Wrong endpoint")
        for c in z["classes"]:
            tag = c["title"].split(" - ")[-1]

            def take(j, z=z, c=c):
                r = one(c["categories"][0]["measurements"], groupId=arm(j))
                d = one(z["denoms"][0]["counts"], groupId=arm(j))
                return float(r["value"]), int(d["value"])

            a, n = take(1)
            b, l = take(0)
            rows.append(
                {
                    "endpoint": name,
                    "visit": tag,
                    "active": a,
                    "placebo": b,
                    "n": n,
                    "m": l,
                    "difference": a - b,
                }
            )
    return pd.DataFrame(rows)


def receipt():
    return {
        str(f.relative_to(HERE)): stamp(f)
        for f in [
            HERE / "dad_clinical.py",
            OUT / "pairs.csv",
            OUT / "selection.json",
            *[OUT / (k + ".csv") for k in FILES],
        ]
    }


def run(folder, check):
    if not folder:
        if not check or receipt() != json.loads(LOCK.read_bytes()):
            raise ValueError("Expected registered outcomes")
        return
    u = data.registry(folder)
    p = read(OUT / "pairs.csv")
    a, b = [], []
    for k, indices in STUDIES.items():
        for i in (0, *indices):
            row, z = safety(k, u[k], i)
            a.append(row)
            b.extend(z)
    x, y = pd.DataFrame(a), pd.DataFrame(b)
    tables = [
        x,
        y,
        risks(x, y),
        combine(p),
        sensitivity(p, x),
        function(p),
        care(u[GL]["outcomeMeasuresModule"]["outcomeMeasures"]),
    ]
    for name, v in zip(FILES, tables, strict=True):
        publish(OUT / (name + ".csv"), v, check)
    publish(LOCK, receipt(), check)
    print(tables[3].round(2).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
