"""Check TEAM-AD outcomes directly against both the trial record and the journal tables."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import vitamin_panel as panel
    from vitamin_panel import P, publish, stamp
require_local(panel)
T = "NCT00235716.json"
J = "4109898.s3.xml"
C = "6722429.s3.xml"
SHA = {
    T: "c02378aa67b805b36bbb51ee2df7023911a29b4c915e52d76c75d546a0583bfb",
    J: "04e3878c450f3a99d8f3d8c776e95daea6ebd64b45a54337be3c5dc5c654eb82",
    C: "5fabef4aaec9cfbe140f28cf01b898660b443002942c0a25ec5027e662b2b051",
}
URL = {
    k: (
        "https://clinicaltrials.gov/api/v2/studies/" + k[:-5]
        if k == T
        else "https://pmc-oa-opendata.s3.amazonaws.com/PMC"
        + k.split(".")[0]
        + ".1/PMC"
        + k.split(".")[0]
        + ".1.xml"
    )
    for k in SHA
}
NAMES = ["Vitamin E", "Memantine", "Vitamin E + Memantine", "Placebo"]
KEYS = ["vitamin", "memantine", "both", "placebo"]
OG = [f"OG{i:03d}" for i in range(4)]
SCALENAMES = [
    "ADCS-ADL",
    "dependence",
    "MMSE",
    "ADAS-cog",
    "NPI",
    "care hours",
    "death",
]
OUTPUTS = ["participants", "effects", "visits"]
INFO = P / "trial.json"


def words(t):
    return " ".join("".join(t.itertext()).split())


def cols(t):
    return [[words(k) for k in v] for v in t.iter("tr")]


def num(a):
    return float(a.replace("−", "-"))


def first(r):
    return [int(s.split()[0]) for s in r[1:]]


def size(r):
    return [int(re.search(r"n = (\d+)", s)[1]) for s in r[1:]]


def interval(s):
    v, c = s.split(" (")
    return [num(v), *map(num, c.rstrip(")").split(" to "))]


def ordered(key, items, ids=OG, cast=int):
    by = {q["groupId"]: cast(q[key]) for q in items}
    if set(by) != set(ids) or len(by) != len(items):
        raise ValueError("Check group identities")
    return [by[k] for k in ids]


def values(row):
    if len(row["categories"]) != 1:
        raise ValueError("Review categories")
    return ordered("value", row["categories"][0]["measurements"], cast=float)


def csf(path):
    t = cols(next(ET.parse(path).iter("table-wrap")))
    if t[0][-2] != "CSF (ng/ml)":
        raise ValueError("Units changed")
    vals = {int(q[-5]): float(q[-2]) for q in t[1:] if "±" not in q[-2]}
    if set(vals) != set(range(1, 23)):
        raise ValueError("Check the concentration table")
    # Preserve the zero. The paper excludes participant 10 for noncompliance.
    vals.pop(10)
    median = float(np.median(list(vals.values())))
    nm = median * 1000 / 179.307
    if round(nm) != panel.CSF[panel.M] or panel.CSF[panel.E] != round(29.2):
        raise ValueError("Prompt concentration changed")
    return {
        "n": len(vals),
        "memantine_ng_ml": median,
        "memantine_nm": nm,
        "alpha_background_nm": 29.2,
        "alpha_source": "https://pubmed.ncbi.nlm.nih.gov/1984352/",
    }


def clinical(record, paper):
    root = ET.parse(paper)
    a, b, c = map(cols, root.iter("table-wrap"))
    txt = words(root.getroot())
    for marker in [
        "2.27 years",
        "DL-alpha-tocopheryl acetate",
        "negative treatment interaction between alpha tocopherol and memantine was detected on the primary outcome (P = .03)",
    ]:
        if marker not in txt:
            raise ValueError("Review trial narrative")
    obj = json.loads(record.read_bytes())
    if obj["protocolSection"]["identificationModule"]["nctId"] != T[:-5]:
        raise ValueError("Wrong trial")
    trial = obj["resultsSection"]
    m = trial["outcomeMeasuresModule"]["outcomeMeasures"]
    if (
        len(m) != 7
        or "ADCS/ADL" not in m[0]["description"]
        or "Dependence Scale" not in m[1]["title"]
        or m[5]["unitOfMeasure"] != "hours per day"
    ):
        raise ValueError("Trial measures changed")
    n = [ordered("value", g["denoms"][0]["counts"]) for g in m]
    for g in m:
        if {k["id"]: k["title"] for k in g["groups"]} != dict(
            zip(OG, NAMES, strict=True)
        ):
            raise ValueError("Reordered arms")
    f = trial["participantFlowModule"]
    flow = [q["id"] for q in f["groups"]]
    if [q["title"].removesuffix(" (Namenda)") for q in f["groups"]] != NAMES or b[0][
        1:
    ] != NAMES:
        raise ValueError("Flow mismatch")
    counts = {
        p["type"]: ordered("numSubjects", p["achievements"], flow)
        for p in f["periods"][0]["milestones"]
    }
    if (
        not counts["STARTED"] == size(a[0]) == size(c[0]) == n[6]
        or n[0] != size(b[1])
        or n[0] != n[1]
        or n[2] != size(b[9])
        or n[3] != size(b[15])
    ):
        raise ValueError("Trial denominators")
    z = m[0]["classes"]
    if (
        z[-1]["title"] != "Average change from baseline"
        or c[9][0] != c[2][0]
        or c[8][0] != "Serious adverse events"
        or c[15][0] != "Death"
    ):
        raise ValueError("Confirm safety rows and change")
    visits = []
    for month, q in enumerate(z[:-1], 1):
        if q["title"] != f"{6 * month} months minus baseline":
            raise ValueError("Expected six month cadence")
        visits.append(dict(month=month * 6, **dict(zip(KEYS, values(q), strict=True))))
    if len(visits) != 8:
        raise ValueError("Missing time")
    # T2 gives a placebo follow-up mean outside its printed confidence limits.
    # Check the prespecified modelled change and contrasts against the registry instead.
    x, l, h = interval(b[3][4])
    change = values(z[-1])
    np.testing.assert_allclose(change, [num(q.split()[0]) for q in b[5][1:]])
    np.testing.assert_allclose(values(m[6]["classes"][0]), first(c[15]))
    p = pd.DataFrame(
        {
            "arm": KEYS,
            "assigned": counts["STARTED"],
            "male": first(a[2]),
            "completed": counts["COMPLETED"],
            "primary": n[0],
            "change": change,
            "more_help": values(m[1]["classes"][0]),
            "serious_people": first(c[9]),
            "deaths": first(c[15]),
            "fall_events": first(c[6]),
            "bleeding_events": first(c[7]),
            "serious_fall_events": first(c[26]),
            "serious_bleeding_events": first(c[27]),
            "serious_infection_events": first(c[30]),
        }
    )
    dep = m[1]["analyses"]
    if (
        len(dep) != 1
        or dep[0]["statisticalMethod"] != "Log Rank"
        or set(dep[0]["groupIds"]) != set(OG)
    ):
        raise ValueError("Wrong dependence test")
    rows = []
    for i in [0, 2, 3, 4, 5, 6]:
        contrasts = [(0, 3), (1, 3), (2, 3)]
        if i != 6:
            contrasts += [(2, 0), (2, 1), (0, 1)]
        mean = values(m[i]["classes"][-1])
        for (left, right), q in zip(contrasts, m[i]["analyses"], strict=True):
            # Registry omits the sidedness tag only for MMSE, combination vs vitamin E. Both limits are present.
            if (
                set(q["groupIds"]) != {OG[left], OG[right]}
                or float(q["ciPctValue"]) != 95
                or q.get("ciNumSides")
                != (None if (i, left, right) == (2, 2, 0) else "TWO_SIDED")
            ):
                raise ValueError("Wrong contrast")
            estimate, lo, hi, pval = [
                float(q[k])
                for k in ("paramValue", "ciLowerLimit", "ciUpperLimit", "pValue")
            ]
            if i != 6:
                note = q["estimateComment"].lower()
                if (
                    "adjusted for 6" not in q["pValueComment"]
                    or NAMES[left].lower()
                    + " group minus the "
                    + NAMES[right].lower()
                    + " group"
                    not in note
                ):
                    raise ValueError("Review contrast order")
                if abs(estimate - mean[left] + mean[right]) > 0.015:
                    raise ValueError("Check direction")
                if i in [0, 2, 3] and right == 3:
                    k = {0: 6, 2: 12, 3: 18}[i]
                    np.testing.assert_allclose(
                        [estimate, lo, hi, pval],
                        [*interval(b[k][left + 1]), num(b[k + 2][left + 1])],
                    )
            rows.append(
                {
                    "measure": SCALENAMES[i],
                    "kind": "HR" if i == 6 else "difference",
                    "left": KEYS[left],
                    "right": KEYS[right],
                    "left_n": n[i][left],
                    "right_n": n[i][right],
                    "estimate": estimate,
                    "lower": lo,
                    "upper": hi,
                    "p": pval,
                    "adjusted": i != 6,
                    "ci_sides": q.get("ciNumSides", "unspecified"),
                }
            )
    results = pd.DataFrame(rows)
    delta = (
        results[(results.measure == "ADCS-ADL") & (results.right == "placebo")]
        .set_index("left")
        .estimate
    )
    info = {
        "mean_followup_years": 2.27,
        "dependence_p": float(dep[0]["pValue"]),
        "interaction": float(delta.both - delta.vitamin - delta.memantine),
        "interaction_p": 0.03,
        "placebo_entry_outside_interval": not l <= x <= h,
    }
    return p, results, pd.DataFrame(visits), info


def checked():
    info = json.loads(INFO.read_bytes())
    paths = [P / (k + ".csv") for k in OUTPUTS]
    if (
        info["tables"] != {p.name: stamp(p) for p in paths}
        or info["sha256"] != SHA
        or info["urls"] != URL
        or info["parser"] != stamp(Path(__file__))
    ):
        raise ValueError("Trial inputs changed")
    return *[panel.read(p) for p in paths], info


def run(cache, check):
    if not cache:
        if not check:
            raise ValueError("Use the saved source files")
        checked()
        return
    if any(stamp(cache / k) != s for k, s in SHA.items()):
        raise ValueError("Review the source snapshot")
    a, b, v, info = clinical(cache / T, cache / J)
    files = {}
    for k, t in zip(OUTPUTS, [a, b, v], strict=True):
        path = P / (k + ".csv")
        publish(path, t, check)
        files[path.name] = stamp(path)
    publish(
        INFO,
        dict(
            sha256=SHA,
            urls=URL,
            parser=stamp(Path(__file__)),
            tables=files,
            exposure=csf(cache / C),
            **info,
        ),
        check,
    )
    checked()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
