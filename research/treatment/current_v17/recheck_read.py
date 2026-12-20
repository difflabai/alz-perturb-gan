"""Align public data on a submitted sample. Separate first and other scores from later labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import recheck_chem as chem
import recheck_first as screen
import recheck_ids as ids
from recheck_ids import (
    EXTRA,
    FIRST,
    HERE,
    LATER,
    OPTIONAL,
    D,
    P,
    calls,
    save,
    stamp,
    table,
)

HEAD = (
    ["Deposited score", "Efficacy", "Negative log AC50", "Inhibition", "Fit quality"]
    if D == "alz"
    else ["Deposited score", "Minimum", "Mean", "Active fraction", "Negative range"]
)
KERNELS = [
    "Morgan neighbors",
    "Morgan ridge",
    "MACCS ridge",
    "ChemBERTa",
    "ALZ networks",
]
CROSS = ["AID " + str(i) for i in EXTRA]
FEATURES = HEAD + KERNELS + CROSS
AUX = ["Original call", "Agreement count"] if D != "alz" else ["Original call"]
YES, NO, OPEN = calls.YES, calls.NO, calls.OPEN


def number(x):
    return calls.e.number(x) if x else np.nan


def direct(r):
    tag = r["PUBCHEM_ACTIVITY_OUTCOME"]
    score = number(r["PUBCHEM_ACTIVITY_SCORE"])
    flag = calls.active(r)
    baseline = [float(flag == YES) if flag != OPEN else np.nan]
    if D == "alz":
        if ids.discovery(r) != YES:
            raise ValueError("Different primary")
        raw = [
            score,
            number(r["Efficacy"]),
            -number(r["Fit_LogAC50"]),
            -number(r["Max_Response"]),
            number(r["Fit_R2"]),
        ]
        extra = {
            "readings": 1,
            "primary": tag,
            "potency": number(r["Potency"]),
            "curve": r["Curve_Description"],
        }
    else:
        screen.single(r)
        vec = np.array([calls.e.number(v) for v in calls.replications(r) if v])
        if not len(vec):
            raise ValueError("Missing all first curves")
        agree = int((vec >= calls.REQUIRED[ids.PANEL][1]).sum())
        raw = [score, vec.min(), vec.mean(), agree / len(vec), -np.ptp(vec)]
        baseline.append(agree)
        extra = {
            "readings": len(vec),
            "primary": tag,
            "observed": "|".join(v for v in calls.replications(r) if v),
        }
    return dict(
        **dict(zip(HEAD + AUX, raw + baseline, strict=True)),
        **extra,
        revised=screen.revised(r),
    )


def sampled(folder, i, index):
    seen = set()
    rows = {}
    for sid, cid, _, h, line in ids.read(folder, i):
        if sid not in index:
            continue
        if sid in seen:
            raise ValueError("Repeated substance")
        seen.add(sid)
        if cid == index[sid]:
            rows[sid] = dict(zip(h, line, strict=True))
    if i in [FIRST, *LATER] and len(rows) != len(index):
        raise ValueError("Incomplete match")
    return rows


def first(folder, t):
    index = t.set_index("sid", verify_integrity=True).cid.to_dict()
    raw = sampled(folder, FIRST, index)
    a = t[["sid", "cid", "first"]].copy()
    for row in t.itertuples():
        q = raw[row.sid]
        if (
            q["PUBCHEM_EXT_DATASOURCE_SMILES"] != row.submitted
            or ids.discovery(q) != row.first
        ):
            raise ValueError("Changed first submission")
    a = pd.concat([a, pd.DataFrame([direct(raw[s]) for s in t.sid])], axis=1)
    for f, i in zip(CROSS, EXTRA, strict=True):
        other = sampled(folder, i, index)
        a[f] = [
            number(other[s]["PUBCHEM_ACTIVITY_SCORE"]) if s in other else np.nan
            for s in t.sid
        ]
    if a[HEAD + CROSS].isna().all().any() or np.isinf(a[HEAD + CROSS]).any().any():
        raise ValueError("Missing assay")
    return a


def later(folder, t):
    idx = t.set_index("sid", verify_integrity=True).cid.to_dict()
    records = []
    col = [
        "sid",
        "aid",
        "call",
        "activity",
        "phenotype",
        "score",
        "type",
        "qualifier",
        "concentration",
    ]
    for i in LATER + OPTIONAL:
        matched = sampled(folder, i, idx)
        for sid, r in sorted(matched.items()):
            call = (
                calls.inhibitor(r)
                if i == 1460
                else calls.clean(r)
                if i in [624133, 624134, 1463, 720724]
                else calls.active(r)
            )
            name = next(
                (k for k in ("AC50_uM", "AbsAC35_uM", "Potency") if k in r), None
            )
            if name is None:
                raise ValueError("Missing concentration")
            records.append(
                (
                    sid,
                    i,
                    call,
                    r["PUBCHEM_ACTIVITY_OUTCOME"],
                    r.get("Phenotype", ""),
                    number(r["PUBCHEM_ACTIVITY_SCORE"]),
                    name,
                    r.get(name.replace("_uM", "_Qualifier"), "")
                    if name != "Potency"
                    else "",
                    number(r[name]),
                )
            )
    r = pd.DataFrame(records, columns=col)
    tests = r.pivot(index="sid", columns="aid", values="call").loc[t.sid, LATER]
    if tests.isna().any().any():
        raise ValueError("Missing follow-up")
    return r, tests.apply(lambda row: calls.require(row.tolist()), axis=1).to_dict()


def receipt():
    files = [
        P / "source.json",
        P / "materials.json",
        P / "network.json",
        P / "first.csv.gz",
        P / "later.csv.gz",
        P / "answers.csv",
        HERE / "RECHECK_FIT_PLAN.md",
        HERE / "recheck_read.py",
        HERE / "recheck_first.py",
    ]
    return {p.name: stamp(p) for p in files}


def frozen():
    t, a, q = chem.frozen()
    if json.loads((P / "panel.json").read_text()) != receipt():
        raise ValueError("Changed responses")
    x = (
        table(P / "first.csv.gz", dtype={"cid": str})
        .set_index("sid", verify_integrity=True)
        .loc[t.sid]
        .reset_index()
    )
    y = (
        table(P / "answers.csv", dtype={"cid": str})
        .set_index("sid", verify_integrity=True)
        .loc[t.sid]
        .reset_index()
    )
    for w in [x, y]:
        if not np.array_equal(w.sid, t.sid) or not np.array_equal(w.cid, t.cid):
            raise ValueError("Submission mapping")
    if not y.result.isin([YES, NO, OPEN]).all():
        raise ValueError("Unknown classification")
    return t, a, q, x, y


def run(folder, check):
    t = ids.frozen()
    x = first(folder, t)
    r, target = later(folder, t)
    y = t[["sid", "cid"]].assign(result=t.sid.map(target))
    for name, vals in [("first.csv.gz", x), ("later.csv.gz", r), ("answers.csv", y)]:
        save(P / name, vals, check)
    save(P / "panel.json", receipt(), check)
    q, *_ = frozen()
    print(
        D,
        len(t),
        len(q),
        "verified labels and",
        len(FEATURES),
        "input definitions",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
