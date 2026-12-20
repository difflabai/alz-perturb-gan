"""Read only the matched entries in the selected human neuron panel."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from survival_base import HERE, P, save, stamp, table
from survival_names import run as audit
from survival_names import sheet

COLS = ["ipsc", "mtt", "astrocyte", "progenitor"]


def read(path):
    audit(path, True)
    mapping = table(P / "external_names.csv")
    wb, q = sheet(path)
    data = list(q.values)
    wb.close()
    if data[3][:5] != (
        "Compound",
        "iPSCs",
        "NCRM-1 Neurons",
        "Fetal Astrocytes",
        "NSC",
    ):
        raise ValueError("Source layout")
    m = mapping[mapping.key.notna()].copy().reset_index(drop=True)
    rows = []
    for i, k in zip(m.row, m.source, strict=True):
        if data[i - 1][0].strip() != k:
            raise ValueError("Unexpected row")
        rows.append(data[i - 1][1:5])
    m[COLS] = np.array(rows, float)
    if not np.isfinite(m[COLS]).all().all():
        raise ValueError("Missing matched result")
    return m


def classify(x):
    a = x.copy()
    a["earlier_status"] = np.select(
        [a.both.eq(True), a.both.eq(False)], ["Both", "Other"], default="Unknown"
    )
    a["over50"] = a.mtt.gt(50)
    a["over30"] = a.mtt.gt(30)
    return a


def summary(t):
    out = []
    for scope, raw in [("Direct", t[t.reason.eq("direct")]), ("Expanded", t)]:
        for k, w in [("All", raw)] + [
            (k, raw[raw.earlier_status == k]) for k in ["Both", "Other", "Unknown"]
        ]:
            v = w[w.very_low]
            out.append(
                {
                    "scope": scope,
                    "alert": k,
                    "n": len(w),
                    "families": w.family.nunique(),
                    "over50": w.over50.sum(),
                    "over30": w.over30.sum(),
                    "families50": w.family[w.over50].nunique(),
                    "families30": w.family[w.over30].nunique(),
                    "ipsc50": w.ipsc.gt(50).sum(),
                    "astrocyte50": w.astrocyte.gt(50).sum(),
                    "progenitor50": w.progenitor.gt(50).sum(),
                    "very_low": len(v),
                    "very_low50": v.over50.sum(),
                    "very_low30": v.over30.sum(),
                }
            )
    return pd.DataFrame(out)


def run(path, check):
    s = read(path) if path else table(P / "external.csv")
    w = table(P / "outcomes.csv")
    y = s.merge(w, on=["key", "name"], how="left", validate="1:1")
    if (
        not y.key.equals(s.key)
        or y.survival.isna().any()
        or not np.isfinite(s[COLS]).all().all()
    ):
        raise ValueError("Coverage changed")
    t = classify(y)
    q = summary(t)
    r = q[q.scope.eq("Direct") & q.alert.eq("Both")].iloc[0]
    d = {
        "n_alerts": int(w.both.eq(True).sum()),
        "available": int(r.n),
        "eligible": bool(r.families >= 3),
        "supported": bool(r.families >= 3 and r.families50 >= 2),
        "files": {
            p.name: stamp(p)
            for p in [
                HERE / "SURVIVAL_OTHER_PLAN.md",
                HERE / "survival_other.py",
                HERE / "survival_names.py",
                P / "external_names.csv",
                P / "outcomes.csv",
            ]
        },
    }
    if path:
        save(P / "external.csv", s, check)
    d["files"]["external.csv"] = stamp(P / "external.csv")
    for f, x in [
        ("external.csv", s),
        ("external_check.csv", t),
        ("external_summary.csv", q),
        ("external_decision.json", d),
    ]:
        save(P / f, x, check)
    print(int(r.n), int(r.over50), int(r.over30), d["supported"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("path", type=Path, nargs="?")
    a.add_argument("--check", action="store_true")
    p = a.parse_args()
    if p.path is None and not p.check:
        a.error("Provide the original sheet to rebuild")
    run(**vars(p))
