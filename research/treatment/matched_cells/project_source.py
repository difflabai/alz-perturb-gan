"""Derive other-line scores without loading a target expression outcome."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fixed import GROUP, HERE, LEVEL, LINE, ROOT, STUDY, THRESHOLDS, emit, frame, read

sys.path.insert(0, str(ROOT / "individual_wells"))
from project import group, project
from tables import rank

ROSTER = "2c332cf974ff437f9f16e864db83cc51cd3e7b60f18979d29263db21e1d0df36"
from pairs import choices

PLATE = [*GROUP, "rna_plate"]
BOTH = ["key", "purpose", "low", "high", "line"]


def selected(a):
    """One pair per drug and question. Choose concentrations from support alone."""
    own = a[~a.blocked & a.line.eq(LINE)]
    x = a[a.source & ~a.blocked]
    if set(own.rna_plate) & set(x.rna_plate) or LINE in set(x.line):
        raise ValueError("Leakage")
    support = {}
    for (k, d, l), n in x.groupby(GROUP).rna_plate.nunique().items():
        if n >= 2:
            support.setdefault(k, {}).setdefault(d, set()).add(l)
    df = frame(HERE / "cohort.csv")
    out = []
    for row in df.itertuples():
        cases = []
        if row.status == "entered":
            cases.append(("benchmark", row.low, row.high, row.lines))
        if row.lab == "Too little data" and row.blood_lines > 0:
            cases.append(("blood", row.blood_low, row.blood_high, row.blood_lines))
        if row.nearby > 0:
            z = choices(
                support[row.key],
                row.plan_cap,
                desired=(row.plan_low, row.plan_high),
                tolerance=1.25,
            )
            gap, lo, hi, ls = next((e for e in z if len(e[-1]) >= 3), z[0])
            cases.append(("exact plan" if gap == 1 else "near plan", lo, hi, len(ls)))
        for kind, lo, hi, n in cases:
            lines = sorted(support[row.key][lo] & support[row.key][hi])
            if n != len(lines) or hi < 2 * lo:
                raise ValueError("Lost support")
            for line in lines:
                for v in (lo, hi):
                    out.append(
                        {
                            "key": row.key,
                            "purpose": kind,
                            "low": lo,
                            "high": hi,
                            "pert_dose": v,
                            "line": line,
                        }
                    )
    jobs = pd.DataFrame(out)
    if jobs.duplicated([*BOTH, "pert_dose"]).any():
        raise ValueError("duplicate")
    work = (
        x.merge(jobs[GROUP].drop_duplicates(), on=GROUP, validate="m:1")
        .sort_values("sample_id")
        .reset_index(drop=True)
    )
    return work, own, jobs


def score(frame, values, by, d):
    out, v = group(frame, values, by)
    for col in THRESHOLDS:
        out[col] = project(v, d[col].to_numpy())
    return out


def summarise(plate, z, d, exclude=False):
    if exclude:
        plate = plate[~plate.shared_project]
        plate = plate[plate.groupby(GROUP).rna_plate.transform("size").ge(2)]
        if not len(plate):
            return pd.DataFrame()
        z = z[plate.index]
        plate = plate.reset_index(drop=True)
    later = plate.groupby(GROUP)["rank"].transform("min").ne(plate["rank"])
    f = score(plate[~later], z[~later], GROUP, d).rename(
        columns={c: "first_" + c for c in THRESHOLDS}
    )
    r = score(plate[later], z[later], GROUP, d).rename(
        columns={c: "later_" + c for c in THRESHOLDS}
    )
    t = plate.groupby(GROUP, as_index=False).agg(
        plates=("rna_plate", "size"),
        detections=("detections", "sum"),
        projects=("project_code", lambda x: "/".join(sorted(set(x)))),
    )
    a = t.merge(f, on=GROUP, validate="1:1").merge(r, on=GROUP, validate="1:1")
    if len(a) != len(t) or a.plates.min() < 2:
        raise ValueError("Insufficient repeats")
    return a


def prepare(cache, check=False):
    a = read(cache / f"{STUDY}-detections.csv.gz")
    w, own, jobs = selected(a)
    d = frame("repurpose/contrasts.csv.gz")
    with np.load(cache / "instances.npz", allow_pickle=False) as f:
        s = f["ids"]
        if hashlib.sha256("\n".join(s).encode()).hexdigest() != ROSTER:
            raise ValueError("Changed samples")
        np.testing.assert_array_equal(f["genes"], d.gene)
        index = pd.Index(s).get_indexer(w.sample_id)
        if index.min() < 0 or not w.sample_id.is_unique:
            raise ValueError("Lost ID")
        y = f["values"][index]
    if not np.isfinite(y).all() or (y == -666).any() or y.dtype != np.float32:
        raise ValueError("Invalid expression")
    emit(
        "matrix.json",
        {
            "study": STUDY,
            "rows": len(y),
            "lines": w.line.nunique(),
            "plates": w.rna_plate.nunique(),
            "genes": y.shape[1],
            "ids": hashlib.sha256("\n".join(w.sample_id).encode()).hexdigest(),
            "data": hashlib.sha256(y.tobytes()).hexdigest(),
        },
        check,
    )
    wells, v = group(w, y.astype(float), PLATE + ["rna_well"])
    p, z = group(wells, v, PLATE)
    p = p.join(
        w.groupby(PLATE).agg(
            detections=("sample_id", "size"),
            wells=("rna_well", "nunique"),
            project_code=("project_code", "first"),
        ),
        on=PLATE,
        validate="1:1",
    )
    p["rank"] = p.rna_plate.map(rank)
    if p.detections.sum() != len(w) or p.wells.sum() != len(wells):
        raise ValueError("Wrong plate counts")
    for col in THRESHOLDS:
        p[col] = project(z, d[col].to_numpy())
    emit("used_plates.csv.gz", p, check)
    m = summarise(p, z, d)
    full = jobs.merge(m, how="left", on=GROUP, validate="m:1")
    if full.plates.isna().any():
        raise ValueError("Missing line")
    full["scope"] = "all"
    # One benchmark pair per compound, allowing a separate project check.
    target = jobs[jobs.purpose.eq("benchmark")][LEVEL].drop_duplicates()
    projects = own.merge(target, on=LEVEL, validate="m:1")[
        ["key", "project_code"]
    ].drop_duplicates()
    bench = p.merge(
        target, on=LEVEL, how="left", indicator=True, validate="m:1", sort=False
    )
    if not bench.rna_plate.equals(p.rna_plate):
        raise ValueError("Reordered")
    b = bench[bench._merge.eq("both")].copy()
    b["shared_project"] = pd.MultiIndex.from_frame(b[["key", "project_code"]]).isin(
        pd.MultiIndex.from_frame(projects)
    )
    clean = summarise(b, z, d, True)
    if len(clean):
        t = jobs[jobs.purpose.eq("benchmark")].merge(clean, on=GROUP, validate="1:1")
        t = t[t.groupby(BOTH).pert_dose.transform("size").eq(2)].copy()
        t["scope"] = "other projects"
        full = pd.concat([full, t], ignore_index=True)
    out = full.sort_values(["scope", *BOTH, "pert_dose"])
    emit("lines.csv.gz", out, check)
    print(
        STUDY,
        len(w),
        len(p),
        len(out),
        out.groupby(["scope", "purpose"]).key.nunique().to_dict(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    prepare(**vars(p.parse_args()))
