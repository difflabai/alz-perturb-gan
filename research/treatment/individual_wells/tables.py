"""Validate the locked scores, aggregate plate counts and calibrate on separate drugs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from locked_wells import verify

HERE = Path(__file__).resolve().parent
VIEWS = ["direct", "separate"]
LEVEL = ["key", "pert_dose"]


def rank(plate):
    return hashlib.sha256(("well-review-20261216|" + plate).encode()).hexdigest()


def frame(file):
    return pd.read_csv(
        file,
        low_memory=False,
        float_precision="round_trip",
        keep_default_na=False,
        na_values=[""],
    )


def emit(path, t, check):
    b = t.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("utf-8")
    if check:
        raw = (
            gzip.decompress(path.read_bytes())
            if path.suffix == ".gz"
            else path.read_bytes()
        )
        if b != raw:
            raise ValueError("Changed result " + path.name)
    else:
        path.write_bytes(gzip.compress(b, mtime=0) if path.suffix == ".gz" else b)


def reference(root):
    a = frame(root / "growth_transfer/families.csv")
    old = frame(root / "repurpose/universe.csv")
    fit = set(old[old.role.eq("fit")].key) & set(a[a.role.eq("development")].key)
    hold = frame(root / "exposure_gaps/current.csv")[["key", "name"]]
    if fit & set(hold.key) or set(a[a.key.isin(fit)].family) & set(
        a[a.key.isin(hold.key)].family
    ):
        raise ValueError("Related compound")
    mask = a[a.key.isin(fit | set(hold.key))][["key", "family", "role"]].copy()
    mask["role"] = np.where(mask.key.isin(fit), "development", "listed")
    names = pd.concat([hold, old[old.key.isin(fit)][["key", "name"]]])
    t = mask.merge(names, how="left", on="key", validate="1:1")
    if len(t) != len(names) or t.name.isna().any():
        raise ValueError("Missing name")
    return t


def growth(t, root, lung):
    g = frame(root / "growth_panels/prism.csv")
    q = t[LEVEL].merge(g, on="key")
    q["ratio"] = np.maximum(q.anchor / q.pert_dose, q.pert_dose / q.anchor)
    z = q[q.ratio.le(2)].sort_values(["ratio", "anchor"]).drop_duplicates(LEVEL)
    m = t.merge(
        z[LEVEL + ["anchor", "lines", "panel", "A549"]],
        on=LEVEL,
        how="left",
        validate="1:1",
    )
    if (m.lines.lt(100) & m.panel.notna()).any():
        raise ValueError("Bad growth threshold")
    alarm = m.panel.lt(0.8) | (lung & m.A549.lt(0.8))
    measured = m.panel.notna() & (m.A549.notna() if lung else True)
    m["growth"] = np.where(alarm, "warning", np.where(measured, "clear", "unknown"))
    return m


def prepare(out):
    root = out.parent
    info = json.loads((root / "extended/summary.json").read_text())
    parent = reference(root)
    wells = frame(out / "well_scores.csv.gz")
    plate = frame(out / "plates.csv.gz")
    avg = frame(out / "averages.csv.gz")
    sig = frame(out / "profiles.csv.gz")
    ctl = frame(out / "solvent_wells.csv.gz")
    if (
        not wells.sample_id.is_unique
        or not sig.sig_id.is_unique
        or ctl.duplicated(["rna_plate", "rna_well"]).any()
    ):
        raise ValueError("Duplicate")
    passed = wells.qc_pass.eq(1)
    for col in VIEWS:
        if (
            not wells[col].notna().eq(passed).all()
            or not sig[col].notna().eq(sig.profile_pass.eq(1)).all()
        ):
            raise ValueError("Quality rule")
    if not plate.rna_plate.map(rank).equals(plate["rank"]):
        raise ValueError("Plate ordering")
    if plate.duplicated([*LEVEL, "rna_plate"]).any() or not plate["rank"].equals(
        plate.sort_values([*LEVEL, "rank", "rna_plate"])["rank"]
    ):
        raise ValueError("Unexpected plate")
    if (
        len(wells[passed].drop_duplicates(["rna_plate", "rna_well"]))
        != plate.wells.sum()
        or passed.sum() != plate.detections.sum()
    ):
        raise ValueError("Mismatch")
    q = (
        plate.groupby(LEVEL)
        .agg(
            plates=("rna_plate", "nunique"),
            wells=("wells", "sum"),
            detections=("detections", "sum"),
            lowest=("direct", "min"),
            highest=("direct", "max"),
            first=("direct", "first"),
            first_pg=("separate", "first"),
            pg_lowest=("separate", "min"),
            pg_highest=("separate", "max"),
            fewest_controls=("controls", "min"),
            least_adjusted=("adjusted_direct", "min"),
            most_adjusted=("adjusted_direct", "max"),
        )
        .reset_index()
    )
    a = avg.merge(q, on=LEVEL, how="left", validate="1:1").merge(
        parent, on="key", validate="m:1"
    )
    if (
        not a.plates.notna().equals(a.direct.notna())
        or not a.later_direct.notna().equals(a.plates.ge(2))
        or not a.fewest_controls.ge(4).equals(a.adjusted_direct.notna())
    ):
        raise ValueError("Changed score coverage")
    orig = frame(root / "extended/concentrations.csv.gz")
    axis = frame(root / "extended/signals.csv.gz")
    orig = orig[
        orig.key.isin(parent.key)
        & (orig.key.isin(parent[parent.role.eq("listed")].key) | orig.pert_dose.eq(10))
    ]
    old = orig.merge(axis[LEVEL + ["separate"]], on=LEVEL, validate="1:1")
    a = a.merge(
        old[LEVEL + ["score", "separate", "growth"]].rename(
            columns={"separate": "old_pg", "growth": "old_growth"}
        ),
        on=LEVEL,
        how="left",
        validate="1:1",
    )
    if a.score.count() != len(old) or not a.score.notna().equals(
        a.combined_direct.notna()
    ):
        raise ValueError("Check profiles")
    # Growth archive includes listed medicines only.
    a = growth(a, root, info["study"] == "copd")
    prev = a[a.old_growth.notna() & a.role.eq("listed")]
    if not prev.old_growth.equals(prev.growth):
        raise ValueError("Growth rule changed")
    a.loc[a.role.eq("development"), "growth"] = "out of scope"
    return info, a, ctl


def calibration(dev, col):
    x = dev[col].dropna()
    if (
        len(x) != len(dev)
        or dev.key.nunique() != len(x)
        or not dev.pert_dose.eq(10).all()
        or not dev.role.eq("development").all()
    ):
        raise ValueError("Check calibrators")
    return max(0.05, float(np.quantile(x, 0.90)))


def tables(out, check):
    verify(out)
    info, levels, ctrl = prepare(out)
    dev = levels[levels.role.eq("development")]
    critical = []
    for field in [
        "direct",
        "combined_direct",
        "separate",
        "combined_separate",
        "score",
    ]:
        v = field.removeprefix("combined_")
        cut = calibration(dev, field) if field != "score" else info["threshold"]
        condition = field in VIEWS
        critical.append(
            {
                "view": field,
                "drugs": len(dev) if field != "score" else None,
                "percentile": float(np.quantile(dev[field], 0.90))
                if field != "score"
                else None,
                "cutoff": cut,
                "solvents": len(ctrl) if condition else None,
                "solvent_hits": int(ctrl[v].gt(cut).sum()) if condition else None,
                "solvent_plates": ctrl.rna_plate.nunique() if condition else None,
                "mean_plate_alarm": float(
                    ctrl[v].gt(cut).groupby(ctrl.rna_plate).mean().mean()
                )
                if condition
                else None,
            }
        )
    emit(out / "cutoffs.csv", pd.DataFrame(critical), check)
    emit(out / "levels.csv.gz", levels.sort_values(LEVEL), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    tables(HERE, cli.parse_args().check)
