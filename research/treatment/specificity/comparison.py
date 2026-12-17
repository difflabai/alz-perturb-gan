"""Fixed panel and paired opposition test. No target-cell expression is needed to rank."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "repurpose"
STUDY = json.loads((OLD / "freeze.json").read_text())["study"]
PROJECTS = ("copd", "osteo", "alz")
AXES = [f"{kind}_{d}" for kind in ("direct", "separate") for d in PROJECTS]
REPEATS = ("first", "rest")
COLUMNS = [f"{r}_{a}" for r in REPEATS for a in AXES]
EXPECTED = {"copd": (446, 428), "osteo": (182, 158), "alz": (162, 169)}
NAMES = tuple(pd.read_csv(OLD / "development.csv", nrows=0).columns[1:17])
ACCEPT = {"consistent", "supported by earlier structure"}


def read(path, **kw):
    return pd.read_csv(
        path,
        low_memory=False,
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
        **kw,
    )


def save(name, table, check):
    path = HERE / name
    raw = table.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    if check:
        old = path.read_bytes()
        if path.suffix == ".gz":
            old = gzip.decompress(old)
        if raw != old:
            raise ValueError("Changed results: " + name)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def roster():
    """Freeze the eligible keys without reading target-cell scores."""
    h = read(
        ROOT / "plate_order/high.csv.gz",
        usecols=["key", "name", "role", "cluster", "plates"],
    )
    listed = h[h.role.eq("listed")].sort_values("key").reset_index(drop=True)
    old = read(
        ROOT / "individual_wells/levels.csv.gz",
        usecols=["key", "role", "plates", "pert_dose"],
    )
    dev = old[(old.pert_dose == 10) & (old.role == "development") & (old.plates >= 2)]
    m = read(ROOT / "wider_plates/materials.csv.gz", usecols=["key", "decision"])
    ok = m.decision.isin(ACCEPT).groupby(m.key).all()
    dev = dev[dev.key.isin(ok[ok].index)].copy()
    pred = read(OLD / "development.csv")
    if len(NAMES) != 16 or not set(dev.key) <= set(pred.key):
        raise ValueError("Development features")
    chem = read(ROOT / "growth_transfer/families.csv")[
        ["key", "name", "family"]
    ].rename(columns={"family": "cluster"})
    dev = (
        dev.merge(chem, on="key", validate="1:1")
        .merge(pred, on="key", validate="1:1")
        .sort_values("key")
        .reset_index(drop=True)
    )
    if (len(dev), len(listed)) != EXPECTED[STUDY] or listed.plates.min() < 2:
        raise ValueError("Panel changed")
    if not listed.key.is_unique or not listed.cluster.equals(
        listed.key.map(chem.set_index("key").cluster)
    ):
        raise ValueError("Invalid test families")
    if (
        set(dev.cluster) & set(listed.cluster)
        or dev.groupby("cluster").fold.nunique().max() != 1
    ):
        raise ValueError("Related chemicals straddle a split")
    return dev, listed


def calibration(frame):
    x = frame[COLUMNS]
    if not np.isfinite(x).all().all() or len(frame) == 0 or (x.std(ddof=0) <= 0).any():
        raise ValueError("Bad calibration scores")
    return pd.DataFrame(
        {"mean": x.mean(), "sd": x.std(ddof=0), "cut": x.quantile(0.9).clip(lower=0.05)}
    )


def decisions(frame, cal, study=STUDY):
    """For each reading retain both tests. No missing reading counts as a failure."""
    if (
        not cal.index.equals(pd.Index(COLUMNS))
        or not np.isfinite(cal).all().all()
        or (cal.sd <= 0).any()
    ):
        raise ValueError("Invalid calibration")
    raw = frame[COLUMNS]
    if not np.isfinite(raw).all().all():
        raise ValueError("Incomplete pair")
    z = ((raw - cal["mean"]) / cal.sd).to_numpy().reshape(-1, 2, 2, 3)
    distance = ((raw - cal.cut) / cal.sd).to_numpy().reshape(z.shape)
    wins = z > np.max(
        np.where(np.eye(3, dtype=bool), -np.inf, z[..., None, :]), axis=-1
    )
    out = {}
    at = PROJECTS.index(study)
    for j, view in enumerate(("direct", "separate")):
        repeat = (distance[:, :, j, :] > 0).all(axis=1)
        best = wins[:, :, j, :].all(axis=1)
        for i, d in enumerate(PROJECTS):
            out[view + "_repeat_" + d] = repeat[:, i]
            out[view + "_win_" + d] = best[:, i]
            out[view + "_hit_" + d] = best[:, i] & repeat[:, i]
        gap = z[:, :, j, at] - np.delete(z[:, :, j, :], at, axis=-1).max(axis=-1)
        out[view + "_margin"] = np.minimum(distance[:, :, j, at], gap).min(axis=1)
        if not np.array_equal(out[view + "_margin"] > 0, out[view + "_hit_" + study]):
            raise ValueError("Boundary instability")
    return pd.DataFrame(out, index=frame.index)
