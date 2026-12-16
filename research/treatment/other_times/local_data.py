"""Read public tables in a single project. The original timings stay separate."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
KEY = ["key", "pert_dose"]
BY_TIME = ["key", "pert_time", "pert_dose"]
GAP = "Too little data"


def read(file, **kw):
    return pd.read_csv(
        HERE / file,
        low_memory=False,
        float_precision="round_trip",
        keep_default_na=False,
        na_values=[""],
        **kw,
    )


def emit(file, t, check):
    raw = t.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode(
        "utf-8"
    )
    path = HERE / file
    if check:
        old = path.read_bytes()
        if (gzip.decompress(old) if path.suffix == ".gz" else old) != raw:
            raise ValueError("Output changed " + file)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def later(include_listed=True):
    wide = read("../wider_plates/levels.csv.gz")
    held = wide.held.eq(1)
    w = wide[~held].copy()
    w["panel_growth"] = w["panel"]
    w["panel"] = np.where(
        w.key.isin(read("../wider_plates/drugs.csv.gz").query("calibration==1").key),
        "development",
        "wider",
    )
    w["repeat_direct"] = w.plates.ge(2) & w["min_direct"].gt(cuts()["direct"])
    w["repeat_pg"] = w.plates.ge(2) & w.min_separate.gt(cuts()["separate"])
    fld = [
        *KEY,
        "direct",
        "separate",
        "adjusted_direct",
        "adjusted_separate",
        "first",
        "first_pg",
        "later_direct",
        "later_separate",
        "plates",
        "wells",
        "growth",
        "anchor",
        "panel_growth",
        "A549",
        "panel",
        "repeat_direct",
        "repeat_pg",
    ]
    if not include_listed:
        return w[w.panel.eq("development")][fld].copy()
    a = read("../individual_wells/levels.csv.gz").query('role=="listed"').copy()
    invalid = read("../available_peaks/material.csv")
    ids = invalid[
        ~invalid.decision.isin(["consistent", "supported by earlier structure"])
    ][["key", "pert_id"]]
    obs = read("../individual_wells/well_scores.csv.gz").query(
        'role=="listed" and qc_pass==1'
    )
    bad = obs.merge(ids, on=["key", "pert_id"])[KEY].drop_duplicates()
    a = a.merge(bad.assign(hold=1), how="left", on=KEY, validate="1:1")
    current = read("../parent_levels/current.csv")
    a = a[
        a.hold.isna() & ~a.key.isin(current.loc[current.gap.eq("material"), "key"])
    ].copy()
    a["panel_growth"] = a.panel
    a["panel"] = "listed"
    a["repeat_direct"] = a.plates.ge(2) & a.lowest.gt(cuts()["direct"])
    a["repeat_pg"] = a.plates.ge(2) & a.pg_lowest.gt(cuts()["separate"])
    combined = pd.concat([w[fld], a[fld]], ignore_index=True)
    if combined.duplicated(KEY).any() or not np.isfinite(combined.direct).all():
        raise ValueError("invalid 24-hour levels")
    return combined


def cuts():
    return read("../individual_wells/cutoffs.csv").set_index("view").cutoff.to_dict()


def early():
    levels = read("levels.csv.gz")
    if levels.duplicated(BY_TIME).any() or levels.pert_time.eq(24).any():
        raise ValueError("different time expected")
    return levels
