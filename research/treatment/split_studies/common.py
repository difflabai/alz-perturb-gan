"""Read the original treatment decisions and individual 24-hour plates."""

import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
CELL = {"copd": "A549", "osteo": "THP1", "alz": "NPC"}[STUDY]
OPEN = "Too little data"
MIXED = "Depends on the study"
LATER = "Fell short"


def read(path, **kwargs):
    return pd.read_csv(
        HERE / path,
        keep_default_na=False,
        low_memory=False,
        float_precision="round_trip",
        **kwargs,
    )


def emit(path, df, check):
    content = df.to_csv(index=False, float_format="%.15g", lineterminator="\n").encode()
    if path.endswith(".gz"):
        content = gzip.compress(content, mtime=0)
    out = HERE / path
    if check:
        if out.read_bytes() != content:
            raise ValueError(out)
    else:
        out.write_bytes(content)


def inputs():
    for row in (HERE / "INPUT.sha256").read_text().splitlines():
        sha, name = row.split(maxsplit=1)
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    c = read("../parent_levels/current.csv")
    for a, k in [("cap", "free_peak_min_uM"), ("upper", "free_peak_max_uM")]:
        c[a] = pd.to_numeric(c[k], errors="coerce")
    assert c.key.is_unique and (c.cap.isna() | c.upper.ge(c.cap)).all()
    x = read("../equal_repeats/plates.csv.gz").rename(columns={"pert_dose": "dose"})
    y = read("../equal_repeats/levels.csv.gz").rename(columns={"pert_dose": "dose"})
    group = ["key", "dose"]
    assert not x.duplicated(group + ["rna_plate"]).any()
    assert not y.duplicated(group).any()
    assert x.dose.gt(0).all() and x.dose.le(10).all()
    cut = read("../individual_wells/cutoffs.csv").set_index("view").cutoff.astype(float)
    x["d"] = x.direct.gt(cut.direct)
    x["pg"] = x.separate.gt(cut.separate)
    x["miss"] = ~(x.d | x.pg)
    x["both_positive"] = x.d & x.pg
    x["direction"] = x.direct.gt(0) & x.separate.gt(0)
    x["direction_adjusted"] = pd.to_numeric(x.adjusted_direct, errors="coerce").gt(
        0
    ) & pd.to_numeric(x.adjusted_separate, errors="coerce").gt(0)
    group_stats = x.groupby(group).agg(
        total=("rna_plate", "size"),
        sources=("project", "nunique"),
        misses=("miss", "sum"),
        direct_pass=("d", "sum"),
        particle_pass=("pg", "sum"),
        favor=("direction", "all"),
        center=("direction_adjusted", "all"),
        sign=("direct", "min"),
        pg_sign=("separate", "min"),
    )
    y = y.merge(group_stats.reset_index(), on=group, how="left", validate="1:1")
    assert y.total.eq(y.plates).all() and y.total.sum() == len(x)
    assert (
        y.group_hit.eq(y.direct.gt(cut.direct)).all()
        and y.pg_group_hit.eq(y.separate.gt(cut.separate)).all()
    )
    assert set(c[c.gap.ne("material")].key) == set(x.key)
    assert (y.within == y.dose.le(y.key.map(c.set_index("key").cap))).all()
    y["unanimous_miss"] = y.misses.eq(y.total) & ~y.group_hit & ~y.pg_group_hit
    y["strong"] = y.unanimous_miss & y.total.ge(2)
    y["multi"] = y.strong & y.sources.ge(2)
    y["single_miss"] = y.direct_pass.lt(y.total)
    y["single_hit"] = y.direct_pass.gt(0)
    y["all_d"] = y.direct_pass.eq(y.total) & y.group_hit
    y["all_pg"] = y.particle_pass.eq(y.total) & y.pg_group_hit
    return c, x, y


def select(x, limit):
    if not (limit > 0):
        return []
    order = [r for r in x if r.dose <= limit]
    if not order:
        return []
    h = order[0]
    return [h] + [r for r in order if 2 * r.dose <= h.dose][:1]


def lists():
    return {
        k: set(v)
        for k, v in json.loads(
            (ROOT.parent / "rounds/2026-12-15-products/picks.json").read_text()
        ).items()
    }
