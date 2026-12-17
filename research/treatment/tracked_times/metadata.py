"""Check the source controls, sample identities and per-band roster."""

import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

from panels import BANDS, GROUP, INDEX, ROOT, STUDY, dump, read, sha

sys.path.insert(0, str(ROOT / "cell_readouts"))
from source import RAW, get, match, method_map, register, setup

TOA = "Tetra-octylammonium bromide"
POS = "Potassium dichromate"


def connect(refresh=False):
    c = setup()
    if refresh or not (RAW.parent / "full.parquet").exists():
        match(c)
    get(c)
    return c


def annotate():
    s = read("assays.csv")
    ext = s.endpoint.str.extract(r"TOX21_RT_(\w+)_(GLO|FLO)_(\d+)hr_viability$")
    if not ext[0].str.upper().eq(s.cell.str.upper()).all():
        raise ValueError("cells")
    s = s.rename(columns={"hours": "nominal"})
    s["method"] = ext[1]
    s["hours"] = ext[2].astype(int)
    s["mc2"] = s.acid.map(method_map(2))
    s["mc3"] = s.aeid.map(method_map(3))
    if not s.mc2.eq("none").all() or set(s.loc[~s.mc3.eq("none"), "aeid"]) != {2084}:
        raise ValueError("extra scaling")
    if len(s) != 24 or s.duplicated(["cell", "method", "hours"]).any():
        raise ValueError("times")
    return s


def controls(c):
    register(c, "mc3", "m3id eb ep signal", True)
    d = c.sql("""select aeid,sample4,level,count(*) as n,median(signal) as value from f join signals_mc3 using(m3id)
 where sample4 in ('DMSO','Potassium dichromate','Tetra-octylammonium bromide') and (good is null or good=1)
 group by 1,2,3 order by 1,2,3""").df()
    z = c.sql("""select aeid,count(*) as wells,count(sample0) as raw,count(distinct apid) as plates
 from f group by aeid order by aeid""").df()
    s = annotate().merge(z, on="aeid", validate="1:1")
    for label, x in [("solvent", "DMSO"), ("primary", TOA), ("other", POS)]:
        a = d[(d.sample4 == x) & (d.n >= 20)].copy()
        a = a.loc[a.value.abs().groupby(a.aeid).idxmax()].drop(columns=["sample4"])
        s = s.merge(
            a.rename(columns={y: label + "_" + y for y in ["n", "value", "level"]}),
            on="aeid",
            validate="1:1",
        )
    s["pass_controls"] = (s.solvent_value.abs() <= 10) & np.where(
        s.method == "FLO", s.primary_value >= 40, s.primary_value <= -40
    )
    s["use"] = s.pass_controls & s.hours.gt(0)
    if len(s) != 24 or s.use.sum() != 20:
        raise ValueError("controls")
    return s, d


def units(c):
    v = read("samples.csv.gz")
    c.register("samples", v)
    status = c.sql("""select count(*) as total,count(distinct m3id) as distinct_readings,count(distinct m0id) as distinct_raw,
 count(sample0) as linked,sum(confirmed::int) as checked,count(sample4) as known,count(m4id) as summaries,
 sum((sample0!=sample4)::int) as mismatch,sum((level!=conc)::int) as concentration from f""").fetchone()
    if status != (4423680, 4423680, 4423680, 2211840, 2211840, 4423680, 4423680, 0, 0):
        raise ValueError(status)
    u = c.sql("""select s.*, f.aeid,f.acid,f.level,f.m3id,f.m0id,f.m2id,f.apid,f.confirmed,f.good,f.kind,f.cndx,
 case when s.studies is null then 'material' when s.unit!='uM' or s.unit is null then 'unit'
 when s.qc='caution' or s.base_qc='caution' then 'quality'
 when (f.kind!='t' or f.good!=1 or not confirmed) and sample0 is not null then 'well'
 when f.level<=0 then 'concentration' else 'use' end as decision
 from f join samples s on f.sample4=s.spid order by f.m3id""").df()
    t = read("../growth_transfer/families.csv")
    t = t[["key", "family", "role", "old_family"]]
    u = u.merge(t, on="key", validate="m:1")
    if u.m3id.duplicated().any() or u.level.isna().any():
        raise ValueError("incomplete")
    return u


def foldmap(t):
    dev = t[t.role.eq("development")]
    held = t[t.role.isin(["listed", "no features"])]
    for col in ["family", "old_family"]:
        if set(dev[col].dropna()) & set(held[col].dropna()):
            raise ValueError("related")
    f = sorted(
        set(dev.family),
        key=lambda k: hashlib.sha256(("track17|" + k).encode()).hexdigest(),
    )
    return {s: i for i, s in enumerate(f)}


def roster(u):
    z = u.groupby(["aeid", "decision"], as_index=False).agg(
        rows=("m3id", "size"),
        identified=("confirmed", "sum"),
        drugs=("key", "nunique"),
        samples=("spid", "nunique"),
    )
    v = u[u.decision.eq("use")]
    cols = INDEX + [
        "name",
        "family",
        "role",
        "match",
        "qc",
        "base_qc",
        "dtxsid",
        "studies",
    ]
    t = v.groupby(cols + ["aeid"], as_index=False).agg(
        n=("m3id", "size"), plates=("apid", "nunique")
    )
    x = t.groupby(cols, as_index=False).agg(
        endpoints=("aeid", "nunique"),
        repeats=("n", "min"),
        most=("n", "max"),
        raw=("plates", lambda x: int((x > 0).sum())),
    )
    if (
        not x.endpoints.eq(24).all()
        or not x.repeats.eq(x.most).all()
        or not x.raw.eq(12).all()
        or x.duplicated(INDEX).any()
    ):
        raise ValueError("unequal support")
    index = foldmap(v.drop_duplicates("key"))
    x["order"] = x.family.map(index).fillna(-1).astype(int)
    x["fold"] = np.where(x["order"].ge(0), x["order"] % 5, -1)
    return x, z


def pick(x):
    rows = []
    for b in BANDS:
        a = x[x.role.isin(["development", "listed"])].copy()
        a["band"] = b
        a["fold_difference"] = np.maximum(a.level / b, b / a.level)
        a = a[a.fold_difference.le(1.25)]
        a = a.assign(exact=a.match.eq("exact"), direct=a.qc.eq("pass"))
        a = a.sort_values(
            ["key", "exact", "direct", "repeats", "fold_difference", "level", "spid"],
            ascending=[True, False, False, False, True, True, True],
        )
        rows.append(a.drop_duplicates("key"))
    t = pd.concat(rows).sort_values(GROUP, ignore_index=True)
    if t.duplicated(INDEX).any() or t.duplicated(GROUP).any():
        raise ValueError("reused")
    return t


def run(check, refresh):
    c = connect(refresh)
    s, d = controls(c)
    v = units(c)
    x, z = roster(v)
    t = pick(x)
    for file, y in [
        ("controls.csv", s),
        ("references.csv", d),
        ("inventory.csv", z),
        ("series.csv.gz", x),
        ("representatives.csv.gz", t),
    ]:
        dump(file, y, check)
    files = [
        "PLAN.md",
        "assays.csv",
        "panels.py",
        "register.py",
        "metadata.py",
        "matched.csv",
        "quality.csv.gz",
        "samples.csv.gz",
        "inventory.csv",
        "controls.csv",
        "references.csv",
        "series.csv.gz",
        "representatives.csv.gz",
        "../growth_transfer/families.csv",
        "../growth_transfer/model.py",
        "../cell_readouts/source.py",
        "../outside_growth/registries.py",
        "../outside_growth/link.py",
        "../outside_growth/archive_io.py",
        "../parent_levels/current.csv",
        "../active_parent/levels.csv",
        "../active_parent/plans.csv",
        "../equal_repeats/levels.csv.gz",
        "../outside_growth/predictions_100.csv.gz",
        "../repurpose/release.py",
        "../repurpose/search.py",
        "../target_check/diagnostic.py",
    ]
    dump(
        "roster.json",
        {
            "study": STUDY,
            "inputs": {k: sha(k) for k in files},
            "rows": len(v),
            "kept": int(v.decision.eq("use").sum()),
            "series": len(x),
            "rank_rows": len(t),
        },
        check,
    )
    print(STUDY, len(v), len(x), len(t), t.groupby("role").key.nunique().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()
    run(not a.write, a.refresh)
