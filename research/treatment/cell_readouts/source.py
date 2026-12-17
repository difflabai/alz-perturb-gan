"""Link the release metadata and check recorded control labels, before test values."""

import argparse
import collections
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from panels import STUDY, assigned, dump, read, sha

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT.parent / "outside_growth"))
os.environ["CACHE"] = os.environ["CELL"]
from archive_io import RAW, connect, register


def setup():
    con = connect()
    con.execute("set threads=6;set memory_limit='12GB'")
    for table, spec in {
        "mc3": "m3id aeid m0id acid m1id m2id level",
        "mc4_agg": "aeid m0id m1id m2id m3id m4id",
        "mc4": "m4id aeid spid",
        "mc0": "m0id acid spid apid rowi coli kind good conc",
        "mc1": "m1id m0id acid cndx repi",
        "mc2": "m2id m0id acid m1id",
    }.items():
        register(con, table, spec)
    return con


def match(c):
    (RAW.parent / "full.parquet").unlink(missing_ok=True)
    c.sql("""select t.m3id,t.aeid,t.m0id,t.acid,t.m1id,t.m2id,t.level, u.m4id, a.spid as sample4, w.spid as sample0, w.apid,w.rowi,w.coli,w.kind,w.good,w.conc, i.cndx,i.repi,r.m2id is not null as confirmed
 from mc3 t left join mc4_agg u using(aeid,m0id,m1id,m2id,m3id)
 left join mc4 a using(aeid,m4id)
 left join mc0 w using(m0id,acid)
 left join mc1 i using(m0id,m1id,acid)
 left join mc2 r using(m0id,m1id,m2id,acid)""").write_parquet(
        str(RAW.parent / "full.parquet"), compression="zstd"
    )


def get(c):
    c.read_parquet(str(RAW.parent / "full.parquet")).create_view("f")


def method_map(n):
    r = RAW
    ids = dict(re.findall(r"\((\d+),'([^']+)'", (r / f"mc{n}_methods.sql").read_text()))
    rows = collections.defaultdict(list)
    for mid, j, seq in re.findall(
        r"\((\d+),(\d+),(\d+),",
        (r / ("mc2_acid.sql" if n == 2 else "mc3_aeid.sql")).read_text(),
    ):
        rows[int(j)].append((int(seq), ids[mid]))
    return {k: "|".join(b for a, b in sorted(v)) for k, v in rows.items()}


ATP = "tetraoctylammoniumbromide"
F = "fccp"
D = "1alpha,25-dihydroxyvitamind3"
A = D + "freedmso"
B = "bw284c51"
# Signed response expected for the *labelled control* in each test.
REFS = {
    796: (F, 1),
    798: (F, -1),
    799: (ATP, -1),
    1854: (F, -1),
    1129: (D, -1),
    1130: (D, 1),
    1131: (D, 1),
    1132: (A, -1),
    1133: (ATP, -1),
    1331: (ATP, -1),
    1200: (ATP, 1),
    1201: (A, -1),
    2112: (B, -1),
    2210: (B, -1),
    3189: (B, -1),
    3190: ("chlorpyrifos-oxon", -1),
}


def control_rows(c):
    register(c, "mc3", "m3id eb ep signal", True)
    c.register(
        "labels",
        pd.DataFrame({"label": sorted({"dmso", *(k for k, _ in REFS.values())})}),
    )
    return c.sql("""select f.m3id,aeid,spid,label,level,signal from
 (select *,coalesce(sample4,sample0) as spid from f where good is null or good=1) f
 join labels on lower(replace(spid,' ',''))=label join signals_mc3 v using(m3id)
 order by f.m3id""").df()


def scales(ctrl):
    v = read("assays.csv")
    v["mc2"] = v.acid.map(method_map(2))
    v["mc3"] = v.aeid.map(method_map(3))
    out = []
    for r in v.itertuples():
        j = r.aeid
        a = ctrl[ctrl.aeid.eq(j)]
        d = a[a.label.eq("dmso")]
        zero = d.signal.median() if len(d) else np.nan
        ref, sign = REFS.get(j, ("", 0))
        pick = (
            a[a.label.eq(ref)]
            .groupby("level")
            .signal.agg(["size", "median"])
            .reset_index()
        )
        sel = (
            pick[pick["size"] >= 20]
            .assign(delta=lambda z, sign=sign: z["median"] * sign)
            .sort_values(["delta", "level"], ascending=[False, True])
        )
        peak = sel["median"].iloc[0] if len(sel) else np.nan
        ok = len(d) >= 20 and abs(zero) <= 10
        if r.mc2 == "none" and r.mc3 == "none" and r.units == "percent_activity":
            if not sign:
                raise ValueError("no reference")
            scale = "points"
            ok = ok and peak * sign >= 40
        elif r.units == "log10_fold_induction" and r.mc2 == r.mc3 == "none":
            scale = "log10"
            ok = True
        elif (
            r.units == "percent_activity"
            and r.mc3.startswith("bval.apid.")
            and r.mc3.endswith("med|pval.zero|resp.pc|resp.multneg1")
            and r.mc2 == "none"
        ):
            scale = "relative"
        elif (
            r.units == "log2_fold_induction"
            and r.mc2 == "rmneg|rmzero|log2"
            and r.mc3 == "none"
        ):
            scale = "log2"
            ok = False
        elif j in [2948, 2950, 2958] and r.mc3 == "none|resp.multneg1":
            scale = "unresolved"
            ok = False
        else:
            raise ValueError(j)
        out.append(
            {
                "aeid": j,
                "scale": scale,
                "solvent_n": len(d),
                "solvent": zero,
                "reference": ref,
                "orientation": sign,
                "level": sel.level.iloc[0] if len(sel) else np.nan,
                "n": sel["size"].iloc[0] if len(sel) else 0,
                "reference_value": peak,
                "use": bool(ok),
            }
        )
    return v.merge(pd.DataFrame(out), on="aeid", validate="1:1")


def inventory(c):
    a = c.sql("""select aeid,acid,count(*) as measured,count(distinct m3id) as records,count(sample4) as mapped,count(sample0) as raw_count,count(apid) as plates_known,
 count(*) filter(where sample0!=sample4 or level!=conc or (sample0 is not null and (not confirmed or cndx is null)) or (sample4 is null and (sample0 is null or sample0!='Blank' or kind!='b'))) as conflicts
 from f group by aeid,acid order by aeid,acid""").df()
    if (
        len(a) != 44
        or a.records.sum() != 8765780
        or not a.records.eq(a.measured).all()
        or a.conflicts.sum()
        or a.measured.sum() - a.mapped.sum() != 13140
    ):
        raise ValueError("links")
    return a


def drugs(c):
    t = read("../outside_growth/samples.csv.gz")
    if t.spid.duplicated().any():
        raise ValueError("sample")
    c.register("ids", t)
    df = c.sql("""select w.aeid,w.acid,w.m0id,w.m1id,w.m2id,w.m3id,w.m4id,w.apid,w.rowi,w.coli,w.repi,w.level,w.kind,w.good,w.sample0 is not null as documented,s.*
 from f w join ids s on s.spid=w.sample4 order by w.m3id""").df()
    if df.m3id.duplicated().any():
        raise ValueError("sample link")
    return df


def eligible(df):
    df = df.copy()
    df["decision"] = np.select(
        [
            df.studies.isna(),
            df.qc.eq("caution"),
            df.base_qc.eq("caution"),
            df.unit.ne("uM"),
            df.spid.eq("TP0000073B05") & df.panel.eq("airway"),
            df.spid.str.contains(
                "mixt|cocktail|control|reference|dmso|[^a-z]mix", case=False
            ),
            (df.documented & (df.kind.ne("t") | df.good.ne(1)).fillna(True)).to_numpy(
                dtype=bool
            ),
            ~df.level.gt(0),
        ],
        [
            "material",
            "sample caution",
            "related caution",
            "unit",
            "identity",
            "mixture",
            "well",
            "level",
        ],
        default="use",
    )
    return df


def grid(df):
    by = [
        "key",
        "name",
        "studies",
        "aeid",
        "spid",
        "level",
        "decision",
        "documented",
        "match",
        "qc",
        "base_qc",
    ]
    return (
        df.groupby(by, dropna=False)
        .agg(wells=("m3id", "size"), plates=("apid", "nunique"))
        .reset_index()
        .sort_values(by, ignore_index=True)
    )


def roster(check, refresh):
    c = setup()
    if refresh or not (RAW.parent / "full.parquet").exists():
        match(c)
    get(c)
    counts = inventory(c)
    ctr = scales(control_rows(c))
    if len(counts.merge(ctr, on=["aeid", "acid"], validate="1:1")) != 44:
        raise ValueError("missing assay")
    dump("inventory.csv", counts, check)
    dump("controls.csv", ctr, check)
    meta = eligible(
        drugs(c).merge(
            ctr[["panel", "aeid", "acid"]], on=["aeid", "acid"], validate="m:1"
        )
    )
    t = grid(meta)
    dump("roster.csv.gz", t, check)
    x = assigned()
    matched = t[t.key.isin(x.key) & t.decision.eq("use")]
    identifiers = [
        "assays.csv",
        "controls.csv",
        "inventory.csv",
        "roster.csv.gz",
        "PLAN.md",
        "METHODS.md",
        "source.py",
        "panels.py",
        "../parent_levels/current.csv",
        "../outside_growth/samples.csv.gz",
        "../outside_growth/matched.csv",
        "../outside_growth/quality.csv.gz",
        "../repurpose/rankings.csv",
        "../equal_repeats/levels.csv.gz",
        "../active_parent/plans.csv",
    ]
    dump(
        "roster.json",
        {
            "study": STUDY,
            "assigned": len(x),
            "eligible_keys": matched.key.nunique(),
            "inputs": {k: sha(k) for k in identifiers},
        },
        check,
    )
    print(STUDY, len(t), len(meta), matched.key.nunique(), ctr[~ctr.use].aeid.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    roster(not args.write, args.refresh)
