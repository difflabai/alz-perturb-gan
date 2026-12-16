"""Bind each released observation to one sample. No activity or fitted values."""

import argparse
import re

import numpy as np
import pandas as pd

from archive_io import CACHE, RAW, connect, emit, level_rows, read, register

LOCK = "metarowsAT.parquet"


def metadata(con):
    register(con, "mc3", "m3id aeid m0id acid m1id m2id level")
    register(con, "mc4_agg", "aeid m0id m1id m2id m3id m4id")
    register(con, "mc4", "m4id aeid spid")
    # Require all five identifiers to agree. MC4 contributes only a sample ID.
    table = con.sql("""select m3id,m4id,aeid,m0id,m1id,m2id,acid,spid,level
                   from mc3 join mc4_agg using(aeid,m3id,m0id,m1id,m2id)
                   join mc4 using(aeid,m4id)""")
    if table.count("m3id").fetchone()[0] != 20308673:
        raise ValueError("incomplete multi-table join")
    (CACHE / LOCK).unlink(missing_ok=True)
    table.write_parquet(str(CACHE / LOCK), compression="zstd")


def setup(con):
    con.read_parquet(str(CACHE / LOCK)).create_view("links")
    register(con, "mc0", "m0id acid spid apid rowi coli kind good conc")
    e = level_rows()
    con.register("e", e)
    fields = con.sql("""select count(*),count(distinct m3id),count(distinct m0id),count(distinct aeid)
                      from links join e using(aeid,acid)""").fetchone()
    if fields != (20308673, 20308673, 20308673, 61):
        raise ValueError("lost or repeated wells")
    inventory = con.sql("""select w.aeid, any_value(w.acid) as acid, count(*) as total,
             count(r.spid) as documented,count(distinct w.spid) as samples,
             count(*) filter(where r.spid!=w.spid) as mismatch
             from links w left join mc0 r using(m0id,acid)
             group by w.aeid order by w.aeid""").df()
    if (
        inventory.mismatch.sum()
        or not (
            (inventory.documented == 0) | (inventory.documented == inventory.total)
        ).all()
    ):
        raise ValueError("partial links")
    for table, spec, common in [
        ("mc1", "m1id m0id acid cndx repi", "m0id,acid,m1id"),
        ("mc2", "m2id m0id acid m1id", "m0id,acid,m1id,m2id"),
    ]:
        register(con, table, spec)
        both = con.sql(f"""select aeid,count(x.m1id) as confirmed
                         from links left join {table} x using ({common}) group by aeid order by aeid""").df()
        if (
            not inventory.aeid.equals(both.aeid)
            or not inventory.documented.eq(both.confirmed).all()
        ):
            raise ValueError(table + " different raw ids")
    return inventory


def load(con, samples):
    con.register("included", samples)
    frame = con.sql("""select w.m3id,w.aeid,w.spid,w.level,w.m0id,w.m1id,w.m2id,w.m4id, w.acid,
                      r.apid, r.rowi, r.coli,r.kind,r.good,r.conc
                      from links w join included s using(spid) left join mc0 r using(m0id,acid,spid)
                      order by w.m3id""").df()
    known = frame.good.notna()
    if (
        not np.isfinite(frame.level).all()
        or frame.m3id.duplicated().any()
        or frame.loc[known, "conc"].ne(frame.loc[known, "level"]).any()
    ):
        raise ValueError("dose or identity")
    return frame


def screen(meta, samples):
    q = meta.merge(samples, on="spid", validate="m:1").merge(
        level_rows(), on=["aeid", "acid"], validate="m:1"
    )
    q["documented"] = q.good.notna()
    q["decision"] = np.select(
        [
            q.studies.isna(),
            q.qc.eq("caution"),
            q.base_qc.eq("caution"),
            q.unit.ne("uM"),
            q.spid.eq("TP0000073B05") & q.panel.isin(["airway", "immune"]),
            q.spid.str.contains(
                "mixt|cocktail|control|reference|dmso|[^a-z]mix", case=False
            ),
            (q.documented & (q.kind.ne("t") | q.good.ne(1)).fillna(True)).to_numpy(
                dtype=bool
            ),
            ~q.level.gt(0),
            ~q.use,
        ],
        [
            "excluded product",
            "analytical caution",
            "related sample caution",
            "unknown unit",
            "low mapping confidence",
            "possible mixture or control",
            "other well",
            "invalid concentration",
            "unconfirmed scale",
        ],
        default="use",
    )
    if not (q[q.decision == "use"].groupby("key").name.nunique() == 1).all():
        raise ValueError("conflicting names")
    return q


def grid(f):
    z = f[f.panel.eq("common") & f.decision.eq("use")]
    q = z.groupby(["key", "level"], as_index=False).agg(
        lines=("cell", "nunique"),
        assays=("aeid", "nunique"),
        samples=("spid", "nunique"),
        observations=("m3id", "size"),
    )
    return q.sort_values(["key", "level"], ignore_index=True)


def samples():
    ids = read("matched.csv")
    q = read("quality.csv.gz")
    multi = q.spid.duplicated(keep=False)
    if set(q.spid[multi]) != {"Tox21_NA"} or not q[multi].qc.eq("caution").all():
        raise ValueError("multiple materials")
    q = q[~multi].copy()
    raw = (RAW / "sample.sql").read_text()
    # SPID, chemical ID, stock concentration, stock unit, test unit.
    rows = re.findall(
        r"\('([^'\\]*)',(\d+),[^,]+,(?:'[^']*'|NULL),('[^']*'|NULL),", raw
    )
    t = pd.DataFrame(rows, columns=["spid", "chid", "unit"])
    t["chid"] = t.chid.astype(int)
    t["unit"] = t.unit.str.strip("'")
    if (
        not t.spid.is_unique
        or len(t) != 295445
        or len(t) != raw.count("),(") + raw.count("INSERT INTO")
    ):
        raise ValueError("sample table")
    a = ids.merge(t, on="chid", validate="1:m")
    if not set(q.spid).issubset(a.spid):
        raise ValueError("missing reviewed samples")
    a = a.merge(
        q.rename(columns={"dtxsid": "reviewed"}), on="spid", how="left", validate="1:1"
    )
    if a[a.reviewed.notna()].eval("dtxsid != reviewed").any():
        raise ValueError("different substance")
    a["qc"] = a.qc.fillna("unknown")
    if not a.spid.is_unique or a.spid.str.lower().isin(["dmso", "tox21_na"]).any():
        raise ValueError("ambiguous sample")
    a["stem"] = a.spid.str.replace(r"^(Tox21_\d+)_\d+$", r"\1", regex=True)
    stem = a[["spid", "dtxsid", "qc"]].rename(columns={"spid": "stem", "qc": "base_qc"})
    a = a.merge(stem, on=["stem", "dtxsid"], how="left", validate="m:1")
    a["base_qc"] = a.base_qc.fillna("unknown")
    cols = [
        "key",
        "name",
        "studies",
        "chid",
        "dtxsid",
        "match",
        "spid",
        "qc",
        "assessments",
        "unit",
        "stem",
        "base_qc",
    ]
    return a[cols].sort_values(["key", "spid"], ignore_index=True)


def ledger(meta):
    cols = ["aeid", "spid", "decision", "documented", "key", "qc", "match"]
    return (
        meta.groupby(cols, as_index=False)
        .agg(
            observations=("m3id", "size"),
            levels=("level", "nunique"),
            first=("level", "min"),
            last=("level", "max"),
        )
        .sort_values(cols, ignore_index=True)
    )


def run(check, refresh):
    con = connect()
    if refresh or not (CACHE / LOCK).exists():
        metadata(con)
    s = samples()
    emit("samples.csv.gz", s, check)
    inventory = setup(con)
    emit("inventory.csv", inventory, check)
    f = screen(load(con, s), s)
    if not f.loc[f.decision == "use", "unit"].eq("uM").all():
        raise ValueError(f.groupby("unit", dropna=False).size())
    emit("ledger.csv.gz", ledger(f), check)
    g = grid(f)
    emit("grid.csv.gz", g, check)
    print(
        f.groupby(["panel", "decision"]).agg(
            records=("key", "size"), drugs=("key", "nunique")
        )
    )
    print(g[g.lines >= 3].key.nunique(), len(g[g.lines >= 3]), "potential levels")
    con.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    run(not a.write, a.refresh)
