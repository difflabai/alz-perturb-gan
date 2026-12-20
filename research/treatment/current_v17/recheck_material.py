"""Recover structures and registered forms separately from response labels."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

import recheck_ids as ids
from recheck_ids import HERE, ROOT, D, P, save, stamp, table
from three_base import structural


def registry(file):
    db = sqlite3.connect(file.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    if not db.execute("select 1 from version where name='ChEMBL_37'").fetchone():
        raise ValueError("Wrong drug registry")
    # Search the submitted form and the registered parent, preserving both even if they agree.
    sql = """SELECT DISTINCT s.standard_inchi_key AS testkey,d.chembl_id AS chemical,
        d.pref_name AS testname, d.max_phase AS testphase, d.withdrawn_flag AS testwithdrawn,
        g.standard_inchi_key AS parent,m.chembl_id AS parent_id,m.pref_name AS parent_name,
        m.max_phase AS parent_phase,m.withdrawn_flag AS parent_withdrawn,
        m.therapeutic_flag AS therapeutic,m.veterinary AS veterinary,m.first_approval AS first_year
        FROM compound_structures s JOIN molecule_dictionary d ON d.molregno=s.molregno
        LEFT JOIN molecule_hierarchy h ON h.molregno=s.molregno
        LEFT JOIN molecule_dictionary m ON m.molregno=h.parent_molregno
        LEFT JOIN compound_structures g ON g.molregno=m.molregno
        WHERE s.standard_inchi_key=? AND (d.max_phase=4 OR m.max_phase=4)
        ORDER BY chemical,parent_id"""
    return db, sql


def listed(dbfile, keys):
    db, sql = registry(dbfile)
    try:
        out = []
        for key in sorted(set(keys)):
            cmd = db.execute(sql, (key,))
            names = [r[0] for r in cmd.description]
            out.extend(cmd)
        a = pd.DataFrame(out, columns=names)
        if not a.testkey.is_unique:
            raise ValueError("Several registered parents")
        return a
    finally:
        db.close()


def identify(x, src):
    t = table(src, sep="\t", names=["cid", "inchi", "key"], dtype=str)
    q = x.merge(t[t.cid.isin(x.cid)], validate="m:1", on="cid", how="left")
    if q.key.isna().any():
        raise ValueError("Unregistered CID")
    rows = []
    with rdBase.BlockLogs():
        for item in q.itertuples():
            m = Chem.MolFromSmiles(item.submitted)
            if m is None:
                rows.append(("unreadable", "", "", 0))
                continue
            smiles = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
            n = len(Chem.GetMolFrags(m))
            derived = Chem.MolToInchiKey(m)
            if not derived or derived != item.key:
                reason = "disagreement"
            elif n != 1:
                reason = "multiple components"
            elif Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)) != item.key:
                reason = "round trip"
            else:
                reason = "eligible"
            rows.append((reason, derived, smiles, n))
    q[["reason", "derived", "smiles", "parts"]] = pd.DataFrame(rows)
    q["usable"] = q.reason.eq("eligible")
    q["include"] = q.usable & ~q.key.where(q.usable).duplicated()
    q.loc[q.usable & ~q.include, "reason"] = "other submission"
    if not q.sid.is_unique or not q.sid.is_monotonic_increasing:
        raise ValueError("Wrong submission order")
    return q


def priority(k):
    return hashlib.sha256(("recheck-20261220|" + k).encode()).hexdigest()


def allocation(key):
    sizes = key.value_counts().to_dict()
    once = sorted([k for k, c in sizes.items() if c == 1], key=priority)
    if len(once) < 24:
        raise ValueError("Insufficient singleton families")
    group = {k: j % 4 for j, k in enumerate(once[:24])}
    load = np.repeat(6, 4)
    order = {k: j for j, k in enumerate(sorted(sizes, key=priority))}
    for k in sorted(sizes, key=lambda k: (-sizes[k], priority(k))):
        if k in group:
            continue
        j = int(load.argmin())
        group[k] = j
        load[j] += sizes[k]
    return key.map(group), key.map(order)


def names(x):
    t = table(ROOT / "materials.csv", dtype={"sid": int, "cid": str})
    q = t[t.aid.eq(ids.FIRST)].copy()
    q = q.groupby(["sid", "cid"], as_index=False).agg(
        previous=("name", lambda a: " / ".join(sorted(set(a)))),
        form=("match", lambda a: " / ".join(sorted(set(a)))),
        old_status=("status", lambda a: " / ".join(sorted(set(a)))),
    )
    return x.merge(q, on=["sid", "cid"], how="left", validate="1:1")


def build(x, reg):
    u = names(x).merge(
        reg, left_on="key", right_on="testkey", how="left", validate="m:1"
    )
    u["phase4"] = u.testkey.notna()
    u["same"] = u.phase4 & u.key.eq(u.parent)
    u["withdrawn"] = u.testwithdrawn.eq(1) | u.parent_withdrawn.eq(1)
    u["label"] = (
        u.testname.fillna(u.parent_name).fillna(u.previous).fillna("CID " + u.cid)
    )
    good = u[u.usable]
    with rdBase.BlockLogs():
        families = structural(good[["key", "smiles"]])
    u["family"] = u.key.map(families)
    cols = ["key", "sid", "cid", "smiles", "family", "label"]
    v = u[u.include][cols].sort_values("key", ignore_index=True)
    if v.isna().any().any() or not v.key.is_unique or not v.cid.is_unique:
        raise ValueError("Invalid structure")
    v["fold"], v["order"] = allocation(v.family)
    return u, v


def manifest():
    names = [
        P / "source.json",
        P / "index/cids",
        P / "registered.csv",
        P / "materials.csv.gz",
        P / "keys.csv.gz",
        ROOT / "materials.csv",
        HERE / "recheck_material.py",
        HERE / "RECHECK_READINGS.md",
        HERE / "three_base.py",
        ids.L / "morphology/kernels.py",
    ]
    return {p.name: stamp(p) for p in names}


def frozen():
    ids.frozen()
    if json.loads((P / "materials.json").read_text()) != manifest():
        raise ValueError("Different structure registration")
    q = table(P / "keys.csv.gz", dtype={"cid": str})
    f, o = allocation(q.family)
    if (
        not q.fold.equals(f)
        or not q.order.equals(o)
        or not q.key.is_monotonic_increasing
        or not q.key.is_unique
    ):
        raise ValueError("Split changed")
    return q


def run(subset, database, check):
    x = identify(ids.frozen(), subset)
    reg = listed(database, x.key)
    u, v = build(x, reg)
    for dest, rows in [
        ("registered.csv", reg),
        ("materials.csv.gz", u),
        ("keys.csv.gz", v),
    ]:
        save(P / dest, rows, check)
    save(P / "materials.json", manifest(), check)
    q = frozen()
    print(
        D,
        u.reason.value_counts().to_dict(),
        "phase4",
        u.phase4.sum(),
        len(q),
        q.family.nunique(),
        q.family.value_counts().max(),
        np.bincount(q.fold),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("subset", type=Path)
    p.add_argument("database", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
