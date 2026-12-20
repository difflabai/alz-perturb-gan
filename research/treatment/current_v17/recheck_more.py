"""Look beyond a positive lab call. Additional submissions never extend the original test."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

from recheck_read import OPEN, YES, P, ids
from three_base import D, save, stamp, table

FILES = {
    "copd": [1224863, 1224864, 675413, 1237000],
    "osteo": [720490, 720724, 743415, 720695, 720696, 720716],
    "alz": [1558, 1559, 1694],
}[D]
CONTROL = {720716, 720724, 1694}
CHANGES = {1558, 1559}
GROUPS = {
    "copd": {},
    "osteo": {
        "Other series": [720490, 720724, 743415],
        "Separate submission": [720696, 720716, 720695],
    },
    "alz": {"Repeat": [1558, 1559, 1694]},
}[D]
N = {
    1224863: 10020,
    1224864: 2000,
    675413: 104,
    1237000: 109,
    720490: 113,
    720724: 113,
    743415: 88,
    720695: 28,
    720696: 28,
    720716: 28,
    1558: 138,
    1559: 138,
    1694: 138,
}


def entries(x, file, i):
    seen = set()
    rows = []
    cids = set(x.cid)
    with gzip.open(file, "rt") as fh, rdBase.BlockLogs():
        for rec in csv.DictReader(fh):
            if not rec["PUBCHEM_RESULT_TAG"].isdigit():
                continue
            s = int(rec["PUBCHEM_SID"])
            if s in seen:
                raise ValueError("Repeated SID in source")
            seen.add(s)
            if not rec["PUBCHEM_CID"]:
                continue
            c = int(rec["PUBCHEM_CID"])
            if c not in cids:
                continue
            m = Chem.MolFromSmiles(rec["PUBCHEM_EXT_DATASOURCE_SMILES"])
            if m is None:
                raise ValueError("No structure for CID")
            k = Chem.MolToInchiKey(m)
            what = (
                ids.calls.clean
                if i in CONTROL
                else ids.calls.inhibitor
                if i in CHANGES
                else ids.calls.active
            )
            rows.append(
                {
                    "cid": c,
                    "key": k,
                    "aid": i,
                    "submission": s,
                    "activity": rec["PUBCHEM_ACTIVITY_OUTCOME"],
                    "call": what(rec),
                    "phenotype": rec.get("Phenotype"),
                    "level": rec.get("Potency")
                    or rec.get("AC50_uM")
                    or rec.get("Tested_Concentration"),
                    "qualifier": rec.get("AC50_Qualifier"),
                    "membrane": rec.get("PM_Intensity"),
                    "whole": rec.get("Total_Intensity"),
                    "fold": rec.get("Max Fold Increase"),
                    "at": rec.get("Conc @Max Fold Increase"),
                }
            )
    if len(seen) != N[i]:
        raise ValueError("Unexpected source size")
    if not rows:
        return None
    z = pd.DataFrame(rows)
    idx = x.set_index("cid").key.to_dict()
    if not z.cid.map(idx).equals(z.key):
        raise ValueError("CID and chemical key differ")
    return z


def linked(x, raw):
    base = x[["sid", "cid", "key", "label", "phase4", "result", "include", "position"]]
    table_ = base.merge(raw, on=["cid", "key"], how="inner", validate="m:m")
    if table_.duplicated(["sid", "aid", "submission"]).any():
        raise ValueError("Duplicate match")
    table_["same"] = table_.sid.eq(table_.submission)
    return table_.sort_values(["aid", "sid", "submission"], ignore_index=True)


def agree(z, groups):
    rows = []
    for label, group in groups.items():
        a = z[z.aid.isin(group)]
        for (sid, cid, sub), b in a.groupby(["sid", "cid", "submission"]):
            requested = b.set_index("aid", verify_integrity=True).call.reindex(group)
            calls = requested.fillna(OPEN).tolist()
            r = b.iloc[0]
            rows.append(
                {
                    "series": label,
                    "sid": sid,
                    "cid": cid,
                    "submission": sub,
                    "key": r.key,
                    "same": r.same,
                    "phase4": r.phase4,
                    "label": r.label,
                    "ranked": r.include,
                    "first_list": r.position <= 5,
                    "screen": r.result,
                    "measured": int(requested.notna().sum()),
                    "complete": requested.notna().all(),
                    "calls": "|".join(calls),
                    "later": ids.calls.require(calls),
                }
            )
    return pd.DataFrame(rows)


def shortlist(x, z):
    q = (
        z[z.fraction.eq(1)]
        .sort_values(["fold", "ParticleGAN", "key"], ascending=[True, False, True])
        .copy()
    )
    q["position"] = q.groupby("fold").cumcount() + 1
    if set(q.key) != set(x.key[x.include]) or not q.key.is_unique:
        raise ValueError("Wrong ranking")
    out = x.merge(q[["fold", "key", "position"]], on="key", how="left", validate="m:1")
    out.loc[~out.include, ["fold", "position"]] = np.nan
    if out.position.le(5).sum() != 20:
        raise ValueError("Wrong budget")
    return out


def run(folder, check):
    x = shortlist(table(P / "results.csv.gz"), table(P / "scores.csv.gz"))
    if (
        not x.sid.is_unique
        or x.cid.isna().any()
        or x.groupby("cid").key.nunique().max() > 1
    ):
        raise ValueError("Bad primary grouping")
    paths = [folder / f"{i}.csv.gz" for i in FILES]
    reports = [entries(x, p, i) for p, i in zip(paths, FILES, strict=True)]
    z = linked(x, pd.concat(reports, ignore_index=True))
    records = []
    for i in FILES:
        u = z[z.aid.eq(i)]
        records.append(
            {
                "aid": i,
                "n": N[i],
                "matched_cids": u.cid.nunique(),
                "matched_original": u.sid.nunique(),
                "matched_later": u.submission.nunique(),
                "same_sid": u.loc[u.same, "sid"].nunique(),
                "initial_pass": u.loc[u.result.eq(YES), "sid"].nunique(),
                "chosen": u.loc[u.position.le(5), "sid"].nunique(),
            }
        )
    audit = pd.DataFrame(records)
    registered = x[x.phase4 | x.previous.notna()].copy()
    if GROUPS:
        save(P / "additional_calls.csv", agree(z, GROUPS), check)
    for dest, data in [
        ("additional.csv", z),
        ("additional_counts.csv", audit),
        ("medicines.csv", registered),
        ("additional_sources.json", {p.name: stamp(p) for p in paths}),
    ]:
        save(P / dest, data, check)
    print(D, len(x), len(z), len(registered), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
