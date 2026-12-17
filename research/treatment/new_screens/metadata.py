"""Resolve structures from the two registries. Preserve deposited IDs, concentrations, and plates."""

import argparse
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from common import BASE, CONTROL, TEST, digest, read
from extract import SITES, SIZES


def sheet(root, num):
    wb = openpyxl.load_workbook(
        next(root.glob(f"GSE{num}*xlsx")), read_only=True, data_only=True
    )
    try:
        rows = iter(wb["Sheet1" if num == "274318" else "Metadata"].values)
        fields = next(r for r in rows if str(r[0]).strip().lower() == "*library name")
        idx = {str(k).strip().lower(): i for i, k in enumerate(fields)}

        def frame(names):
            positions = [idx[k] for k in names]
            return pd.DataFrame(
                [[r[j] for j in positions] for r in rows if str(r[0]).startswith("TC")],
                columns=names.values(),
            )

        cols = {
            "*library name": "code",
            "**cell line": "line",
            "treatment": "treatment",
        }
        site = SITES[num]
        if site == "T":
            df = frame(
                {**cols, "*title": "title", "batch": "batch", "description": "desc"}
            )
            desc = df.desc.str.split(" | ", regex=False, expand=True)
            assert (desc[0] + "|" + df.code == df.title).all() and df.line.eq(
                "HepaRG"
            ).all()
            df["dtxsid"] = desc[1]
            assert df.dtxsid.str.fullmatch(r"DTXSID\d+").all()
            df[["deposited", "dose"]] = desc[0].str.extract(r"^(.*) ([\.\d\-e]+)uM$")
            df["dose"] = pd.to_numeric(df.dose, errors="raise")
            df[["plate", "well"]] = df.code.str.split("_", expand=True)
            df["group"] = df.batch.str.extract(r"plategroup:(\d+)")[0]
            assert df.group.notna().all() and df.dose.notna().all()
            # No bottle ID. Do not pool repeats of the substance across plate groups.
            df["stock"] = df.dtxsid + "-PG" + df.group
            df["position"] = ""
            df["time"] = "24h"
            df["type"] = df.treatment.map(
                {"test sample": TEST, "vehicle control": CONTROL}
            ).fillna("other")
            c = df[df.type.eq(CONTROL)]
            assert (
                len(c) == 118
                and c.dose.eq(0).all()
                and c.dtxsid.eq("DTXSID2021735").all()
            )
            df["specified"] = df.dose.between(0.1, 100)
        else:
            df = frame(
                {
                    **cols,
                    "chemical name": "deposited",
                    "chemical sample id": "stock",
                    "chemical concentration": "value",
                    "dose level": "position",
                    "exposure time": "time",
                    "assay plate": "plate",
                    "assay plate well": "well",
                }
            )
            cell = {"U2": "U-2 OS", "HEP": "HepaRG-2D", "MCF": "MCF-7"}[site]
            match = df.line.eq(cell) & df.time.eq("6h" if site == "MCF" else "24h")
            raw = df.stock.fillna("NA").ne("NA")
            assert not (raw & ~match).any()
            assert (df.code == df.plate + "_" + df.well).all()
            df["type"] = np.select(
                [match & raw, match & df.treatment.eq("0.5% DMSO vehicle control")],
                [TEST, CONTROL],
                default="other",
            )
            v = df.value.astype(str).str.split(" ", expand=True)
            df["dose"] = pd.to_numeric(v[0], errors="coerce")
            df["specified"] = v[1].eq("uM")
            assert (df.loc[raw, "dose"] > 0).all() and set(
                pd.to_numeric(df.loc[raw, "position"])
            ) == set(range(1, 9))
            assert df.type.eq(CONTROL).sum() == (492 if site == "MCF" else 435)
        assert len(df) == df.code.nunique() == SIZES[site]
        return df.assign(site=site, producer="unreported")
    finally:
        wb.close()


def compounds(epa, t):
    sys.path.insert(0, str(BASE / "outside_growth"))
    import registries as registry

    expected = {
        "chemical": "327c30e97a44cf45676e7e71f51188d64eae82013a93095dfbfece89afdef859",
        "sample": "c1232edbfac1e0cd68f7b0101160488bc8ebe79ff90f3c3a7893b42b67a8a1c4",
    }
    for k, v in expected.items():
        assert digest(epa / (k + ".sql")) == v
    ids = registry.catalog(epa / "chemical.sql")
    sql = (epa / "sample.sql").read_text()
    rows = re.findall(
        r"\('([^'\\]*)',(\d+),[^,]+,(?:'[^']*'|NULL),('[^']*'|NULL),", sql
    )
    chem = pd.DataFrame(rows, columns=["stock", "chid", "unit"])
    assert len(chem) == chem.stock.nunique() == 295445
    chem["dtxsid"] = chem.chid.map({v: k for k, v in ids.items()})
    roster = read("../growth_transfer/families.csv")
    wanted = registry.products()
    dev = roster[roster.role.eq("development")]
    assert not (
        set(dev.family)
        & set(roster.loc[roster.role.isin(["listed", "no features"]), "family"])
    )
    for r in dev.itertuples():
        assert r.inchikey not in wanted
        wanted[r.inchikey] = {
            "key": r.key,
            "name": r.name,
            "inchikey": r.inchikey,
            "studies": "development",
            "held": "",
        }
    for sid in t.dtxsid.unique():
        ids.setdefault(sid, "")
    matched, _ = registry.identities(wanted, ids)
    verified = pd.DataFrame(matched).drop(columns=["chid"])
    verified = verified.merge(
        roster[["key", "role", "family", "inchikey"]],
        on=["key", "inchikey"],
        validate="m:1",
        how="left",
    )
    assert verified.role.notna().all() and verified.dtxsid.is_unique
    quality = pd.DataFrame(registry.sample_quality(set(verified.dtxsid))).rename(
        columns={"spid": "stock"}
    )
    return chem, verified, quality


def prepare(root):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        tabs = {site: sheet(root, num) for num, site in SITES.items()}
    chem, v, q = compounds(Path(os.environ["CACHE"]) / "parsed", tabs["T"])
    ids = read(root / "Chemical_dictionary.csv.gz").set_index("chem_id").dtxsid
    mirror = read(root / "Sample_key.csv.gz").set_index("sample_id")
    assert ids.index.is_unique and mirror.index.is_unique
    rows = []
    audit = []
    for site, t in tabs.items():
        if site != "T":
            t = t.merge(
                chem[["stock", "dtxsid", "unit"]],
                on="stock",
                how="left",
                validate="m:1",
            )
            sel = t.type.eq(TEST)
            test = t[sel]
            assert test.dtxsid.notna().all()
            t["specified"] = t.specified & t.unit.eq("'uM'")
            if site == "U2":
                assert (test.stock.map(ids) == test.dtxsid).all()
            elif site == "HEP":
                known = test.stock.isin(ids.index)
                assert test.stock[known].nunique() == 65
                assert (test.stock[known].map(ids) == test.dtxsid[known]).all()
        data = np.load(root / (site + ".npz"))
        assert set(data["codes"]) == set(t.code)
        t = t.set_index("code").loc[data["codes"]].reset_index()
        t["reads"] = data["total"]
        t["covered"] = data["covered"]
        if site == "U2":
            m = mirror.loc[t.code].reset_index()
            assert (m.plate_id == t.plate).all() and (m.well_id == t.well).all()
            assert (m.n_reads_mapd == t.reads).all() and (m.n_cov5 == t.covered).all()
            s = t.type.eq(TEST)
            assert (m.stype.eq("test sample") == s).all()
            assert (m.stype.eq("vehicle control") == t.type.eq(CONTROL)).all()
            assert (m.chem_id[s] == t.stock[s]).all() and (
                m.conc[s].astype(float) == t.dose[s]
            ).all()
            assert (m.dose_level[s].astype(int) == t.position[s].astype(int)).all()
            t["producer"] = m.qc_flag
        df = t[t.type.eq(TEST) & t.dose.gt(0)]
        if site != "T":
            df = df[df.specified]
        linked = df.merge(v, on="dtxsid", validate="m:1").merge(
            q, on=["dtxsid", "stock"], how="left", validate="m:1"
        )
        assert linked.code.is_unique
        linked["qc"] = linked.qc.fillna("unknown")
        # Exact chemical QC cautions and unresolved forms are logged, never selected.
        controls = t[t.type.eq(CONTROL)].copy()
        controls["name"] = "DMSO"
        controls["role"] = CONTROL
        audit.append(
            {
                "site": site,
                "counts": len(t),
                "probes": int(data["nprobe"]),
                "landmarks": int((data["seen"] > 0).sum()),
                "controls": len(controls),
                "test": int(t.type.eq(TEST).sum()),
                "positive_uM": len(df),
                "linked": len(linked),
                "explicit_pass": int(linked.qc.eq("pass").sum()),
                "caution": int(linked.qc.eq("caution").sum()),
                "stocks": linked.stock.nunique(),
                "substances": linked.dtxsid.nunique(),
                "plates": t.plate.nunique(),
            }
        )
        rows.extend([linked, controls])
    keep = [
        "site",
        "line",
        "time",
        "code",
        "plate",
        "well",
        "type",
        "stock",
        "position",
        "dose",
        "specified",
        "dtxsid",
        "key",
        "name",
        "role",
        "family",
        "studies",
        "held",
        "inchikey",
        "match",
        "source_name",
        "source_key",
        "removed",
        "deposited",
        "qc",
        "producer",
        "reads",
        "covered",
    ]
    df = (
        pd.concat(rows, ignore_index=True)[keep]
        .fillna("")
        .sort_values(["site", "code"])
    )
    df.to_csv(root / "samples.csv.gz", index=False)
    pd.DataFrame(audit).to_csv(root / "archive.csv", index=False)
    print(pd.DataFrame(audit).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    prepare(p.parse_args().root)
