"""Identify reused legacy samples while respecting raw and nominal concentration units."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from common import CELL, emit, inputs, read

FILES = {
    "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz": "b78284478d62029f600d4397334c538d363123110affd2454bf0055bd0678e01",
    "GSE92742_Broad_LINCS_sig_info.txt.gz": "19da29c0ee12ddf27f9698cd0da40beaff58657dcde9d382aae068737e831299",
    "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz": "000171e8ce17cb00a3e80a907d97f0bc4218077eb4cb2ac03f4e0f9f4f2e5493",
    "GSE92742_Broad_LINCS_pert_info.txt.gz": "b1945b3fde51021865b12269929cc78ccf2665be27f53a4da9336e4ddcf4b42f",
}


def get(root, k, field):
    (name,) = [s for s in FILES if s.startswith(k) and field in s]
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(name)
    return read(path, sep="\t")


def metadata(root, k, c):
    x = get(root, k, "sig_info")
    ids = get(root, k, "pert_info")[["pert_id", "inchi_key"]]
    x = x[
        x.cell_id.eq(CELL) & x.pert_itime.eq("24 h") & x.pert_type.eq("trt_cp")
    ].copy()
    x = x.merge(ids, on="pert_id", validate="m:1")
    x = x.merge(c, left_on="inchi_key", right_on="inchikey", validate="m:1")
    value = x.pert_idose.str.split(" ", expand=True).reindex(columns=[0, 1])
    x["nominal_uM"] = pd.to_numeric(value[0]) * value[1].astype(str).str.lower().map(
        {"um": 1, "µm": 1, "nm": 0.001}
    )
    assert x.nominal_uM.notna().all()
    if "pert_dose" in x:
        assert x.pert_dose_unit.eq("µM").all() and x.pert_time.eq(24).all()
        x["dose"] = pd.to_numeric(x.pert_dose)
        x["basis"] = "numeric concentration"
    else:
        x["dose"] = x.nominal_uM
        x["basis"] = "nominal only"
    x["release"] = k
    x["legacy"] = x.distil_id.str.split("|", regex=False)
    return x[x.dose.gt(0)].explode("legacy")


def history(root):
    c, _, _ = inputs()
    d = c[c.gap.ne("material")].merge(
        read("../extended/enrolled.csv")[["key", "inchikey"]], on="key", validate="1:1"
    )
    t = pd.concat(
        [metadata(root, key, d) for key in ["GSE92742", "GSE70138"]], ignore_index=True
    )
    t["original_id"] = t.legacy
    t["plate"] = t.legacy.str.extract(r"^(.+?_X\d+(?:\.A\d+)?)")[0]
    t["well"] = t.legacy.str.split(":").str[-1]
    fields = [
        "key",
        "name",
        "result",
        "gap",
        "cap",
        "upper",
        "release",
        "pert_id",
        "sig_id",
        "legacy",
        "original_id",
        "plate",
        "well",
        "dose",
        "nominal_uM",
        "pert_idose",
        "basis",
    ]
    w = read("../quality/wells.csv.gz").rename(
        columns={
            "pert_dose": "modern",
            "rna_plate": "current_plate",
            "rna_well": "current_well",
        }
    )
    w["original_id"] = w.sample_id
    out = t[fields].merge(
        w[
            [
                "original_id",
                "sample_id",
                "key",
                "pert_id",
                "current_plate",
                "current_well",
                "modern",
                "qc_pass",
            ]
        ],
        on=["original_id", "key", "pert_id"],
        how="left",
        validate="m:1",
    )
    out["inside"] = out.dose.le(10) & out.dose.le(out.cap)
    out["same_well"] = out.current_plate.eq(out.plate) & out.current_well.eq(out.well)
    out["same_dose"] = out.modern.eq(out.dose)
    out["passed"] = out.qc_pass.eq(1)
    assert out.loc[out.same_well, "sample_id"].notna().all()
    out = out.sort_values(["name", "release", "dose", "legacy"])
    z = out[out.inside & out.result.eq("Too little data")]
    print(
        CELL,
        len(z),
        z.key.nunique(),
        z.same_well.sum(),
        z.same_dose.sum(),
        z.passed.sum(),
    )
    print(z[~z.same_well][["name", "dose", "legacy"]].head(4).to_string(index=False))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    emit("legacy.csv.gz", history(args.path), args.check)
