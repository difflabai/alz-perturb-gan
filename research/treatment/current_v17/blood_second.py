"""Align the public 24 h LINCS vectors by full structure without any OP3 drug outcomes."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import blood_data as bd
import blood_vehicle as bv
import context_data as cd
from v17 import HERE

NAMES = {"copd": "LUNG", "osteo": "BONE", "alz": "NEURON"}
ROOTS = {
    d: Path(os.environ[k]).resolve() / "research/treatment" for d, k in NAMES.items()
}
LUNG = ROOTS["copd"]
if HERE.parent != ROOTS[bd.STUDY]:
    raise ValueError("Check repository paths")
sys.path.insert(0, str(LUNG / "lincs"))
import catalogue as cat
import extract as lib

from three_base import structural

DEST = bv.B / "second"
NALL = 141
ELIGIBLE = 121
NEAR = "near"
EXACT = "exact"
SPACES = ("landmark", "expanded")
PLAN = {
    "osteo": "3a8cda30e05be42319e91f9f17bd8d2fa40bcc45",
    "copd": "cb6c9135afcff3f80478fb6b7478042e887e1043",
    "alz": "163e4d7aa5dbd1c2b8dc83f40875b3502c2f2600",
}
STAMPS = {
    "lincs/catalogue.py": "8fbe4f14f062f792ef93017f74a0cb002e423b922a979e8d560b1995e0cf563a",
    "lincs/extract.py": "1e9bf9a20e4be08defcd73a4794e32b4375367e67a16ba0f496171250d4716aa",
    "morphology/kernels.py": "d1a43f2bd796a458fe36d60869a50d59a9875fd3c7dc6f6731db49f6a4449f7b",
}


def save(name, value, check):
    cd.publish(DEST / name, value, check)


def load(name):
    return cd.read(DEST / name)


def catalog():
    for k, v in STAMPS.items():
        if cd.stamp(LUNG / k) != v:
            raise ValueError(f"Changed {k}")
    c = cd.read(bv.B / "compounds.csv")
    if (
        len(c) != NALL
        or c.eligible.sum() != ELIGIBLE
        or not c.inchikey.is_unique
        or not c.inchikey.is_monotonic_increasing
        or not c.drug.is_unique
    ):
        raise ValueError("Compound panel changed")
    return c


def parent_peaks(keys):
    rows = []
    for d, k in ROOTS.items():
        ref = cd.read(k / "parent_levels/current.csv")
        r = cd.read(k / "extended/enrolled.csv")
        t = r[r.group.isin(["added", "original"])]
        joined = ref.merge(
            t[["key", "name", "inchikey"]], on=["key", "name"], validate="1:1"
        )
        if len(joined) != len(ref) or not joined.inchikey.is_unique:
            raise ValueError("Unresolved reference")
        z = joined.loc[
            joined.inchikey.isin(keys),
            [
                "key",
                "name",
                "inchikey",
                "reference",
                "free_peak_min_uM",
                "free_peak_max_uM",
            ],
        ]
        rows.append(z.assign(project=d))
    return pd.concat(rows, ignore_index=True)


def linked(compounds, ref):
    c = compounds[
        ["inchikey", "drug", "eligible", "level", "roster", "in_range"]
    ].copy()
    out = []
    for r in c.itertuples():
        prior = ref[ref.inchikey == r.inchikey]
        lo = pd.to_numeric(prior.free_peak_min_uM, errors="coerce")
        hi = pd.to_numeric(prior.free_peak_max_uM, errors="coerce")
        if ((lo > hi) | (lo < 0) | (hi < 0)).any():
            raise ValueError("Incorrect peak")
        label = "unknown"
        if hi.notna().any():
            label = (
                "above"
                if r.level > hi.max()
                else "lower"
                if r.level <= lo.min()
                else "upper_only"
            )
        out.append(
            {
                "inchikey": r.inchikey,
                "projects": "|".join(prior.project),
                "names": "|".join(sorted(set(prior.name))),
                "estimates": hi.count(),
                "min_uM": lo.min(),
                "max_uM": hi.max(),
                "different_estimates": hi.nunique() > 1 or lo.nunique() > 1,
                "blood_estimate": label,
            }
        )
    return c.merge(pd.DataFrame(out), how="left", on="inchikey", validate="1:1")


def partition(table, n=5):
    """Assign families once for all sets. Exclude relatives even if only one is scored."""
    counts = table[table.near].family.value_counts()
    assignments = {}
    sizes = np.zeros(n, int)
    for name, count in sorted(counts.items(), key=lambda r: (-r[1], r[0])):
        j = int(sizes.argmin())
        sizes[j] += count
        assignments[name] = j
    if sizes.min() < 1:
        raise ValueError("Too few families")
    return table.family.map(assignments).fillna(-1).astype(int)


def metadata(c, ids):
    if len(ids) != 718157 or not ids.is_unique:
        raise ValueError("Expected public release")
    lookup = cat.library()
    s = cat.info()
    s = s[
        (s.qc_pass == 1) & (s.pert_time == 24) & s.pert_dose.between(0.8, 1.25)
    ].copy()
    s = s.merge(lookup[["pert_id", "key"]], validate="m:1", on="pert_id")
    s = s.rename(columns={"key": "inchikey"})
    s = s[s.inchikey.isin(c.loc[c.eligible, "inchikey"])].copy()
    s["row"] = ids.get_indexer(s.sig_id)
    s["exact"] = s.pert_dose.eq(1.0)
    if (
        len(s) != 3902
        or not s.sig_id.is_unique
        or s.inchikey.nunique() != 107
        or s[s.exact].inchikey.nunique() != 32
    ):
        raise ValueError("Unexpected metadata")
    s["distance"] = np.abs(np.log2(s.pert_dose)).round(11)
    fields = ["inchikey", "cell_iname"]
    s = s.sort_values(fields + ["distance", "pert_dose", "sig_id"], ignore_index=True)
    yes = s.row.ge(0)
    nearest = s[yes].groupby(fields).pert_dose.transform("first")
    s["selected"] = yes & s.pert_dose.eq(nearest.reindex(s.index))
    s["side"] = -1
    kept = s[s.selected]
    if not s.loc[yes & s.exact, "selected"].all():
        raise ValueError("Dropped exact signature")

    # Each line is held entirely on its assigned side for a given compound.
    def block(v):
        values = sorted(set(v), key=lambda a: hashlib.sha256(a.encode()).hexdigest())
        return v.map({k: i % 2 for i, k in enumerate(values)})

    s.loc[kept.index, "side"] = kept.groupby("inchikey").cell_iname.transform(block)
    r = c[["drug", "inchikey", "eligible"]].copy()
    r["known"] = r.inchikey.isin(lookup.key)
    r["family"] = r.inchikey.map(
        structural(
            c[["inchikey", "SMILES"]].rename(
                columns={"inchikey": "key", "SMILES": "smiles"}
            )
        )
    )
    for tag, t in [("near", s[s.selected]), ("exact", s[s.selected & s.exact])]:
        counts = t.groupby("inchikey")
        r[tag + "_lines"] = (
            r.inchikey.map(counts.cell_iname.nunique()).fillna(0).astype(int)
        )
        r[tag + "_profiles"] = r.inchikey.map(counts.size()).fillna(0).astype(int)
        r[tag] = r[tag + "_lines"].gt(0)
    if (
        r.family.isna().any()
        or (r.exact & ~r.near).any()
        or (r.near & ~r.eligible).any()
    ):
        raise ValueError("Unresolved family")
    r["proxy"] = r.near_lines.ge(3)
    r["fold"] = partition(r)
    if r.groupby("family").fold.nunique().max() != 1:
        raise ValueError("Split family")
    return s, r


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def prepare(folder, check):
    if not __debug__:
        raise ValueError("Assertions required")
    c = catalog()
    src = Path(os.environ["LINCS"]) / "cp_coeff_mat.gctx"
    path = bv.external(folder) / "lincs.npz"
    print("Verifying LINCS", flush=True)
    lib.verify(src)
    print("Checking panel", flush=True)
    with h5py.File(src, "r") as h:
        ids = pd.Index(h["0/META/COL/id"][:].astype(str).ravel())
        genes = h["0/META/ROW/id"][:].astype(str).ravel()
        if len(np.unique(genes)) != len(genes) or len(genes) != 12327:
            raise ValueError("Gene IDs")
        sig, roster = metadata(c, ids)
        select = np.sort(sig.loc[sig.selected, "row"].to_numpy())
        if not np.isin(select, np.arange(len(ids))).all():
            raise ValueError("Bad signature index")
        info = cat.read("geneinfo_beta.txt")
        landmark = np.isin(
            genes, info.loc[info.feature_space == "landmark", "gene_symbol"]
        )
        if landmark.sum() != 978:
            raise ValueError("Landmark genes")
        a = h["0/DATA/0/matrix"]
        if a.shape != (len(ids), len(genes)):
            raise ValueError("Wrong order")
        print("Reading", len(select), "verified rows", flush=True)
        x = lib.select(a, select)
        np.testing.assert_array_equal(
            ids[select], sig[sig.selected].sort_values("row").sig_id
        )
    if not np.isfinite(x).all() or len(select) != len(np.unique(select)):
        raise ValueError("Invalid coefficient table")
    out = {
        "signatures": ids[select].to_numpy(str),
        "genes": genes,
        "landmark": landmark,
        "values": x,
    }
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            for k, v in out.items():
                np.testing.assert_array_equal(z[k], v)
    else:
        with path.open("xb") as f:
            np.savez(f, **out)
    save("cohort.csv", roster, check)
    save("levels.csv.gz", sig, check)
    save(
        "source.json",
        {
            "sha256": {k: digest(v) for k, v in out.items()},
            "etag": lib.ETAG,
            "recorded": cat.PINS,
            "scripts": STAMPS,
        },
        check,
    )
    print(roster[["eligible", "near", "proxy", "exact"]].sum().to_dict(), flush=True)


def panels(folder, check):
    c = catalog()
    record = json.loads((DEST / "source.json").read_text())
    with np.load(bv.external(folder) / "lincs.npz", allow_pickle=False) as z:
        files = {k: z[k] for k in z}
    if (
        record["sha256"] != {k: digest(v) for k, v in files.items()}
        or record["etag"] != lib.ETAG
        or record["recorded"] != cat.PINS
        or record["scripts"] != STAMPS
    ):
        raise ValueError("Changed source")
    roster = load("cohort.csv")
    keys = ["drug", "inchikey", "eligible"]
    pd.testing.assert_frame_equal(roster[keys], c[keys])
    signatures = load("levels.csv.gz")
    kept = signatures[signatures.selected].sort_values("row", ignore_index=True)
    np.testing.assert_array_equal(kept.sig_id, files["signatures"])
    ref = parent_peaks(c.inchikey)
    save("other_projects.csv", ref, check)
    peaks = linked(c, ref)
    if not (peaks.in_range <= peaks.blood_estimate.isin(["lower", "upper_only"])).all():
        raise ValueError("Lost an estimate")
    save("exposure.csv", peaks, check)
    genes = cd.read(bv.B / "genes.csv.gz").gene
    gene = pd.DataFrame({"gene": files["genes"], "landmark": files["landmark"]})
    gene = gene[gene.gene.isin(genes)]
    if gene.landmark.sum() < 100:
        raise ValueError("Too few shared genes")
    save("panel.csv", gene.reset_index(drop=True), check)
    print("Common", len(gene), int(gene.landmark.sum()), "landmarks", flush=True)
    return roster, kept, files["values"][:, gene.index], gene.reset_index(drop=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.prepare:
        prepare(a.folder, a.check)
    panels(a.folder, a.check)
