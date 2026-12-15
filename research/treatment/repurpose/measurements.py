"""Read the registered LINCS rows for prediction or evaluation in separate steps."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = ("PC3", "MCF7")
LINES = {"A549": "copd", "THP1": "osteo", "NPC": "alz"}
ROUND = "2026-12-15-products"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_panel(folder=HERE):
    u = pd.read_csv(folder / "universe.csv", keep_default_na=False)
    original = pd.read_csv(
        folder.parent / "mechanisms/panel.csv", keep_default_na=False
    )
    for name in ("key", "family", "inchikey", "name"):
        if not original[name].equals(u[name]):
            raise ValueError("Changed universe")
    if not u.key.is_unique or not u.key.is_monotonic_increasing:
        raise ValueError("Ordering")
    train = u.role.eq("fit")
    if set(u.family[train]) & set(u.family[~train]):
        raise ValueError("Family leakage")
    if not u.listing.ne("").equals(u.role.eq("listed")):
        raise ValueError("Eligibility")
    return u


def freeze_path(folder=HERE):
    return folder.parents[1] / "rounds" / ROUND


def register(folder, meta, evaluate):
    u = load_panel(folder)
    prior = pd.read_csv(folder.parent / "mechanisms/signatures.csv")
    target = prior[prior.use == "target"]
    (line,) = target.cell_iname.unique()
    study = LINES[line]
    mapping = u.set_index("inchikey").key
    m = meta.loc[meta.key.isin(mapping.index)].copy()
    m["key"] = m.key.map(mapping)
    common = m.pert_dose.eq(10) & m.pert_time.eq(24)
    own = m.cell_iname.eq(line)
    if set(m.sig_id[common & own]) != set(target.sig_id):
        raise ValueError("Mismatch with registered target signatures")
    if evaluate:
        path = freeze_path(folder)
        if not (path / "picks.json").exists() or not (folder / "rankings.csv").exists():
            raise ValueError("Freeze picks first")
        held = m.key.isin(u.key[u.role.isin(["listed", "history"])])
        mask = (
            held
            & own
            & (
                common
                | (m.pert_dose.eq(10) & m.pert_time.eq(6))
                | (m.pert_dose.between(1, 1.2) & m.pert_time.eq(24))
            )
        )
    else:
        train = m.key.isin(u.key[u.role.eq("fit")])
        mask = common & ((train & own) | m.cell_iname.isin(SOURCE))
    cols = ["key", "cell_iname", "pert_time", "pert_dose", "sig_id", "pert_id"]
    selected = m.loc[mask, cols].sort_values(["key", "cell_iname", "sig_id"])
    if not selected.sig_id.is_unique:
        raise ValueError("Ambiguous signature")
    return study, line, selected


def metadata(lincs, bridge, cache):
    path = cache / "sigmeta.csv.gz"
    links = bridge / "linked.csv"
    signatures = lincs / "siginfo_beta.txt"
    if (
        digest(links)
        != "52021c947a0d887f0c796e59b39f91ed1cbaed49b1526582f3ad762155d5c580"
    ):
        raise ValueError("Chemical matches")
    if (
        digest(signatures)
        != "1a38d7ea2a804be79804af4a27aff9f2537af8f13d3c8af1fdc1fef780f40201"
    ):
        raise ValueError("LINCS release")
    if not path.exists():
        d = pd.read_table(
            signatures,
            usecols=[
                "cell_iname",
                "pert_dose",
                "pert_dose_unit",
                "pert_time",
                "pert_time_unit",
                "pert_type",
                "sig_id",
                "pert_id",
                "qc_pass",
            ],
            low_memory=False,
        )
        with h5py.File(lincs / "cp_coeff_mat.gctx") as h:
            ids = pd.Index(h["0/META/COL/id"][:].astype(str).ravel())
        d = d[
            d.sig_id.isin(ids)
            & d.pert_type.eq("trt_cp")
            & d.qc_pass.gt(0)
            & d.pert_dose_unit.eq("uM")
            & d.pert_time_unit.eq("h")
        ]
        d.merge(pd.read_csv(links), on="pert_id", validate="m:1").to_csv(
            path, index=False
        )
    m = pd.read_csv(path, low_memory=False)
    if (
        not m.sig_id.is_unique
        or not m.pert_dose_unit.eq("uM").all()
        or not m.pert_time_unit.eq("h").all()
        or not m.qc_pass.gt(0).all()
        or not m.pert_type.eq("trt_cp").all()
    ):
        raise ValueError("Invalid metadata")
    return m


def read_matrix(lincs, ids, genes):
    """Select only registered signature IDs for analysis. HDF5 chunks span many rows."""
    mat = lincs / "cp_coeff_mat.gctx"
    if mat.stat().st_size != 36084518760:
        raise ValueError("Verify the archived matrix before use")
    with h5py.File(mat) as h:
        full = pd.Index(h["0/META/COL/id"][:].astype(str).ravel())
        symbols = pd.Index(h["0/META/ROW/id"][:].astype(str).ravel())
        rows, cols = full.get_indexer(ids), symbols.get_indexer(genes)
        if len(genes) != 978 or min(rows) < 0 or min(cols) < 0:
            raise ValueError("Missing measurements")
        data = h["0/DATA/0/matrix"]
        result = np.empty((len(ids), len(cols)), np.float32)
        width = data.chunks[0]
        for j in np.unique(rows // width):
            loc = np.flatnonzero(rows // width == j)
            start = j * width
            result[loc] = data[start : start + width][np.ix_(rows[loc] - start, cols)]
    return pd.DataFrame(result, index=ids, columns=genes)


def unit(x):
    v = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, norms, out=np.zeros_like(v), where=norms > 0)


def standard(x):
    v = np.asarray(x, dtype=np.float64)
    return unit(v - v.mean(axis=1, keepdims=True))


def opposition(y, direction):
    shared = np.isfinite(direction)
    r = standard(y[:, shared])
    axis = standard(direction[None, shared])[0]
    score = -(r @ axis)
    score[(np.linalg.norm(r, axis=1) == 0) | ~np.isfinite(y).all(axis=1)] = np.nan
    return score


def assay(rows, frame, keys):
    q = frame.loc[rows.sig_id].astype(float)
    complete = np.isfinite(q.to_numpy()).all(axis=1)
    q.index = rows.key
    values = q.groupby(level=0).mean().reindex(keys)
    values.loc[values.index.isin(q.index[~complete])] = np.nan
    return values.to_numpy()


def summarize(folder, line, m, expr, evaluate):
    u = load_panel(folder)
    axis = pd.read_csv(
        folder.parent / "mechanisms/direction.csv",
        float_precision="round_trip",
        keep_default_na=False,
        na_values={"direct": [""]},
    )
    if not expr.columns.equals(pd.Index(axis.gene)):
        raise ValueError("Gene order")
    take = u.role.isin(["listed", "history"]) if evaluate else u.role.eq("fit")
    table = pd.DataFrame({"key": u.key[take] if evaluate else u.key}).reset_index(
        drop=True
    )
    if evaluate:
        groups = {
            "target": m[m.pert_time.eq(24) & m.pert_dose.eq(10)],
            "lower": m[m.pert_time.eq(24) & m.pert_dose.between(1, 1.2)],
            "early": m[m.pert_time.eq(6) & m.pert_dose.eq(10)],
        }
    else:
        groups = {k: m[m.cell_iname.eq(k)] for k in SOURCE}
        groups["development"] = m[m.cell_iname.eq(line)]
    arrays = {}
    for name, rows in groups.items():
        values = assay(rows, expr, table.key)
        table[name] = opposition(values, axis.direct.to_numpy(float))
        table[name + "_n"] = (
            table.key.map(rows.key.value_counts()).fillna(0).astype(int)
        )
        if name in SOURCE:
            arrays[name] = values.astype(np.float32)
    if not evaluate and not table.development.notna().equals(take):
        raise ValueError("Development labels must exclude all reserved families")
    return table, arrays


def main(args):
    args.cache.mkdir(exist_ok=True, parents=True)
    meta = metadata(args.lincs, args.bridge, args.cache)
    folders = [f.resolve() for f in args.folders] or [HERE]
    requests = {f: register(f, meta, args.evaluate) for f in folders}
    ids = sorted(set().union(*(set(m.sig_id) for s, line, m in requests.values())))
    genes = pd.read_csv(
        HERE.parent / "mechanisms/direction.csv", keep_default_na=False
    ).gene
    print("Registered", len(ids), "signatures", flush=True)
    expr = read_matrix(args.lincs, ids, genes)
    for folder, (s, line, m) in requests.items():
        table, arrays = summarize(folder, line, m, expr, args.evaluate)
        group = "checks" if args.evaluate else "inputs"
        area = args.cache / s
        area.mkdir(exist_ok=True, parents=True)
        table.to_csv(area / (group + ".csv"), index=False, float_format="%.17g")
        m.to_csv(
            area / (group + "_ids.csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        if arrays:
            np.savez_compressed(
                area / "other.npz", keys=table.key.to_numpy(str), **arrays
            )
        stats = {
            "study": s,
            "target_line": line,
            "signatures": len(m),
            "files": {p.name: digest(p) for p in sorted(area.glob(group + "*csv*"))},
        }
        (area / (group + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
        print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for value in ("lincs", "bridge", "cache"):
        parser.add_argument(value, type=Path)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    main(parser.parse_args())
