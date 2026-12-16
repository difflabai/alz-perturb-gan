"""Read measured landmarks, summarize donor wells and score the frozen directions."""

import argparse
import gzip
import hashlib
import json

import numpy as np
import pandas as pd

from donor_io import CACHE, NERVE, read, save, validate, verified


def nerve_archive():
    """Read only the 978 declared landmarks from the normalized GEO matrix."""
    m = read("neural_wells.csv.gz")
    probes = read("probes.csv")
    assert m.id.is_unique and probes.ID.is_unique
    keep = set(probes.ID)
    rows = {}
    with gzip.open(verified(NERVE), "rb") as f:
        for line in f:
            if line.startswith(b"!series_matrix_table_begin"):
                break
        names = [s.strip(b'"').decode() for s in next(f).rstrip().split(b"\t")]
        assert names[1:] == m.id.tolist()
        for line in f:
            if line.startswith(b"!series_matrix_table_end"):
                break
            k, _, values = line.partition(b"\t")
            code = k.strip(b'"').decode()
            if code in keep:
                if code in rows:
                    raise ValueError("repeated probe")
                rows[code] = np.fromstring(values.decode(), sep="\t", dtype=np.float64)
    if set(rows) != keep:
        raise ValueError("missing landmark")
    good = probes[probes.gene.notna()]
    matrix = np.column_stack([rows[v] for v in good.ID])
    if matrix.shape != (len(m), 977) or not np.isfinite(matrix).all():
        raise ValueError("intensity")
    np.savez(
        CACHE / "nerve_landmarks.npz",
        values=matrix,
        genes=good.gene.to_numpy(str),
        ids=m.id.to_numpy(str),
        strict=good.strict.to_numpy(bool),
    )
    print("GSE119291", matrix.shape, flush=True)


def blood_archive():
    """Read OP3 raw integer counts. The separate scaled X layer is never used."""
    import h5py
    from scipy.sparse import csr_matrix

    from design import blood_meta, op_frame, op_input

    f = op_input()
    obs = op_frame(f)
    wells = blood_meta(obs)
    save("blood_wells.csv.gz", wells, True)
    row = pd.Index(wells.id).get_indexer(
        obs.plate_name.astype(str) + "_" + obs.well.astype(str)
    )
    labels = np.stack(
        [
            obs.cell_type.eq("Myeloid cells"),
            obs.cell_type.eq("T cells"),
            obs.cell_type_orig.eq("Myeloid cells"),
        ]
    )
    groups = ["myeloid", "T", "earlier labels"]
    records = []
    with h5py.File(f, "r") as z:
        counts = z["raw/X"]
        genes = z["raw/var/_index"].asstr()[:].astype(str)
        if (
            not pd.Index(genes).is_unique
            or np.any(row < 0)
            or tuple(counts.attrs["shape"]) != (len(row), len(genes))
        ):
            raise ValueError("OP3 matrix")
        ptr = counts["indptr"][:].astype(np.int64)
        if (
            np.any(np.diff(ptr) <= 0)
            or ptr[0] != 0
            or ptr[-1] != len(counts["data"])
            or ptr[-1] != len(counts["indices"])
        ):
            raise ValueError("row pointers")
        # Store only landmark counts and library sizes. Sum across all genes
        # before discarding unused genes.
        landmark = set(read("../repurpose/contrasts.csv.gz").gene)
        selected = np.array([g in landmark for g in genes])
        out = np.zeros((len(groups) * len(wells), selected.sum()), dtype=np.int64)
        total = np.zeros(len(out), dtype=np.int64)
        seen = np.zeros(len(out), dtype=np.int64)
        index_hash = hashlib.sha256()
        data_hash = hashlib.sha256()
        for i in range(0, len(row), 4096):
            j = min(i + 4096, len(row))
            a, b = ptr[i], ptr[j]
            values = counts["data"][a:b]
            col = counts["indices"][a:b]
            index_hash.update(col.tobytes())
            data_hash.update(values.tobytes())
            if (
                not np.isfinite(values).all()
                or not np.equal(values, np.round(values)).all()
                or values.min() <= 0
                or col.min() < 0
                or col.max() >= len(genes)
            ):
                raise ValueError("raw counts must be positive integers")
            # Require valid sparse columns, then sum cells into each well.
            mat = csr_matrix(
                (values.astype(np.int64), col, ptr[i : j + 1] - a),
                shape=(j - i, len(genes)),
            )
            g, k = np.nonzero(labels[:, i:j])
            ids = len(wells) * g + row[k + i]
            membership = csr_matrix(
                (np.ones(len(k), dtype=np.int64), (ids, k)), shape=(len(out), j - i)
            )
            seen += np.asarray(membership.sum(axis=1)).ravel()
            total += np.asarray(membership @ mat.sum(axis=1)).ravel()
            out += (membership @ mat[:, selected]).toarray()
        for g, c in enumerate(["myeloid", "Tcell", "original"]):
            np.testing.assert_array_equal(
                seen[g * len(wells) : (g + 1) * len(wells)], wells[c]
            )
        if np.any(out.sum(axis=1) > total) or np.any(total[seen > 0] == 0):
            raise ValueError("bad sum")
        records.append(
            {
                "file": "GSE279945 raw/X",
                "data": data_hash.hexdigest(),
                "indices": index_hash.hexdigest(),
                "indptr": hashlib.sha256(ptr.tobytes()).hexdigest(),
                "symbols": hashlib.sha256("\n".join(genes).encode()).hexdigest(),
                "genes": len(genes),
                "features": int(selected.sum()),
                "cells": len(row),
            }
        )
    np.savez(
        CACHE / "blood_landmarks.npz",
        values=out,
        genes=genes[selected],
        ids=np.tile(wells.id.to_numpy(str), len(groups)),
        panel=np.repeat(groups, len(wells)),
        total=total,
        cells=seen,
    )
    (CACHE / "raw.json").write_text(json.dumps(records))
    print("GSE279945", out.shape, flush=True)


def opposition(x, axis):
    """Negative Pearson correlation over observed landmark genes."""
    axis = np.asarray(axis, float)
    good = np.isfinite(axis)
    if np.count_nonzero(good) < 800:
        raise ValueError("few genes")
    y = np.asarray(x, float)[:, good]
    y = y - y.mean(axis=1, keepdims=True)
    u = axis[good] - axis[good].mean()
    scale = np.linalg.norm(y, axis=1) * np.linalg.norm(u)
    return np.divide(
        -np.sum(y * u, axis=1), scale, out=np.full(len(y), np.nan), where=scale > 0
    )


def axis(genes):
    d = read("../repurpose/contrasts.csv.gz").set_index("gene")
    a = d.loc[genes, ["direct", "separate"]]
    if not a.notna().direct.equals(a.notna().separate):
        raise ValueError("different landmarks")
    return a


def add_score(m, delta, genes, variant):
    w = axis(genes)
    q = m.copy()
    q["genes"] = int(w.direct.notna().sum())
    q["variant"] = variant
    q["direct"] = opposition(delta, w.direct)
    q["particle"] = opposition(delta, w.separate)
    if not np.isfinite(q[["direct", "particle"]].to_numpy()).all():
        raise ValueError("missing response")
    return q


def nerve_score():
    s = read("neural_wells.csv.gz")
    with np.load(CACHE / "nerve_landmarks.npz", allow_pickle=False) as z:
        genes, x, strict = z["genes"], z["values"], z["strict"]
        np.testing.assert_array_equal(z["ids"], s.id)
    veh = s.kind.eq("vehicle").to_numpy()
    baseline, median = np.zeros_like(x), np.zeros_like(x)
    s["controls"] = 0
    for batch, g in s.groupby("batch"):
        ids = g.index.to_numpy()
        ref = ids[veh[ids]]
        if len(ref) < 8:
            raise ValueError(batch)
        baseline[ids] = x[ref].mean(axis=0)
        median[ids] = np.median(x[ref], axis=0)
        s.loc[ids, "controls"] = len(ref)
        for i in ref:
            other = ref[ref != i]
            baseline[i] = x[other].mean(axis=0)
            median[i] = np.median(x[other], axis=0)
            s.loc[i, "controls"] -= 1
    # Pooled robust variation uses within-batch vehicle medians, including
    # each vehicle in the scale estimate, not in its own contrast.
    pool = []
    for _, g in s.loc[veh].groupby("batch"):
        m = x[g.index]
        pool.append(m - np.median(m, axis=0))
    scale = np.maximum(0.1, 1.4826 * np.median(np.abs(np.vstack(pool)), axis=0))
    data = []
    used = read("planned.csv")
    links = used[used.screen == "GSE119291"][["drug", "level"]]
    linked = pd.MultiIndex.from_frame(s[["drug", "level"]]).isin(
        pd.MultiIndex.from_frame(links)
    )
    keep = linked | s.kind.eq("vehicle").to_numpy()
    m = s.loc[keep].copy().assign(screen="GSE119291")
    for label, delta, mask in [
        ("main", x - baseline, strict),
        ("robust", (x - median) / scale, strict),
        ("wide", x - baseline, np.ones(len(genes), dtype=bool)),
    ]:
        data.append(add_score(m, delta[keep][:, mask], genes[mask], label))
    return pd.concat(data, ignore_index=True)


def log_cpm(x, total):
    return np.log2(1 + np.asarray(x, dtype=float) * (1e6 / np.asarray(total)[:, None]))


def blood_score():
    c = read("paired_controls.csv.gz")
    chosen = read("planned.csv")
    drugs = chosen[chosen.screen == "OP3"].drug
    with np.load(CACHE / "blood_landmarks.npz", allow_pickle=False) as z:
        x, genes, total = z["values"], z["genes"], z["total"]
        positions = pd.MultiIndex.from_arrays([z["panel"], z["ids"]])
        count = z["cells"]
    data = []
    for variant, panel, source, n in [
        ("main", "myeloid", "myeloid", 20),
        ("main", "T", "T", 20),
        ("50 cells", "myeloid", "myeloid50", 50),
        ("earlier labels", "myeloid", "earlier labels", 20),
    ]:
        t = c[c.panel.eq(source)].copy()
        idx = positions.get_indexer(
            pd.MultiIndex.from_arrays(
                [
                    np.repeat("myeloid" if source == "myeloid50" else source, len(t)),
                    t.id,
                ]
            )
        )
        if not positions.is_unique or idx.min() < 0:
            raise ValueError("lookup")
        np.testing.assert_array_equal(count[idx], t.cells.to_numpy())
        t["ix"] = idx
        controls = t[(t.kind == "vehicle") & (t.cells >= n)].set_index("id")
        eligible = t[t.drug.isin(drugs) & t.eligible].copy()
        comp = controls.loc[eligible.vehicle]
        r = eligible.ix.to_numpy()
        o = comp.ix.to_numpy()
        if not np.array_equal(eligible.batch.to_numpy(), comp.batch.to_numpy()):
            raise ValueError("mismatched control")
        delta = log_cpm(x[r], total[r]) - log_cpm(x[o], total[o])
        eligible["panel"] = panel
        eligible["controls"] = 1
        eligible["relative_share"] = (eligible.cells / eligible.total) / (
            eligible.control_cells / eligible.control_total
        )
        eligible["transcripts"] = total[r]
        eligible["vehicle_transcripts"] = total[o]
        data.append(add_score(eligible, delta, genes, variant))
        if variant != "main":
            continue
        # One vehicle per library. For the plate sensitivity compare with
        # the pooled counts of eligible vehicle wells, excluding self.
        extra = []
        for plate, g in controls.groupby("plate"):
            for test in (True, False):
                v = (
                    eligible[eligible.plate == plate].copy()
                    if test
                    else g.reset_index().copy()
                )
                if not len(v):
                    continue
                ids = v.ix.to_numpy()
                if len(g) < 3 or not v.unit.isin(g.unit).all() or g.unit.nunique() != 1:
                    raise ValueError("plate")
                raw = x[g.ix].sum(axis=0)[None, :]
                lib = np.array([total[g.ix].sum()])
                if not test:
                    raw = raw - x[ids]
                    lib = lib - total[ids]
                v["controls"] = len(g) - int(not test)
                v["panel"] = panel
                v["vehicle"] = "plate pool"
                v["control_cells"] = g.cells.sum() - (0 if test else v.cells)
                v["control_total"] = g.total.sum() - (0 if test else v.total)
                v["relative_share"] = (v.cells / v.total) / (
                    v.control_cells / v.control_total
                )
                v["transcripts"] = total[ids]
                v["vehicle_transcripts"] = int(lib[0]) if test else lib
                d = log_cpm(x[ids], total[ids]) - log_cpm(raw, lib)
                extra.append(add_score(v, d, genes, "plate"))
        data.extend(extra)
    return (
        pd.concat(data, ignore_index=True)
        .assign(screen="OP3")
        .drop(columns=["ix", "eligible"])
    )


def measurements(screen, check):
    f = nerve_score() if screen == "GSE119291" else blood_score()
    if f.duplicated(["panel", "id", "variant"]).any():
        raise ValueError("double count")
    if screen == "OP3":
        note = pd.DataFrame(json.loads((CACHE / "raw.json").read_text()))
        save("raw.csv", note, check)
    save(screen + "_scores.csv.gz", f.sort_values(["panel", "variant", "id"]), check)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("screen", choices=["GSE119291", "OP3"])
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    validate()
    if args.prepare:
        if args.screen == "GSE119291":
            nerve_archive()
        else:
            blood_archive()
    measurements(args.screen, not args.write)
