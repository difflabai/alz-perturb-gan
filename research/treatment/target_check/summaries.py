"""Read existing human-cell signature summaries. No drug outcome enters these features."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from common import LINE, STUDY, dump, read, sha
from published import ARCHIVE, checksum, file_for

TYPES = {"xpr": "trt_xpr", "oe": "trt_oe", "shRNA": "trt_sh"}
DIRECTION = {"xpr": -1, "oe": 1, "shRNA": -1}
META = "1a38d7ea2a804be79804af4a27aff9f2537af8f13d3c8af1fdc1fef780f40201"


def lookup(path):
    if sha(path) != META:
        raise ValueError("wrong metadata version")
    cols = [
        "sig_id",
        "det_wells",
        "cmap_name",
        "pert_type",
        "pert_time",
        "cell_iname",
        "qc_pass",
    ]
    frame = read(path, usecols=cols, sep="\t")
    frame = frame[frame.pert_type.isin(TYPES.values())].copy()
    if frame.sig_id.duplicated().any():
        raise ValueError("duplicate metadata ID")
    stamp = frame.sig_id.str.split(":").str[0]
    frame["stamp"] = stamp + "_" + frame.det_wells + "_" + frame.cmap_name
    return frame


def matched(meta, kind, ids):
    names = pd.Index(ids)
    uniq = ~names.duplicated(keep=False)
    valid = meta[meta.pert_type.eq(TYPES[kind])].copy()
    known = valid.sig_id.isin(names[uniq])
    safe = ~meta.stamp.duplicated(keep=False) & ~meta.det_wells.str.contains(
        "|", regex=False, na=True
    )
    stamp = valid.stamp.isin(names[uniq]) & safe.reindex(valid.index)
    idx = valid.sig_id.where(known, valid.stamp.where(stamp))
    ambiguous = known & stamp & valid.sig_id.ne(valid.stamp)
    valid["reference"] = idx.where(~ambiguous)
    valid["exact"] = known.astype(int)
    tied = valid.reference.duplicated(keep=False)
    valid["position"] = (
        names.get_indexer(valid.reference)
        if uniq.all()
        else pd.Series(np.flatnonzero(uniq), index=names[uniq])
        .reindex(valid.reference)
        .fillna(-1)
        .to_numpy(int)
    )
    picked = valid[~tied & valid.position.ge(0)]
    passed = picked[
        picked.qc_pass.gt(0)
        & picked.pert_time.eq(96)
        & picked.cmap_name.notna()
        & picked.cell_iname.notna()
    ]
    if (
        not passed.position.is_unique
        or not (names[passed.position].to_numpy() == passed.reference.to_numpy()).all()
    ):
        raise ValueError("bad signature mapping")
    info = {
        "archive": kind,
        "matrix": len(ids),
        "unique_matrix": int(uniq.sum()),
        "metadata": len(valid),
        "mapped": len(picked),
        "exact": int(picked.exact.sum()),
        "usable": len(passed),
        "all_genes": passed.cmap_name.nunique(),
        "lines": passed.cell_iname.nunique(),
    }
    return passed, info


def direction():
    t = read("../repurpose/contrasts.csv.gz", usecols=["gene", "direct", "separate"])
    if (
        len(t) != 978
        or not t.gene.is_unique
        or not t.direct.isna().equals(t.separate.isna())
    ):
        raise ValueError("disease direction")
    return t.dropna().reset_index(drop=True)


def score(matrix, axis):
    def center(x):
        z = np.asarray(x, dtype=np.float64)
        z = z - z.mean(axis=1, keepdims=True)
        scale = np.linalg.norm(z, axis=1, keepdims=True)
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError("invalid signature")
        return z / scale

    x = center(matrix)
    return -(x @ center(axis).T)


def read_one(base, kind, meta, genes, ax):
    path = file_for(base, kind)
    size, etag = ARCHIVE[kind]
    if checksum(path, size) != etag:
        raise ValueError("bad checksum for " + kind)
    with h5py.File(path, "r") as h:
        names = h["0/META/COL/id"][:].astype(str).ravel()
        row = pd.Index(h["0/META/ROW/id"][:].astype(str).ravel())
        x = h["0/DATA/0/matrix"]
        if x.shape != (len(names), len(row)):
            raise ValueError("wrong matrix")
        idx = row.get_indexer(ax.gene)
        if min(idx) < 0:
            raise ValueError("missing landmark")
        ok, info = matched(meta, kind, names)
        keep = ok[ok.cmap_name.isin(genes)].sort_values("position", ignore_index=True)
        pos = keep.position.to_numpy()
        values = np.zeros((len(pos), 2))
        covered = np.zeros(len(pos), bool)
        chunk = x.chunks[0] if x.chunks else 256
        for group in np.unique(pos // chunk):
            j = group * chunk
            sel = np.flatnonzero(pos // chunk == group)
            v = x[j : j + chunk][np.ix_(pos[sel] - j, idx)]
            values[sel] = score(v, ax[["direct", "separate"]].to_numpy().T)
            covered[sel] = True
        if not covered.all():
            raise ValueError("partial read")
    out = keep[
        [
            "sig_id",
            "reference",
            "cell_iname",
            "cmap_name",
            "qc_pass",
            "pert_time",
            "position",
        ]
    ].copy()
    out = out.rename(columns={"cell_iname": "line", "cmap_name": "gene"})
    out.insert(0, "archive", kind)
    out["direct"] = values[:, 0]
    out["generated"] = values[:, 1]
    info.update(
        selected=len(out),
        genes=out.gene.nunique(),
        local=int(out.line.eq(LINE).sum()),
        landmarks=len(ax),
    )
    return out, info


def aggregate(z):
    z = z.copy()
    z["sign"] = z.archive.map(DIRECTION)
    cols = ["sign", "gene", "archive"]
    lines = z.groupby([*cols, "line"], as_index=False).agg(
        direct=("direct", "median"),
        generated=("generated", "median"),
        profiles=("sig_id", "size"),
    )
    other = (
        lines[lines.line.ne(LINE)]
        .groupby(cols, as_index=False)
        .agg(
            outside=("direct", "median"),
            generated=("generated", "median"),
            lines=("line", "size"),
            profiles=("profiles", "sum"),
        )
    )
    within = (
        lines[lines.line.eq(LINE)]
        .drop(columns="line")
        .rename(
            columns={
                "direct": "local",
                "generated": "local_generated",
                "profiles": "local_n",
            }
        )
    )
    evidence = other.merge(within, on=cols, how="outer", validate="1:1").sort_values(
        cols, ignore_index=True
    )
    evidence["supported"] = evidence.lines.ge(2)
    ess = evidence.copy()
    ess.loc[~ess.supported, ["outside", "generated"]] = np.nan
    by_gene = ess.groupby(["sign", "gene"], as_index=False).agg(
        proxy=("outside", "median"),
        generated=("generated", "median"),
        sources=("outside", "count"),
        local=("local", "median"),
        local_sources=("local", "count"),
    )
    return lines, evidence, by_gene


def features(by_gene):
    d = (
        read("mechanisms.csv")
        .query("sign!=0")[["key", "sign", "gene"]]
        .drop_duplicates()
        .sort_values(["key", "gene"], ignore_index=True)
    )
    if d.duplicated(["key", "gene"]).any():
        raise ValueError("conflicting signs")
    u = d.merge(by_gene, on=["sign", "gene"], how="left", validate="m:1")
    group = u.groupby("key", as_index=False).agg(
        proxy=("proxy", "median"),
        generated=("generated", "median"),
        covered=("proxy", "count"),
        genes=("gene", "size"),
        local=("local", "median"),
        local_n=("local", "count"),
    )
    if not group.proxy.isna().equals(group.generated.isna()) or not group.covered.gt(
        0
    ).equals(group.proxy.notna()):
        raise ValueError("paired proxy missing")
    return u, group


def run(meta_file, base, check, single=None):
    m = lookup(meta_file)
    ax = direction()
    d = read("mechanisms.csv")
    scores = []
    src = []
    for kind in [single] if single else list(TYPES):
        keep = set(d.gene[d.sign == DIRECTION[kind]])
        z, info = read_one(base, kind, m, keep, ax)
        scores.append(z)
        src.append(info)
        print(STUDY, info, flush=True)
    if single:
        return
    raw = pd.concat(scores, ignore_index=True)
    lines, evidence, by_gene = aggregate(raw)
    links, drugs = features(by_gene)
    for n, t in [
        ("mapping.csv", pd.DataFrame(src)),
        ("profiles.csv.gz", raw),
        ("lines.csv.gz", lines),
        ("sources.csv", evidence),
        ("by_gene.csv", by_gene),
        ("link_scores.csv", links),
        ("by_drug.csv", drugs),
    ]:
        dump(n, t, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("metadata", type=Path)
    p.add_argument("matrices", type=Path)
    p.add_argument("--only", choices=sorted(ARCHIVE))
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(a.metadata, a.matrices, not a.write, a.only)
