"""Build concentration-level NCI and PRISM observations from public inputs."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

INPUTS = {
    "matched.csv": "994b31b531a85243faef37440efbe120615dc34c3e2384186baa7344c0653b87",
    "new.csv": "6bca4aaa10e1e76fe65a44613f9cbc139fec6655976d925c30835b8d25234401",
    "old.csv": "13cd330649dd94886ab5704fd0319532e77d92ce8ea2cfc64f1ce86347f55849",
}
PRISM = {
    "20237757": "a358beb9efbc96b3d777cbb0212e4cd724080f17970d241627ccd17855d21939",
    "20237769": "b93436b5f4bcf5fd14589697be4ca8f99ffd99d639223080380bc514c3718d27",
}
CACHE = {
    "links.csv.gz": "65166b18db7a002933fc599472a3195d8ee1e624b26b4bbf58e4b4ecf93a79fc",
    "growth.csv.gz": "209e65bd0d47009771c9a29159058c862d845e61eb5ce907b6fe2a83dd98a867",
}


def verify(root, digests):
    for file, h in digests.items():
        with (root / file).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != h:
                raise ValueError(file)


def read(file):
    return pd.read_csv(file, float_precision="round_trip", low_memory=False)


def output(path, frame, check):
    content = frame.to_csv(index=False, float_format="%.15g", lineterminator="\n")
    if check:
        if path.read_text() != content:
            raise ValueError(path)
    else:
        path.write_text(content)


def norm(name):
    return "".join(c for c in name.removesuffix("/ATCC").upper() if c.isalnum())


def read_nci(f):
    q = read(f).rename(
        columns={
            "CELL_NAME": "CELLNAME",
            "CONCENTRATION_UNIT": "CONCUNIT",
            "CONCENTRATION": "LCONC",
            "AVERAGE_GIPRCNT": "M_GIPRCNT",
            "AVERAGE_PTC": "M_PTC",
            "PANEL_CODE": "PANELCDE",
            "CELL_NUMBER": "CELLNBR",
            "PANEL_NUMBER": "PANELNBR",
            "LOG_HI_CONCENTRATION": "LHICONC",
        }
    )
    if set(q.PREFIX) != {"S"}:
        raise ValueError("Wrong NSC sequence")
    r = q.loc[q.CONCUNIT.eq("M")].copy()
    if r.duplicated(["NSC", "EXPID", "LHICONC", "PANELNBR", "CELLNBR", "LCONC"]).any():
        raise ValueError("Repeated readout")
    r["dose"] = r.LCONC.map(lambda x: 10 ** (6 + x))
    if not (r.dose.gt(0) & np.isfinite(r.dose)).all():
        raise ValueError("Invalid units")
    return r


def screening(obs, link, panel):
    cell_ids = obs[["PANELNBR", "CELLNBR", "CELLNAME"]].drop_duplicates()
    if cell_ids.duplicated(["PANELNBR", "CELLNBR"]).any():
        raise ValueError("Ambiguous cell")
    tag = obs.merge(panel, on=["PANELNBR", "CELLNBR", "CELLNAME"], validate="m:1")
    print(
        len(obs),
        len(tag),
        tag.CELLNAME.nunique(),
        "of",
        obs.CELLNAME.nunique(),
        "names",
        flush=True,
    )
    tag = tag.merge(link[["NSC", "key"]], on="NSC", validate="m:1")
    tag["exp"] = tag.NSC.astype(str) + ":" + tag.EXPID + ":" + tag.LHICONC.astype(str)
    tag = tag.rename(columns={"M_GIPRCNT": "net", "M_PTC": "ptc", "CELLNAME": "cell"})
    # Unstable starting counts can produce extreme growth ratios. Keep a sensitivity check.
    tag["net_limited"] = tag.net.where(tag.net.ne(999))
    tag["ptc_limited"] = tag.ptc.where(tag.ptc.ge(0))
    fields = ["key", "dose"]
    stats = tag.groupby(fields).agg(
        rows=("ptc", "size"),
        runs=("exp", "nunique"),
        nscs=("NSC", lambda z: "|".join(map(str, sorted(set(z))))),
        missing=("ptc", lambda x: x.isna().sum()),
        negative=("ptc", lambda x: x.lt(0).sum()),
        high=("net", lambda x: x.eq(999).sum()),
    )
    cells = (
        tag.groupby([*fields, "cell"])[["ptc", "net", "ptc_limited", "net_limited"]]
        .median()
        .reset_index()
    )
    aggregate = cells.groupby(fields).agg(
        ptc=("ptc", "median"),
        net=("net", "median"),
        ptc_limited=("ptc_limited", "median"),
        net_limited=("net_limited", "median"),
        n_ptc=("ptc", "count"),
        n_net=("net", "count"),
        ptc_under=("ptc", lambda x: x.lt(80).sum()),
        net_under=("net", lambda x: x.lt(80).sum()),
    )
    a = (
        cells[cells.cell.eq("A549/ATCC")]
        .set_index(fields)[["ptc", "net", "ptc_limited", "net_limited"]]
        .add_prefix("lung_")
    )
    out = stats.join(aggregate).join(a).reset_index()
    return out, cells


def prism(files, cache, lines, keys):
    # Restore the matched cell lines behind each frozen PRISM median.
    lines = lines[["CELLNAME"]].rename(columns={"CELLNAME": "cell"}).copy()
    lines["normalized"] = lines.cell.map(norm)
    raw = read(files / "20237769")
    keep = raw[raw.passed_str_profiling.eq(True)].copy()
    keep["normalized"] = keep.ccle_name.str.split("_").str[0].map(norm)
    keep = keep[~keep.normalized.duplicated(False)]
    paired = lines.merge(
        keep[["normalized", "row_name", "ccle_name"]], on="normalized", validate="1:1"
    )
    if paired[paired.cell.eq("A549/ATCC")].row_name.tolist() != ["ACH-000681"]:
        raise ValueError("Lung cell")
    a = read(cache / "growth.csv.gz")
    cols = read(cache / "links.csv.gz")
    a = a[a.key.isin(keys)].copy()
    cols = cols[cols.key.isin(keys)].copy()
    if not a.screen.eq("PRISM secondary").all() or not a.identity.eq("full").all():
        raise ValueError("Mixed screen")
    levels = sorted(10.0 / 4**i for i in range(8))

    def match(v):
        z = [d for d in levels if abs(v / d - 1) <= 0.001]
        if len(z) != 1:
            raise ValueError("Ambiguous grid")
        return z[0]

    cols["anchor"] = cols.dose.map(match)
    matrix = pd.read_csv(files / "20237757", index_col=0, float_precision="round_trip")
    if matrix.shape != (489, 13008):
        raise ValueError("Changed PRISM")
    matrix = matrix[~matrix.index.str.endswith("_FAILED_STR")]
    if len(matrix) != 481:
        raise ValueError("Unexpected sample count")
    paired = paired[paired.row_name.isin(matrix.index)].copy()
    mapped = paired.set_index("row_name").cell
    predicted = []
    for (k, d), g in cols.groupby(["key", "anchor"]):
        values = np.exp2(matrix[g.column_name].median(axis=1))
        expected = a[a.key.eq(k) & a.anchor.eq(d)].iloc[0]
        if not (
            np.isclose(
                values.median() if values.count() >= 100 else np.nan,
                expected.panel,
                rtol=1e-12,
                atol=0,
                equal_nan=True,
            )
            and np.isclose(
                values["ACH-000681"], expected.A549, rtol=1e-12, atol=0, equal_nan=True
            )
            and values.count() == expected.lines
        ):
            raise ValueError(
                f"Growth replay {k} {d} {values.median()} vs {expected.panel}, {values.count()} vs {expected.lines}"
            )
        for row, line in mapped.items():
            predicted.append(
                {"key": k, "anchor": d, "cell": line, "ratio": values[row] * 100}
            )
    p = pd.DataFrame(predicted)
    return a[["key", "anchor", "low", "high", "lines", "panel", "A549"]], p, paired


def overlap(aggregate, cells, pm):
    frames = []
    for lab, pmatch in pm.groupby("key"):
        obs = cells.loc[cells.key.eq(lab)]
        if obs.empty:
            continue
        # All combinations within twofold retained. Choose nearest only in the analysis.
        j = obs.merge(pmatch, on=["key", "cell"], validate="m:m")
        j = j[np.maximum(j.dose / j.anchor, j.anchor / j.dose) <= 2].dropna(
            subset=["ratio", "ptc", "net"]
        )
        if len(j):
            frames.append(j)
    q = pd.concat(frames, ignore_index=True)
    return (
        q.groupby(["key", "dose", "anchor"])
        .agg(
            common_cells=("cell", "nunique"),
            prism=("ratio", "median"),
            ptc=("ptc", "median"),
            net=("net", "median"),
        )
        .reset_index()
    )


def run(root, cache, files, check):
    verify(root, INPUTS)
    verify(files, PRISM)
    verify(cache, CACHE)
    link = read(root / "matched.csv")
    new, old = read_nci(root / "new.csv"), read_nci(root / "old.csv")
    panel = (
        new[["PANELNBR", "CELLNBR", "CELLNAME"]]
        .drop_duplicates()
        .sort_values("CELLNAME")
    )
    assert len(panel) == panel.CELLNAME.nunique() == 60
    grouped = {}
    cells = {}
    for name, obs in [("legacy", old), ("HTS384", new)]:
        grouped[name], cells[name] = screening(obs, link, panel)
    all_rows = pd.concat(
        [t.assign(screen=name) for name, t in grouped.items()], ignore_index=True
    )
    paired_keys = set(all_rows.key)
    # Also keep PRISM for all listed drugs to enumerate previous growth conflicts.
    drugs = {}
    for var in ("LUNG", "BONE", "NEURON"):
        folder = Path(os.environ[var]) / "research/treatment"
        r = read(folder / "extended/enrolled.csv")
        drugs[folder] = r[r.group.isin(["original", "added"])]
    keep = set().union(*(set(r.key) for r in drugs.values()))
    if not paired_keys <= keep:
        raise ValueError("Wrong roster")
    growth, raw, lines = prism(files, cache, panel, keep)
    common = pd.concat(
        [
            overlap(grouped[name], block, raw).assign(screen=name)
            for name, block in cells.items()
        ],
        ignore_index=True,
    )
    for folder, r in drugs.items():
        out = folder / "growth_panels"
        study = folder.parents[1].name
        for key, tab in {
            "parents": link,
            "nci": all_rows,
            "prism": growth,
            "shared": common,
        }.items():
            x = tab[tab.key.isin(r.key)]
            print(study, key, len(x), x.key.nunique(), flush=True)
            output(out / (key + ".csv"), x, check)
        output(out / "cells.csv", lines, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nci", type=Path)
    p.add_argument("earlier_cache", type=Path)
    p.add_argument("prism", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.nci, args.earlier_cache, args.prism, args.check)
