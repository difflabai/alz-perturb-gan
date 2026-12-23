"""Cycle 25 conversion (top find): PIANO trajectory audit on this
watch's local SEA-AD data (AnG only).

Source: Wang, Cardenas, Nieto-Caballero et al., "PIANO enables
generative modeling of gene expression and scales multi-omics
integration to 100 million cells", Cell Reports Methods 6:101661,
issue dated 2026-12-21, doi 10.1016/j.crmeth.2026.101661
(peer-reviewed; preprint bioRxiv 2026-08-06). Abstract + Figure
S5 legend read in full 2026-12-23.

PIANO's AD arm GENERATES expression across the SEA-AD continuous
pseudo-progression score (CPS) and reports, in its supplement:
  (a) generated MME expression in SST supertypes DECREASES across
      CPS (upper cortical layers, vulnerable and unaffected
      supertypes alike);
  (b) generated APP expression across CPS INCREASES in the
      L2-specific supertypes L2/3 IT_1 and L2/3 IT_6 and
      DECREASES in the L3-specific supertypes L2/3 IT_10 and
      L2/3 IT_13.
PIANO's AD data are SEA-AD MTG (snRNA + MERFISH). Our local
objects are AnG + LEC from the same consortium's multiregion
release; LEC is allocortical and has no L2/3 layering, so this
audit runs on AnG only -- a CROSS-REGION check of generated
trajectories against measured expression, not a same-data
replication. Stated plainly.

Our check (no GAN fit; expression-only audit, the c22-c24
pattern; host memory is ~230 MB free so this streams CSR rows
via h5py): per donor unit (>=25 cells in the group), mean log2
expression of APP in the L2 group and in the L3 group, and of
MME in the Sst subclass; Spearman of each vs donor CPS_Global
(disease.csv). PIANO's predictions: rho(APP, L2) > 0,
rho(APP, L3) < 0, rho(MME, Sst) < 0.
Controls: (1) donor-level CPS permutation (2,000x; labels permute
at the donor, c22 clustered-null lesson); (2) 20 random genes
matched to APP / MME on mean-expression decile within the union
of audited cells, run through the identical donor-mean pipeline
per group -- a generated-trajectory claim for a NAMED gene must
stand out from what a random gene of the same abundance does.
"""
import json, sys
import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from alztest.data import seaad_annotations

REGION = "AnG"
MIN_CELLS = 25
NRAND = 20
NPERM = 2000
rng = np.random.default_rng(25)
L2_SUPERTYPES = {"L2/3 IT_1", "L2/3 IT_6"}
L3_SUPERTYPES = {"L2/3 IT_10", "L2/3 IT_13"}
TARGETS = ["APP", "MME"]


def supertype_names():
    """cell cluster_label -> supertype name, from the taxonomy
    annotation table (LEVEL_2 rows)."""
    ann = pd.read_csv(DATA / "cluster_annotation_term.csv")
    sup = ann[ann["cluster_annotation_term_set_label"].str.contains("LEVEL_2")]
    return dict(zip(sup["label"].astype(str), sup["name"].astype(str)))


def main():
    ann = seaad_annotations(REGION)
    name_of = supertype_names()
    ann["supertype"] = ann["cluster_label"].astype(str).map(name_of)
    grp = np.full(len(ann), "", dtype=object)
    sub = ann["subclass"].astype(str).values
    sup = ann["supertype"].astype(str).values
    grp[sub == "Sst"] = "sst"
    grp[np.isin(sup, list(L2_SUPERTYPES))] = "l2"
    grp[np.isin(sup, list(L3_SUPERTYPES))] = "l3"
    # cell order in the h5ad is the obs/cell_label order; the
    # annotation frame is indexed by cell_label -- align by the
    # file's own label order, exactly as c24 does.
    f = h5py.File(DATA / f"{REGION}-10X-log2.h5ad", "r")
    symbols = np.array([s.decode() if isinstance(s, bytes) else str(s)
                        for s in f["var/gene_symbol"][:]])
    cell_labels = np.array([s.decode() if isinstance(s, bytes)
                            else str(s) for s in f["obs/cell_label"][:]])
    ann = ann.reindex(cell_labels)
    sub = ann["subclass"].astype(str).values
    sup = ann["supertype"].astype(str).values
    grp = np.full(len(ann), "", dtype=object)
    grp[sub == "Sst"] = "sst"
    grp[np.isin(sup, list(L2_SUPERTYPES))] = "l2"
    grp[np.isin(sup, list(L3_SUPERTYPES))] = "l3"
    donor_of = np.asarray(ann["donor_label"].astype(str))
    union = np.where(grp != "")[0]
    print(f"union cells: {len(union)} "
          f"(sst {(grp[union]=='sst').sum()}, l2 {(grp[union]=='l2').sum()}, "
          f"l3 {(grp[union]=='l3').sum()})", flush=True)

    data_ds, idx_ds, ptr_ds = f["X/data"], f["X/indices"], f["X/indptr"]
    # pass 1: per-gene mean over union cells (block bincount)
    gsums = np.zeros(len(symbols))
    for s in range(0, len(union), 2048):
        rows = union[s:s + 2048]
        lo, hi = int(ptr_ds[rows[0]]), int(ptr_ds[rows[-1] + 1])
        idx = np.asarray(idx_ds[lo:hi]); vals = np.asarray(data_ds[lo:hi], dtype=float)
        gsums += np.bincount(idx, weights=vals, minlength=len(symbols))
    gmean = gsums / max(len(union), 1)
    # random genes matched on mean-expression decile
    qs = np.quantile(gmean[gmean > 0], np.linspace(0, 1, 11))
    def decile(v):
        return int(np.clip(np.searchsorted(qs, v) - 1, 0, 9))
    rand_genes = []
    for t in TARGETS:
        tcol = int(np.where(symbols == t)[0][0])
        pool = np.where((np.array([decile(v) for v in gmean]) == decile(gmean[tcol]))
                        & (gmean > 0))[0]
        pool = [int(c) for c in pool if symbols[c] not in TARGETS]
        pick = rng.choice(pool, size=NRAND // 2, replace=False)
        rand_genes += [(t, str(symbols[c]), int(c)) for c in pick]
    cols = {t: int(np.where(symbols == t)[0][0]) for t in TARGETS}
    for _, gname, c in rand_genes:
        cols[gname] = c
    all_cols = sorted(set(cols.values()))
    col_pos = {c: i for i, c in enumerate(all_cols)}
    # pass 2: per-cell values for target + random genes
    vals = {g: np.zeros(len(union)) for g in cols}
    for j, r in enumerate(union):
        lo, hi = int(ptr_ds[r]), int(ptr_ds[r + 1])
        if hi <= lo:
            continue
        idx = np.asarray(idx_ds[lo:hi]); v = np.asarray(data_ds[lo:hi], dtype=float)
        keep = np.isin(idx, all_cols)
        if not keep.any():
            continue
        for k in np.where(keep)[0]:
            vals[str(symbols[int(idx[k])])][j] = float(v[k])
    f.close()

    dis = pd.read_csv(DATA / "disease.csv", usecols=["donor_label", "CPS_Global"])
    cps_of_donor = dict(zip(dis["donor_label"].astype(str), dis["CPS_Global"]))
    grp_u = grp[union]; donor_u = donor_of[union]

    def donor_rho(gene, group):
        donors, means = [], []
        sub_idx = np.where(grp_u == group)[0]
        for d in np.unique(donor_u[sub_idx]):
            sel = sub_idx[donor_u[sub_idx] == d]
            if len(sel) < MIN_CELLS or d not in cps_of_donor:
                continue
            donors.append(d); means.append(float(np.mean(vals[gene][sel])))
        if len(donors) < 10:
            return None, 0
        cps = np.array([cps_of_donor[d] for d in donors])
        rho, _ = spearmanr(means, cps)
        return float(rho), len(donors)

    out = {"source": "PIANO Cell Rep Methods 2026, doi 10.1016/j.crmeth.2026.101661",
           "region": REGION, "min_cells": MIN_CELLS, "rho": {}, "n_donors": {}}
    checks = [("APP", "l2"), ("APP", "l3"), ("MME", "sst")]
    for gene, group in checks:
        rho, n = donor_rho(gene, group)
        out["rho"][f"{gene}_{group}"] = rho; out["n_donors"][f"{gene}_{group}"] = n
    # permutation nulls (donor-level CPS shuffle) for each check
    out["perm"] = {}
    for gene, group in checks:
        donors, means = [], []
        sub_idx = np.where(grp_u == group)[0]
        for d in np.unique(donor_u[sub_idx]):
            sel = sub_idx[donor_u[sub_idx] == d]
            if len(sel) < MIN_CELLS or d not in cps_of_donor:
                continue
            donors.append(d); means.append(float(np.mean(vals[gene][sel])))
        cps = np.array([cps_of_donor[d] for d in donors]); means = np.array(means)
        null = [abs(spearmanr(means, rng.permutation(cps)).statistic) for _ in range(NPERM)]
        obs = out["rho"][f"{gene}_{group}"]
        out["perm"][f"{gene}_{group}"] = {
            "p95_abs": float(np.quantile(null, 0.95)),
            "p": float(np.mean([x >= abs(obs) for x in null])) if obs is not None else None}
    # random-gene rhos per group
    out["random_genes"] = {}
    for group in ["l2", "l3", "sst"]:
        rs = []
        for _, gname, _ in rand_genes:
            r, _ = donor_rho(gname, group)
            if r is not None:
                rs.append(r)
        out["random_genes"][group] = {
            "mean_abs": float(np.mean(np.abs(rs))) if rs else None,
            "p95_abs": float(np.quantile(np.abs(rs), 0.95)) if rs else None,
            "n": len(rs)}
    out["random_gene_names"] = [g for _, g, _ in rand_genes]
    p = DATA / "c25_piano_trajectory_results.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
