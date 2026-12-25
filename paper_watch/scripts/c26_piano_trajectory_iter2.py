"""Cycle 26 — PIANO trajectory audit, iteration 2 (ONE refinement
over cycle 25's iteration 1, as queued there): per-supertype
trajectories instead of pooled pairs, plus the LEC Sst arm.

Iteration 1 (pooled, AnG): APP L2 rho -0.164 (PIANO's generated
increase does NOT replicate), APP L3 rho -0.442 (replicates),
MME Sst rho -0.327 (replicates). The pooled L2 group mixes two
supertypes (L2/3 IT_1, L2/3 IT_6) that could move in opposite
directions and cancel — the same aggregation failure the source
paper's own SEPTIN4-class lesson (c12) warns about at gene
level, here at supertype level. Iteration 2 asks whether either
L2 supertype individually rises, and whether the L3 fall is
carried by one or both L3 supertypes; and it adds LEC (no L2/3
layering, so no APP arms) for the MME-in-Sst check — a second
region for the one trajectory that replicated cleanly.

Design unchanged otherwise: donor units (>=25 cells in group),
mean log2 vs donor CPS_Global; donor-level CPS permutation
(2,000x); 20 random genes matched on mean-expression decile,
same pipeline. No GAN fit (expression-only audit, c22-c25
pattern); CSR rows streamed via h5py for the host memory window.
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

MIN_CELLS = 25
NRAND = 20
NPERM = 2000
rng = np.random.default_rng(26)
SUPERTYPE_GROUPS = {
    "it1": "L2/3 IT_1", "it6": "L2/3 IT_6",
    "it10": "L2/3 IT_10", "it13": "L2/3 IT_13"}
TARGETS = ["APP", "MME"]


def supertype_names():
    ann = pd.read_csv(DATA / "cluster_annotation_term.csv")
    sup = ann[ann["cluster_annotation_term_set_label"].str.contains("LEVEL_2")]
    return dict(zip(sup["label"].astype(str), sup["name"].astype(str)))


def run_region(region, want_app):
    name_of = supertype_names()
    ann = seaad_annotations(region)
    f = h5py.File(DATA / f"{region}-10X-log2.h5ad", "r")
    symbols = np.array([s.decode() if isinstance(s, bytes) else str(s)
                        for s in f["var/gene_symbol"][:]])
    cell_labels = np.array([s.decode() if isinstance(s, bytes)
                            else str(s) for s in f["obs/cell_label"][:]])
    ann = ann.reindex(cell_labels)
    sub = ann["subclass"].astype(str).values
    sup = ann["supertype"].astype(str).map(name_of).astype(str).values \
        if "supertype" in ann.columns else \
        ann["cluster_label"].astype(str).map(name_of).astype(str).values
    grp = np.full(len(ann), "", dtype=object)
    grp[sub == "Sst"] = "sst"
    if want_app:
        for key, sname in SUPERTYPE_GROUPS.items():
            grp[sup == sname] = key
    donor_of = np.asarray(ann["donor_label"].astype(str))
    union = np.where(grp != "")[0]
    print(f"[{region}] union cells: {len(union)} "
          f"({ {g: int((grp[union]==g).sum()) for g in np.unique(grp[union])} })",
          flush=True)
    data_ds, idx_ds, ptr_ds = f["X/data"], f["X/indices"], f["X/indptr"]
    gsums = np.zeros(len(symbols))
    # chunk by CSR ENTRY count, not rows: a sparse union (LEC Sst)
    # spans hundreds of millions of entries per 2,048 rows and
    # OOM-killed the first two LEC attempts (exit 137).
    for s in range(0, len(union), 512):
        rows = union[s:s + 512]
        lo, hi = int(ptr_ds[rows[0]]), int(ptr_ds[rows[-1] + 1])
        for c0 in range(lo, hi, 20_000_000):
            c1 = min(c0 + 20_000_000, hi)
            idx = np.asarray(idx_ds[c0:c1]); vals_ = np.asarray(data_ds[c0:c1], dtype=float)
            gsums += np.bincount(idx, weights=vals_, minlength=len(symbols))
    gmean = gsums / max(len(union), 1)
    qs = np.quantile(gmean[gmean > 0], np.linspace(0, 1, 11))
    def decile(v):
        return int(np.clip(np.searchsorted(qs, v) - 1, 0, 9))
    dec_all = np.array([decile(v) for v in gmean])
    rand_genes = []
    for t in TARGETS:
        tcol = int(np.where(symbols == t)[0][0])
        pool = [int(c) for c in np.where((dec_all == decile(gmean[tcol])) & (gmean > 0))[0]
                if symbols[c] not in TARGETS]
        pick = rng.choice(pool, size=NRAND // 2, replace=False)
        rand_genes += [(t, str(symbols[c]), int(c)) for c in pick]
    cols = {t: int(np.where(symbols == t)[0][0]) for t in TARGETS}
    for _, gname, c in rand_genes:
        cols[gname] = c
    all_cols = sorted(set(cols.values()))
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

    def donor_series(gene, group):
        donors, means = [], []
        sub_idx = np.where(grp_u == group)[0]
        for d in np.unique(donor_u[sub_idx]):
            sel = sub_idx[donor_u[sub_idx] == d]
            if len(sel) < MIN_CELLS or d not in cps_of_donor:
                continue
            donors.append(d); means.append(float(np.mean(vals[gene][sel])))
        return donors, np.array(means)

    def donor_rho(gene, group):
        donors, means = donor_series(gene, group)
        if len(donors) < 10:
            return None, len(donors)
        cps = np.array([cps_of_donor[d] for d in donors])
        return float(spearmanr(means, cps).statistic), len(donors)

    checks = [("MME", "sst")] + ([("APP", g) for g in SUPERTYPE_GROUPS] if want_app else [])
    out = {"region": region, "rho": {}, "n_donors": {}, "perm": {}, "random_genes": {}}
    for gene, group in checks:
        rho, n = donor_rho(gene, group)
        key = f"{gene}_{group}"
        out["rho"][key] = rho; out["n_donors"][key] = n
        donors, means = donor_series(gene, group)
        if rho is None or len(donors) < 10:
            out["perm"][key] = {"p95_abs": None, "p": None}
            continue
        cps = np.array([cps_of_donor[d] for d in donors])
        null = [abs(spearmanr(means, rng.permutation(cps)).statistic) for _ in range(NPERM)]
        out["perm"][key] = {"p95_abs": float(np.quantile(null, 0.95)),
                            "p": float(np.mean([x >= abs(rho) for x in null]))}
    groups = sorted(set(g for _, g in checks))
    for group in groups:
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
    return out


def main():
    # per-region incremental writes: a killed run keeps the
    # regions it finished (cycle-26 first attempt died silently
    # after the AnG pass when both regions ran in one process).
    only = sys.argv[1] if len(sys.argv) > 1 else None
    p = DATA / "c26_piano_trajectory_iter2_results.json"
    out = {"source": "PIANO Cell Rep Methods 2026, doi 10.1016/j.crmeth.2026.101661",
           "iteration": 2, "min_cells": MIN_CELLS, "regions": {}}
    if p.exists():
        out = json.loads(p.read_text())
    if only in (None, "AnG"):
        out["regions"]["AnG"] = run_region("AnG", want_app=True)
        p.write_text(json.dumps(out, indent=1))
        print("[AnG] written", flush=True)
    if only in (None, "LEC"):
        out["regions"]["LEC"] = run_region("LEC", want_app=False)
        p.write_text(json.dumps(out, indent=1))
        print("[LEC] written", flush=True)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
