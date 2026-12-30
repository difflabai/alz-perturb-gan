"""Cycle 28 — ACO1 astrocyte check on local SEA-AD.

Source: Ferreira, Schuck, Ferreira & Freitas, "Astrocytic
aconitase 1 (ACO1) expression declines with the progression of
Alzheimer's disease neuropathology across ten regions of the
human cerebral cortex", bioRxiv 10.64898/2026.12.19.775465
(preprint, posted 2026-12-26). Abstract read in full 2026-12-30
via secondary records carrying the verbatim abstract. Their
result: of 26 citrate transport/metabolism genes tested in
astrocytes across the SEA-AD multiregion atlas (6.0M nuclei, 84
donors, ten regions, donor-level mixed model against a
region-specific neuropathology progression score), ACO1 was the
ONLY gene passing FDR: beta = -1.06 SD per score unit,
p = 7.0e-5, negative in all ten regions; SLC13A5 (astrocyte-
enriched citrate transporter) showed no detectable change.

Our check (no fit; c22-c27 audit pattern): local SEA-AD AnG +
LEC (their per-region significance was MTG-only, the highest-
donor region — cross-region, stated plainly; local annotation
is subclass-level Astrocyte). Per donor unit >=25 Astrocyte
cells: donor-mean log2 ACO1 vs donor CPS_Global and ADNC
ordinal. Companion genes: SLC13A5 (their named null) and
SLC13A3 (the weaker, non-specific accompaniment in the group's
earlier work). Nulls: donor-level CPS permutation (2,000x) +
20 random genes matched to ACO1 on mean-expression decile
within the audited cells, same pipeline.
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
rng = np.random.default_rng(28)
ADNC_ORD = {"Not AD": 0, "Low": 1, "Intermediate": 2, "High": 3}
TARGETS = ["ACO1", "SLC13A5", "SLC13A3"]


def run_region(region):
    ann = seaad_annotations(region)
    f = h5py.File(DATA / f"{region}-10X-log2.h5ad", "r")
    symbols = np.array([s.decode() if isinstance(s, bytes) else str(s)
                        for s in f["var/gene_symbol"][:]])
    cell_labels = np.array([s.decode() if isinstance(s, bytes)
                            else str(s) for s in f["obs/cell_label"][:]])
    ann = ann.reindex(cell_labels)
    sub = ann["subclass"].astype(str).values
    union = np.where(sub == "Astrocyte")[0]
    donor_of = np.asarray(ann["donor_label"].astype(str))
    adnc_of = np.asarray(ann["adnc"].astype(str))
    data_ds, idx_ds, ptr_ds = f["X/data"], f["X/indices"], f["X/indptr"]
    gsums = np.zeros(len(symbols))
    for s in range(0, len(union), 512):
        rows = union[s:s + 512]
        lo, hi = int(ptr_ds[rows[0]]), int(ptr_ds[rows[-1] + 1])
        for c0 in range(lo, hi, 20_000_000):
            c1 = min(c0 + 20_000_000, hi)
            idx = np.asarray(idx_ds[c0:c1]); v = np.asarray(data_ds[c0:c1], dtype=float)
            gsums += np.bincount(idx, weights=v, minlength=len(symbols))
    gmean = gsums / max(len(union), 1)
    qs = np.quantile(gmean[gmean > 0], np.linspace(0, 1, 11))
    def decile(v):
        return int(np.clip(np.searchsorted(qs, v) - 1, 0, 9))
    dec_all = np.array([decile(v) for v in gmean])
    tcol = int(np.where(symbols == "ACO1")[0][0])
    pool = [int(c) for c in np.where((dec_all == decile(gmean[tcol])) & (gmean > 0))[0]
            if str(symbols[c]) not in TARGETS]
    rand_cols = [int(c) for c in rng.choice(pool, size=NRAND, replace=False)]
    cols = {t: int(np.where(symbols == t)[0][0]) for t in TARGETS}
    rand_names = []
    for c in rand_cols:
        cols[str(symbols[c])] = c; rand_names.append(str(symbols[c]))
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
    cps_of = dict(zip(dis["donor_label"].astype(str), dis["CPS_Global"]))
    donor_u = donor_of[union]; adnc_u = adnc_of[union]

    def donor_series(gene):
        donors, means, adncs = [], [], []
        for d in np.unique(donor_u):
            sel = np.where(donor_u == d)[0]
            if len(sel) < MIN_CELLS or d not in cps_of or not np.isfinite(cps_of[d]):
                continue
            donors.append(d); means.append(float(np.mean(vals[gene][sel])))
            adncs.append(ADNC_ORD.get(str(adnc_u[sel][0]), np.nan))
        return donors, np.array(means), np.array(adncs, dtype=float)

    out = {"region": region, "n_cells": int(len(union)), "genes": {}}
    for gene in TARGETS:
        donors, means, adncs = donor_series(gene)
        if len(donors) < 10:
            out["genes"][gene] = {"n_donors": len(donors), "rho_cps": None}
            continue
        cps = np.array([cps_of[d] for d in donors])
        rho_cps = float(spearmanr(means, cps).statistic)
        ok = np.isfinite(adncs)
        rho_adnc = float(spearmanr(means[ok], adncs[ok]).statistic) if ok.sum() >= 10 else None
        null = [abs(spearmanr(means, rng.permutation(cps)).statistic) for _ in range(NPERM)]
        out["genes"][gene] = {
            "n_donors": len(donors), "rho_cps": rho_cps, "rho_adnc": rho_adnc,
            "perm_p95_abs": float(np.quantile(null, 0.95)),
            "perm_p": float(np.mean([x >= abs(rho_cps) for x in null]))}
    rs = []
    for g in rand_names:
        donors, means, _ = donor_series(g)
        if len(donors) >= 10:
            cps = np.array([cps_of[d] for d in donors])
            rs.append(float(spearmanr(means, cps).statistic))
    out["random_genes_cps"] = {
        "mean_abs": float(np.mean(np.abs(rs))) if rs else None,
        "p95_abs": float(np.quantile(np.abs(rs), 0.95)) if rs else None,
        "n": len(rs), "names": rand_names}
    print(f"[{region}]", json.dumps(out["genes"]), flush=True)
    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    p = DATA / "c28_aco1_seaad_results.json"
    out = {"iteration": 1, "min_cells": MIN_CELLS, "regions": {}}
    if p.exists():
        out = json.loads(p.read_text())
    for region in ["AnG", "LEC"]:
        if only in (None, region):
            out["regions"][region] = run_region(region)
            p.write_text(json.dumps(out, indent=1))
            print(f"[{region}] written", flush=True)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
