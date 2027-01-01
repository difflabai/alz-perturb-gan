"""Cycle 29 — glial clock dissociation audit on local SEA-AD.

Source: Thumar & Mathys, "Glial transcriptomic clock
associations with chronological age and Alzheimer's pathology
in late life", bioRxiv 10.64898/2026.12.17.774903 (preprint,
posted 2026-12-21). Abstract read in full 2026-01-01 via
multiple records carrying it verbatim, plus the full-text
reader. Their result: published Muralidharan glial clocks
(astrocyte, microglia, oligodendrocyte, OPC), applied WITHOUT
retraining to ROSMAP (358-422 donors/cell type) and SEA-AD
(79-80 donors), track chronological age across adulthood
(Ling et al., rho 0.63-0.70) but NOT within late life — among
older donors without pathologic AD, pooled clock-age Spearman
rho is 0.00-0.09 — while age-adjusted clock scores still rise
with AD pathology in both late-life cohorts (pooled +0.64 to
+1.00 years per Braak stage; +1.78 to +3.28 years with
pathologic AD). FKBP5 is named as one of a small number of
genes contributing to BOTH the adulthood age association and
the late-life Braak association.

Our audit (no ParticleGAN fit; c22-c28 pattern): we do NOT
hold the Muralidharan clock weights, so we cannot score their
clocks — stated plainly. The weakest testable form of the
dissociation on data we hold: in local SEA-AD (AnG + LEC;
donors aged 65-100, mean 88.5 — a late-life cohort by
construction), a donor-level glial expression profile should
carry (a) little chronological-age signal and (b) more
pathology (CPS_Global) signal, under the SAME estimator.
Estimator: leave-one-donor-out ridge regression on donor x
subclass pseudobulk (top-200 donor-variable panel genes,
standardized on the training fold), scored by Spearman
(pred, true). Subclasses: Astrocyte, Immune (the local
microglia/PVM stand-in, as in the cycle-2 LL loop),
Oligodendrocyte, OPC; donor units >=25 cells. Null: target-
label permutation (2,000x) against the fixed LOO predictions.
Gene-selection is unsupervised (variance only, no target
contact) — noted as a limit, not a leak of the target.

FKBP5 arm (the paper's named shared contributor): donor-mean
FKBP5 per glial subclass vs age, CPS_Global and Braak ordinal
(0-VI parsed from disease.csv). Paper direction: FKBP5 rises
with Braak in late life. Nulls: CPS permutation (2,000x) +
20 expression-decile-matched random genes (matched within
each subclass's cells, CPS arm only).

Limits: one cohort, two regions (theirs is DLPFC), subclass
resolution, a locally trained ridge is NOT their clock — a
positive here shows the dissociation's precondition holds in
this cohort's glial profiles; it does not replicate their
clock numbers.
"""
import json, re, sys
import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from alztest.data import seaad_annotations

GLIA = ["Astrocyte", "Immune", "Oligodendrocyte", "OPC"]
PANEL = 500
TOPVAR = 200
MIN_CELLS = 25
NRAND = 20
NPERM = 2000
RIDGE_ALPHA = 100.0
rng = np.random.default_rng(29)
BRAAK_ORD = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}


def loo_ridge_spearman(X, y):
    """LOO ridge on standardized features; returns Spearman(pred, y)."""
    n = len(y)
    pred = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i
        Xtr, ytr = X[tr], y[tr]
        mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
        sd[sd == 0] = 1.0
        Z = (Xtr - mu) / sd
        z = (X[i] - mu) / sd
        yc = ytr - ytr.mean()
        A = Z.T @ Z + RIDGE_ALPHA * np.eye(Z.shape[1])
        w = np.linalg.solve(A, Z.T @ yc)
        pred[i] = ytr.mean() + z @ w
    return float(spearmanr(pred, y).statistic), pred


def perm_p95(pred, y):
    null = [abs(spearmanr(pred, rng.permutation(y)).statistic)
            for _ in range(NPERM)]
    obs = abs(spearmanr(pred, y).statistic)
    return float(np.quantile(null, 0.95)), float(np.mean([x >= obs for x in null]))


def run_region(region):
    ann = seaad_annotations(region)
    f = h5py.File(DATA / f"{region}-10X-log2.h5ad", "r")
    symbols = np.array([s.decode() if isinstance(s, bytes) else str(s)
                        for s in f["var/gene_symbol"][:]])
    cell_labels = np.array([s.decode() if isinstance(s, bytes)
                            else str(s) for s in f["obs/cell_label"][:]])
    ann = ann.reindex(cell_labels)
    sub_all = ann["subclass"].astype(str).values
    donor_all = ann["donor_label"].astype(str).values
    data_ds, idx_ds, ptr_ds = f["X/data"], f["X/indices"], f["X/indptr"]
    glia_rows = np.where(np.isin(sub_all, GLIA))[0]
    # pass 1: gene means over glial cells (1-in-4 subsample of glial rows)
    gsums = np.zeros(len(symbols)); gcount = 0
    rows = glia_rows[::4]
    for s in range(0, len(rows), 4096):
        blk = rows[s:s + 4096]
        lo, hi = int(ptr_ds[blk[0]]), int(ptr_ds[blk[-1] + 1])
        for c0 in range(lo, hi, 20_000_000):
            c1 = min(c0 + 20_000_000, hi)
            idx = np.asarray(idx_ds[c0:c1]); v = np.asarray(data_ds[c0:c1], dtype=float)
            gsums += np.bincount(idx, weights=v, minlength=len(symbols))
        gcount += len(blk)
    gmean = gsums / max(gcount, 1)
    panel_cols = np.argsort(-gmean)[:PANEL]
    # FKBP5 + decile-matched random genes (on glial mean expression)
    qs = np.quantile(gmean[gmean > 0], np.linspace(0, 1, 11))
    def decile(v):
        return int(np.clip(np.searchsorted(qs, v) - 1, 0, 9))
    fkbp5_col = int(np.where(symbols == "FKBP5")[0][0])
    pool = [int(c) for c in np.where((np.array([decile(v) for v in gmean]) == decile(gmean[fkbp5_col])) & (gmean > 0))[0]
            if str(symbols[c]) != "FKBP5"]
    rand_cols = [int(c) for c in rng.choice(pool, size=NRAND, replace=False)]
    rand_names = [str(symbols[c]) for c in rand_cols]
    extra_cols = [fkbp5_col] + rand_cols
    all_cols = np.sort(np.unique(np.concatenate([panel_cols, extra_cols])))
    pos_of = {int(c): i for i, c in enumerate(all_cols)}
    # pass 2: (donor, subclass) sums over all_cols, glial rows only
    donors = sorted(set(donor_all[glia_rows].tolist()))
    d_id = {d: i for i, d in enumerate(donors)}
    s_id = {s: i for i, s in enumerate(GLIA)}
    cell_key = np.array([d_id[d] * len(GLIA) + s_id[s]
                         for d, s in zip(donor_all[glia_rows], sub_all[glia_rows])])
    ncol = len(all_cols)
    sums = np.zeros((len(donors) * len(GLIA), ncol), dtype=np.float64)
    counts = np.zeros(len(donors) * len(GLIA))
    grows = glia_rows
    for r0 in range(0, len(grows), 4096):
        blk = grows[r0:r0 + 4096]
        counts += np.bincount(cell_key[r0:r0 + len(blk)],
                              minlength=len(donors) * len(GLIA))
        lo, hi = int(ptr_ds[blk[0]]), int(ptr_ds[blk[-1] + 1])
        idx = np.asarray(idx_ds[lo:hi]); v = np.asarray(data_ds[lo:hi], dtype=float)
        # entries span every row from blk[0] to blk[-1]; map each
        # entry back to its position within blk (scattered rows)
        span_rows = np.arange(blk[0], blk[-1] + 1)
        span_ptr = ptr_ds[blk[0]:blk[-1] + 2].astype(np.int64)
        entry_row = np.repeat(span_rows, np.diff(span_ptr)) - blk[0]
        blk_pos = np.searchsorted(blk - blk[0], entry_row)
        in_blk = (blk_pos < len(blk)) & ((blk - blk[0])[np.minimum(blk_pos, len(blk) - 1)] == entry_row)
        keep = np.isin(idx, all_cols) & in_blk
        if keep.any():
            k_idx = idx[keep]; k_v = v[keep]; k_row = blk_pos[keep]
            pos = np.searchsorted(all_cols, k_idx)
            key = cell_key[r0:r0 + len(blk)][k_row] * ncol + pos
            flat = sums.ravel()
            np.add.at(flat, key, k_v)
            sums = flat.reshape(sums.shape)
    f.close()
    sums = sums.reshape(len(donors), len(GLIA), ncol)
    counts = counts.reshape(len(donors), len(GLIA))
    with np.errstate(invalid="ignore", divide="ignore"):
        pb = np.where(counts[..., None] >= MIN_CELLS,
                      sums / np.maximum(counts[..., None], 1), np.nan)
    # donor covariates
    dis = pd.read_csv(DATA / "disease.csv")
    don = pd.read_csv(DATA / "donor.csv", usecols=["donor_label", "donor_age_value"])
    cps_of = dict(zip(dis["donor_label"].astype(str), dis["CPS_Global"]))
    age_of = dict(zip(don["donor_label"].astype(str), don["donor_age_value"]))
    braak_of = {}
    for d, b in zip(dis["donor_label"].astype(str), dis["Braak"].astype(str)):
        m = re.search(r"(0|I{1,3}|IV|V|VI)\s*$", b)
        braak_of[d] = BRAAK_ORD.get(m.group(1), np.nan) if m else np.nan
    panel_pos = [pos_of[int(c)] for c in panel_cols]
    fk_pos = pos_of[fkbp5_col]
    rand_pos = [pos_of[c] for c in rand_cols]

    out = {"region": region, "subclasses": {}}
    for si, sname in enumerate(GLIA):
        ok = np.where(counts[:, si] >= MIN_CELLS)[0]
        if len(ok) < 15:
            out["subclasses"][sname] = {"n_donors": int(len(ok))}
            continue
        X = pb[ok, si][:, panel_pos]
        dlist = [donors[i] for i in ok]
        age = np.array([age_of.get(d, np.nan) for d in dlist], dtype=float)
        cps = np.array([cps_of.get(d, np.nan) for d in dlist], dtype=float)
        braak = np.array([braak_of.get(d, np.nan) for d in dlist], dtype=float)
        # top-variable panel genes within this subclass
        var = np.nanvar(X, axis=0)
        top = np.argsort(-var)[:TOPVAR]
        Xv = X[:, top]
        m = np.isfinite(age) & np.isfinite(cps)
        entry = {"n_donors": int(m.sum())}
        rho_age, pred_age = loo_ridge_spearman(Xv[m], age[m])
        rho_cps, pred_cps = loo_ridge_spearman(Xv[m], cps[m])
        p95_age, p_age = perm_p95(pred_age, age[m])
        p95_cps, p_cps = perm_p95(pred_cps, cps[m])
        entry.update({"age_rho": rho_age, "age_perm_p95_abs": p95_age,
                      "age_perm_p": p_age, "cps_rho": rho_cps,
                      "cps_perm_p95_abs": p95_cps, "cps_perm_p": p_cps})
        # FKBP5 arm
        fk = pb[ok, si][:, fk_pos]
        fk_e = {}
        for name, y in (("age", age), ("cps", cps), ("braak", braak)):
            mm = np.isfinite(fk) & np.isfinite(y)
            if mm.sum() >= 10 and np.std(fk[mm]) > 0:
                fk_e[f"rho_{name}"] = float(spearmanr(fk[mm], y[mm]).statistic)
            else:
                fk_e[f"rho_{name}"] = None
        mm = np.isfinite(fk) & np.isfinite(cps)
        if mm.sum() >= 10 and np.std(fk[mm]) > 0:
            null = [abs(spearmanr(fk[mm], rng.permutation(cps[mm])).statistic)
                    for _ in range(NPERM)]
            fk_e["cps_perm_p95_abs"] = float(np.quantile(null, 0.95))
            fk_e["cps_perm_p"] = float(np.mean([x >= abs(fk_e["rho_cps"]) for x in null]))
            rs = []
            for rp in rand_pos:
                rv = pb[ok, si][:, rp]
                m2 = np.isfinite(rv) & np.isfinite(cps)
                if m2.sum() >= 10 and np.std(rv[m2]) > 0:
                    rs.append(float(spearmanr(rv[m2], cps[m2]).statistic))
            fk_e["rand_cps_p95_abs"] = float(np.quantile(np.abs(rs), 0.95)) if rs else None
            fk_e["rand_cps_n"] = len(rs)
        entry["fkbp5"] = fk_e
        out["subclasses"][sname] = entry
        print(f"[{region}/{sname}]", json.dumps(entry), flush=True)
    out["random_genes"] = rand_names
    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    p = DATA / "c29_glial_clock_results.json"
    out = {"iteration": 1, "regions": {}}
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
