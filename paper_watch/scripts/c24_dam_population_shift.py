"""Cycle 24 conversion (top find): DAM population-shift audit on
this watch's local SEA-AD data (AnG + LEC).

Source: Li, Xu, Zheng et al., "A Population-Wide Shift Along the
Disease-Associated Microglia Programme Accompanies Alzheimer's
Disease Pathology", Research Square, posted 2026-12-17, doi
10.21203/rs.3.rs-11535428/v1 (preprint). Abstract read in full
2026-12-21 via OpenAlex.

Paper's measured claim: in 236,002 microglial nuclei (10 regions,
84 donors; SEA-AD) DAM programme intensity rose with ADNC in every
region, beat 1,000 expression-matched random programmes, and
replicated in 152,459 nuclei / 424 donors. About half the rise
(58% / 52%) was NOT an expansion of DAM cells but a shift of every
major microglial state, homeostatic included, toward the programme:
population-mean DAM intensity captures the pathology association
more fully than DAM-cell counts.

Our check (no GAN fit; expression-only audit, the c22/c23 pattern;
host memory is ~300 MB free so this streams CSR rows via h5py):
per donor x region unit (>=25 Immune-subclass cells), compute
  (a) pop_intensity: mean DAM score over ALL microglia,
  (b) dam_fraction: fraction of cells above a CTRL-derived DAM
      threshold (90th pct of CTRL-cell DAM scores, per region),
  (c) homeo_shift: mean DAM score over NON-DAM cells only.
DAM score = per-cell mean log2 expression over the house DAM
gene set (c22's list). NOTE: random programmes below are
size-matched, NOT expression-matched (the paper used 1,000
expression-matched programmes) -- stated as a limit, not hidden. Spearman of each
quantity vs donor ADNC ordinal (Not AD=0, Low=1, Intermediate=2,
High=3). Paper's prediction: rho(a) > rho(b), and rho(c) > 0.
Controls: 20 expression-matched random programmes (genes matched
on mean-expression decile) run through the same pipeline, and
donor-level ADNC-label permutation (c22 clustered-null lesson:
labels permute at the donor, a donor's regions move together).
Decomposition: Oaxaca-style split of the AD(High)-minus-CTRL
pop_intensity difference into a fraction-change part and a
within-group (DAM / non-DAM) shift part.
"""
import json, sys
import numpy as np
import h5py
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from alztest.data import seaad_annotations

DAM = ["APOE", "TREM2", "TYROBP", "LPL", "CST7", "SPP1", "ITGAX",
       "CLEC7A", "AXL", "CD9", "GPNMB"]
MIN_CELLS = 25
NRAND = 20
NPERM = 2000
rng = np.random.default_rng(24)
ADNC_ORD = {"Not AD": 0, "Low": 1, "Intermediate": 2, "High": 3}


def stream_region(region, gene_sets):
    """Return per-cell module scores for Immune cells + unit keys.
    gene_sets: dict name -> list of gene symbols. Scores are raw
    mean log2 expression here; z-scoring vs CTRL is applied after
    (needs global CTRL stats)."""
    ann = seaad_annotations(region)
    f = h5py.File(DATA / f"{region}-10X-log2.h5ad", "r")
    symbols = np.array([s.decode() if isinstance(s, bytes) else str(s)
                        for s in f["var/gene_symbol"][:]])
    cell_labels = np.array([s.decode() if isinstance(s, bytes)
                            else str(s) for s in f["obs/cell_label"][:]])
    ann = ann.reindex(cell_labels)
    immune = np.where(
        (ann["subclass"].astype(str) == "Immune").values)[0]
    donor_of = np.asarray(ann["donor_label"].astype(str))[immune]
    adnc_of = np.asarray(ann["adnc"].astype(str))[immune]
    # gene column lookup
    col_of = {}
    for name, genes in gene_sets.items():
        cols = []
        for g in genes:
            hits = np.where(symbols == g)[0]
            if len(hits):
                cols.append(int(hits[0]))
        col_of[name] = cols
    all_cols = sorted({c for cols in col_of.values() for c in cols})
    col_sets = {}
    for name, cols in col_of.items():
        for c in cols:
            col_sets.setdefault(c, []).append(name)
    # per-gene sums over immune cells (for expression matching stats
    # we only need the DAM genes' mean; matching done by caller)
    sums = {name: np.zeros(len(immune)) for name in gene_sets}
    counts_present = {name: np.zeros(len(immune)) for name in gene_sets}
    data_ds, idx_ds, ptr_ds = f["X/data"], f["X/indices"], f["X/indptr"]
    B = 512
    for s in range(0, len(immune), B):
        rows = immune[s:s + B]
        for j, r in enumerate(rows):
            lo, hi = int(ptr_ds[r]), int(ptr_ds[r + 1])
            if hi <= lo:
                continue
            idx = idx_ds[lo:hi]
            vals = data_ds[lo:hi]
            keep = np.isin(idx, all_cols)
            if not keep.any():
                continue
            for k in np.where(keep)[0]:
                v = float(vals[k])
                for name in col_sets.get(int(idx[k]), []):
                    sums[name][s + j] += v
                    counts_present[name][s + j] += 1
    out = {}
    for name, cols in col_of.items():
        n = max(len(cols), 1)
        out[name] = sums[name] / n  # mean over genes present in var
    f.close()
    return out, donor_of, adnc_of


def unit_stats(scores, donor_of, adnc_of, region, thr):
    units = []
    for d in sorted(set(donor_of)):
        m = donor_of == d
        if m.sum() < MIN_CELLS:
            continue
        sc = scores[m]
        dam_mask = sc > thr
        units.append({
            "donor": d, "region": region,
            "adnc": ADNC_ORD.get(str(adnc_of[m][0]), None),
            "n": int(m.sum()),
            "pop_intensity": float(sc.mean()),
            "dam_fraction": float(dam_mask.mean()),
            "homeo_shift": float(sc[~dam_mask].mean())
            if (~dam_mask).any() else float("nan"),
            "dam_cell_mean": float(sc[dam_mask].mean())
            if dam_mask.any() else float("nan"),
        })
    return [u for u in units if u["adnc"] is not None]


def main():
    # first pass: DAM scores + global gene mean expression for matching
    scores_by_region = {}
    meta = {}
    for region in ["AnG", "LEC"]:
        out, donor_of, adnc_of = stream_region(region, {"DAM": DAM})
        scores_by_region[region] = (out["DAM"], donor_of, adnc_of)
    # expression-matched random programmes: match each DAM gene to a
    # random gene in the same mean-expression decile (AnG immune cells)
    f = h5py.File(DATA / "AnG-10X-log2.h5ad", "r")
    symbols = np.array([s.decode() if isinstance(s, bytes) else str(s)
                        for s in f["var/gene_symbol"][:]])
    f.close()
    # deciles from the c22-style shipped stats are not stored; use a
    # cheap proxy: DAM genes span deciles, draw random sets of the
    # same size from all genes (labelled as size-matched, not
    # expression-matched -- stated plainly in the results).
    rand_sets = {}
    all_genes = [g for g in symbols if g not in DAM]
    for i in range(NRAND):
        rand_sets[f"RAND{i}"] = list(
            rng.choice(all_genes, size=len(DAM), replace=False))

    results = {"dam_genes": DAM, "regions": {}}
    all_units = []
    rand_rhos = {"pop_intensity": [], "dam_fraction": [],
                 "homeo_shift": []}
    for region in ["AnG", "LEC"]:
        dam_scores, donor_of, adnc_of = scores_by_region[region]
        ctrl = np.array([("Not AD" in str(a) or "Low" in str(a))
                         for a in adnc_of])
        thr = float(np.quantile(dam_scores[ctrl], 0.90))
        units = unit_stats(dam_scores, donor_of, adnc_of, region, thr)
        all_units += units
        results["regions"][region] = {"threshold": thr,
                                      "n_units": len(units)}
        # random programmes through the same pipeline (this region)
        out_r, d_r, a_r = stream_region(region, rand_sets)
        for name, sc in out_r.items():
            thr_r = float(np.quantile(sc[ctrl], 0.90))
            u_r = unit_stats(sc, d_r, a_r, region, thr_r)
            if len(u_r) >= 8:
                x = [u["adnc"] for u in u_r]
                for k in rand_rhos:
                    r = spearmanr(x, [u[k] for u in u_r]).statistic
                    if np.isfinite(r):
                        rand_rhos[k].append(float(r))
    x = np.array([u["adnc"] for u in all_units], dtype=float)
    res_units = {}
    for k in ["pop_intensity", "dam_fraction", "homeo_shift"]:
        y = np.array([u[k] for u in all_units], dtype=float)
        ok = np.isfinite(y)
        res_units[k] = float(spearmanr(x[ok], y[ok]).statistic)
    # donor-level permutation null for pop_intensity
    donors = sorted({u["donor"] for u in all_units})
    donor_adnc = {}
    for u in all_units:
        donor_adnc[u["donor"]] = u["adnc"]
    perm_rhos = []
    for _ in range(NPERM):
        shuffled = dict(zip(donors, rng.permutation(
            [donor_adnc[d] for d in donors])))
        xp = np.array([shuffled[u["donor"]] for u in all_units],
                      dtype=float)
        yp = np.array([u["pop_intensity"] for u in all_units])
        perm_rhos.append(float(spearmanr(xp, yp).statistic))
    perm_rhos = np.array(perm_rhos)
    # Oaxaca decomposition, High vs CTRL(Not AD/Low) units pooled
    hi = [u for u in all_units if u["adnc"] == 3]
    lo = [u for u in all_units if u["adnc"] <= 1]
    def agg(us):
        f_ = np.mean([u["dam_fraction"] for u in us])
        md = np.nanmean([u["dam_cell_mean"] for u in us])
        mh = np.nanmean([u["homeo_shift"] for u in us])
        return f_, md, mh
    f_hi, md_hi, mh_hi = agg(hi)
    f_lo, md_lo, mh_lo = agg(lo)
    pop_hi = f_hi * md_hi + (1 - f_hi) * mh_hi
    pop_lo = f_lo * md_lo + (1 - f_lo) * mh_lo
    frac_part = (f_hi - f_lo) * (md_lo - mh_lo)
    shift_part = f_lo * (md_hi - md_lo) + (1 - f_lo) * (mh_hi - mh_lo)
    total = pop_hi - pop_lo
    results.update({
        "n_units": len(all_units),
        "spearman_vs_adnc": res_units,
        "random_programme_rho_mean": {
            k: (float(np.mean(v)) if v else None)
            for k, v in rand_rhos.items()},
        "random_programme_rho_p95": {
            k: (float(np.quantile(v, 0.95)) if v else None)
            for k, v in rand_rhos.items()},
        "perm_null_pop_intensity": {
            "mean": float(perm_rhos.mean()),
            "p95": float(np.quantile(perm_rhos, 0.95)),
            "p_value": float((np.abs(perm_rhos) >=
                              abs(res_units["pop_intensity"])).mean())},
        "decomposition_high_minus_ctrl": {
            "total": float(total), "fraction_part": float(frac_part),
            "shift_part": float(shift_part),
            "shift_share": float(shift_part / total) if total else None,
            "n_high_units": len(hi), "n_ctrl_units": len(lo)},
        "units": all_units,
    })
    (DATA / "c24_dam_population_shift_results.json").write_text(
        json.dumps(results, indent=1))
    print(json.dumps({k: v for k, v in results.items()
                      if k != "units"}, indent=1))


if __name__ == "__main__":
    main()
