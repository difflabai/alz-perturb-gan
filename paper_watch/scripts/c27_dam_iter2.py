"""Cycle 27 — DAM population-shift audit, iteration 2 (ONE
refinement over cycle 24's iteration 1, as queued there):
CTRL-referenced z-scored programme + expression-matched random
programmes.

Iteration 1 (raw mean log2 scores, size-matched randoms):
pop_intensity rho +0.210 vs ADNC (perm p=0.131, random p95
0.379 — clears neither), dam_fraction +0.337, homeo_shift
+0.088; random programmes themselves averaged rho +0.193, i.e.
raw mean-expression scores track ADNC generically. Iteration 2
prices that confound BEFORE any ordering claim is retested:
  (a) per-cell programme score = mean over programme genes of
      (expr - CTRL mean) / CTRL sd, CTRL = immune cells from
      donors with ADNC Not AD / Low (same CTRL definition as
      iteration 1), stats per region;
  (b) random programmes are expression-MATCHED: each DAM gene
      is replaced by a random gene from the same mean-expression
      decile (deciles over immune-cell mean expression, per
      region), 20 programmes, same pipeline end to end.
Everything else unchanged: donor x region units >=25 Immune
cells, Spearman vs ADNC ordinal, donor-level ADNC permutation
(2,000x), Oaxaca decomposition (on the z scale). No GAN fit
(expression-only audit, c22-c26 pattern); CSR streamed via
h5py in entry-count chunks for the host memory window.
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
rng = np.random.default_rng(27)
ADNC_ORD = {"Not AD": 0, "Low": 1, "Intermediate": 2, "High": 3}


def load_region(region):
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
    return f, symbols, immune, donor_of, adnc_of


def gene_stats(f, immune, ctrl_mask, ngenes):
    """Per-gene mean over all immune cells + mean/sd over CTRL
    immune cells, accumulated in entry-count chunks."""
    data_ds, idx_ds, ptr_ds = f["X/data"], f["X/indices"], f["X/indptr"]
    tot = np.zeros(ngenes); tot_n = 0
    csum = np.zeros(ngenes); csq = np.zeros(ngenes); ccnt = 0
    rows_all = immune
    ctrl_rows = immune[ctrl_mask]
    for rows, is_ctrl in ((rows_all, False), (ctrl_rows, True)):
        for s in range(0, len(rows), 512):
            blk = rows[s:s + 512]
            lo, hi = int(ptr_ds[blk[0]]), int(ptr_ds[blk[-1] + 1])
            for c0 in range(lo, hi, 20_000_000):
                c1 = min(c0 + 20_000_000, hi)
                idx = np.asarray(idx_ds[c0:c1])
                vals = np.asarray(data_ds[c0:c1], dtype=float)
                if is_ctrl:
                    csum += np.bincount(idx, weights=vals,
                                        minlength=ngenes)
                    csq += np.bincount(idx, weights=vals * vals,
                                       minlength=ngenes)
                else:
                    tot += np.bincount(idx, weights=vals,
                                       minlength=ngenes)
        if is_ctrl:
            ccnt = len(rows)
        else:
            tot_n = len(rows)
    gmean = tot / max(tot_n, 1)
    cmean = csum / max(ccnt, 1)
    cvar = np.maximum(csq / max(ccnt, 1) - cmean ** 2, 0.0)
    csd = np.sqrt(cvar)
    csd[csd == 0] = np.nan
    return gmean, cmean, csd


def cell_scores(f, immune, col_sets_z):
    """Per-cell z-scored programme scores. col_sets_z: dict
    name -> (cols array, zmean array, zsd array). Score for a
    cell = mean over programme genes of (expr - zmean)/zsd,
    genes absent from a cell contribute (0 - zmean)/zsd (the
    log2 matrix is sparse with implicit zeros — same convention
    as iteration 1's raw mean over genes)."""
    data_ds, idx_ds, ptr_ds = f["X/data"], f["X/indices"], f["X/indptr"]
    names = list(col_sets_z)
    # base score from implicit zeros
    base = {}
    for name in names:
        cols, zm, zs = col_sets_z[name]
        ok = np.isfinite(zs)
        base[name] = float(np.sum((-zm[ok]) / zs[ok]) / max(ok.sum(), 1))
    sums = {name: np.full(len(immune), base[name]) for name in names}
    col_to = {}
    for name in names:
        cols, zm, zs = col_sets_z[name]
        for j, c in enumerate(cols):
            if np.isfinite(zs[j]):
                col_to.setdefault(int(c), []).append((name, float(zm[j]), float(zs[j])))
    all_cols = sorted(col_to)
    for j, r in enumerate(immune):
        lo, hi = int(ptr_ds[r]), int(ptr_ds[r + 1])
        if hi <= lo:
            continue
        idx = np.asarray(idx_ds[lo:hi]); vals = np.asarray(data_ds[lo:hi], dtype=float)
        keep = np.isin(idx, all_cols)
        if not keep.any():
            continue
        for k in np.where(keep)[0]:
            c = int(idx[k]); v = float(vals[k])
            for name, zm_, zs_ in col_to.get(c, []):
                # replace the implicit-zero contribution
                sums[name][j] += (v / zs_) / len(col_sets_z[name][0])
    return sums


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


def run_region(region, out):
    f, symbols, immune, donor_of, adnc_of = load_region(region)
    ctrl_mask = np.array([("Not AD" in str(a) or str(a) == "Low")
                          for a in adnc_of])
    gmean, cmean, csd = gene_stats(f, immune, ctrl_mask, len(symbols))
    qs = np.quantile(gmean[gmean > 0], np.linspace(0, 1, 11))
    def decile(v):
        return int(np.clip(np.searchsorted(qs, v) - 1, 0, 9))
    col_of_sym = {}
    for i, s in enumerate(symbols):
        col_of_sym.setdefault(str(s), i)
    dam_cols = np.array([col_of_sym[g] for g in DAM if g in col_of_sym])
    # expression-matched random programmes
    rand_sets = {}
    for i in range(NRAND):
        picks = []
        for c in dam_cols:
            pool = np.where((np.array([decile(v) for v in gmean]) == decile(gmean[c]))
                            & (gmean > 0))[0]
            pool = [int(p) for p in pool if str(symbols[p]) not in DAM]
            picks.append(int(rng.choice(pool)))
        rand_sets[f"RAND{i}"] = np.array(picks)
    sets = {"DAM": dam_cols}
    sets.update(rand_sets)
    col_sets_z = {}
    for name, cols in sets.items():
        col_sets_z[name] = (cols, cmean[cols], csd[cols])
    scores = cell_scores(f, immune, col_sets_z)
    f.close()
    ctrl_scores = scores["DAM"][ctrl_mask]
    thr = float(np.quantile(ctrl_scores, 0.90))
    units = unit_stats(scores["DAM"], donor_of, adnc_of, region, thr)
    rand_rhos = {"pop_intensity": [], "dam_fraction": [], "homeo_shift": []}
    for name in rand_sets:
        sc = scores[name]
        thr_r = float(np.quantile(sc[ctrl_mask], 0.90))
        u_r = unit_stats(sc, donor_of, adnc_of, region, thr_r)
        if len(u_r) >= 8:
            x = [u["adnc"] for u in u_r]
            for k in rand_rhos:
                r = spearmanr(x, [u[k] for u in u_r]).statistic
                if np.isfinite(r):
                    rand_rhos[k].append(float(r))
    out["regions"][region] = {"threshold_z": thr, "n_units": len(units),
                              "units": units,
                              "rand_rhos": rand_rhos}
    print(f"[{region}] units={len(units)} thr_z={thr:.3f}", flush=True)
    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    p = DATA / "c27_dam_iter2_results.json"
    out = {"iteration": 2, "dam_genes": DAM, "regions": {}}
    if p.exists():
        out = json.loads(p.read_text())
    for region in ["AnG", "LEC"]:
        if only in (None, region):
            out = run_region(region, out)
            p.write_text(json.dumps(out, indent=1))
            print(f"[{region}] written", flush=True)
    # pooled summary when both regions present
    if all(r in out["regions"] for r in ("AnG", "LEC")):
        all_units = []
        rand_rhos = {"pop_intensity": [], "dam_fraction": [], "homeo_shift": []}
        for region in ("AnG", "LEC"):
            all_units += out["regions"][region]["units"]
            for k in rand_rhos:
                rand_rhos[k] += out["regions"][region]["rand_rhos"][k]
        x = np.array([u["adnc"] for u in all_units], dtype=float)
        res = {}
        for k in rand_rhos:
            y = np.array([u[k] for u in all_units], dtype=float)
            ok = np.isfinite(y)
            res[k] = float(spearmanr(x[ok], y[ok]).statistic)
        donors = sorted({u["donor"] for u in all_units})
        donor_adnc = {u["donor"]: u["adnc"] for u in all_units}
        perm = []
        yp = np.array([u["pop_intensity"] for u in all_units])
        for _ in range(NPERM):
            sh = dict(zip(donors, rng.permutation([donor_adnc[d] for d in donors])))
            xp = np.array([sh[u["donor"]] for u in all_units], dtype=float)
            perm.append(float(spearmanr(xp, yp).statistic))
        perm = np.array(perm)
        hi = [u for u in all_units if u["adnc"] == 3]
        lo = [u for u in all_units if u["adnc"] <= 1]
        def agg(us):
            fr = np.mean([u["dam_fraction"] for u in us])
            md = np.nanmean([u["dam_cell_mean"] for u in us])
            mh = np.nanmean([u["homeo_shift"] for u in us])
            return fr, md, mh
        f_hi, md_hi, mh_hi = agg(hi); f_lo, md_lo, mh_lo = agg(lo)
        pop_hi = f_hi * md_hi + (1 - f_hi) * mh_hi
        pop_lo = f_lo * md_lo + (1 - f_lo) * mh_lo
        frac_part = (f_hi - f_lo) * (md_lo - mh_lo)
        shift_part = f_lo * (md_hi - md_lo) + (1 - f_lo) * (mh_hi - mh_lo)
        total = pop_hi - pop_lo
        out.update({
            "n_units": len(all_units),
            "spearman_vs_adnc": res,
            "random_programme_rho_mean": {k: float(np.mean(v)) if v else None for k, v in rand_rhos.items()},
            "random_programme_rho_p95": {k: float(np.quantile(np.abs(v), 0.95)) if v else None for k, v in rand_rhos.items()},
            "perm_null_pop_intensity": {
                "mean": float(perm.mean()),
                "p95_abs": float(np.quantile(np.abs(perm), 0.95)),
                "p_value": float((np.abs(perm) >= abs(res["pop_intensity"])).mean())},
            "decomposition_high_minus_ctrl": {
                "total": float(total), "fraction_part": float(frac_part),
                "shift_part": float(shift_part),
                "shift_share": float(shift_part / total) if total else None,
                "n_high_units": len(hi), "n_ctrl_units": len(lo)},
        })
        p.write_text(json.dumps(out, indent=1))
        print(json.dumps({k: v for k, v in out.items() if k != "regions"}, indent=1))


if __name__ == "__main__":
    main()
