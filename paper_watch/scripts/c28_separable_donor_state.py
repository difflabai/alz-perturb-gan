"""Cycle 28 — separable donor-state audit on local SEA-AD.

Source: "The Separable Organization of Molecular Variation in
the Brain", bioRxiv 10.64898/2026.12.17.774981 (preprint,
posted 2026-12-28; abstract read in full 2026-12-30). Their
claim: across six major cell types and two modalities (RNA +
ATAC), in 352 healthy donors and the 84-donor SEA-AD
multiregion cohort, any molecular profile of a donor is
predictable from any other profile of the SAME donor through
linear mappings shared across all donors — a separable model
(one donor-specific molecular state x invariant cell-type /
modality mappings) capturing 72% of total reproducible
molecular variance, with AD/aging differences carried by the
donor state.

Our audit (no fit; c22-c27 pattern, RNA only, one cohort):
local SEA-AD AnG + LEC. For each region: donor x subclass
pseudobulk (mean log2) over a 500-gene panel (top by mean
expression in a 1-in-8 row subsample of the region file).
Center each (subclass, gene) over donors -> donor deviation
profiles. The separable prediction, in its weakest testable
form: a donor's deviation profile in one subclass should
resemble that same donor's deviation profile in OTHER
subclasses far more than a different donor's (shared state
seen through different mappings is still donor-specific
signal; the mappings being linear and shared means the
cross-subclass donor matching should survive at profile
level). Statistic: mean over donors and subclass pairs of
Pearson r(deviation[d, s], deviation[d, s']) ("coherence"),
against a donor-label permutation null (donor identities
shuffled within one side of each pair, 200x). Secondary: the
donor-mean deviation vector's PC1 across donors vs CPS —
does the shared-state axis track pathology at all here?

Limits, stated up front: one cohort, RNA only, subclass
(not their six major types) resolution, panel genes only;
donor coherence can also be manufactured by donor-level
technical structure (the cycle-4 DREAM lesson) — a positive
here is consistency with separability, not proof of it.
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

PANEL = 500
MIN_CELLS = 25
MIN_SUBCLASSES = 6
NPERM = 200
rng = np.random.default_rng(28)


def build_pseudobulk(region):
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
    n = len(sub_all)
    # pass 1: gene means on a 1-in-8 row subsample
    gsums = np.zeros(len(symbols)); gcount = 0
    rows = np.arange(0, n, 8)
    for s in range(0, len(rows), 4096):
        blk = rows[s:s + 4096]
        lo, hi = int(ptr_ds[blk[0]]), int(ptr_ds[blk[-1] + 1])
        idx = np.asarray(idx_ds[lo:hi]); v = np.asarray(data_ds[lo:hi], dtype=float)
        gsums += np.bincount(idx, weights=v, minlength=len(symbols))
        gcount += len(blk)
    gmean = gsums / max(gcount, 1)
    panel_cols = np.sort(np.argsort(-gmean)[:PANEL])
    # pass 2: (donor, subclass) sums over panel genes, entry-chunked
    subs = sorted(set(sub_all.tolist()))
    donors = sorted(set(donor_all.tolist()))
    s_id = {s: i for i, s in enumerate(subs)}
    d_id = {d: i for i, d in enumerate(donors)}
    cell_key = np.array([d_id[d] * len(subs) + s_id[s]
                         for d, s in zip(donor_all, sub_all)])
    sums = np.zeros((len(donors) * len(subs), PANEL))
    counts = np.zeros(len(donors) * len(subs))
    for r0 in range(0, n, 8192):
        r1 = min(r0 + 8192, n)
        lo, hi = int(ptr_ds[r0]), int(ptr_ds[r1])
        counts += np.bincount(cell_key[r0:r1],
                              minlength=len(donors) * len(subs))
        idx = np.asarray(idx_ds[lo:hi]); v = np.asarray(data_ds[lo:hi], dtype=float)
        row_of = np.repeat(np.arange(r0, r1), np.diff(ptr_ds[r0:r1 + 1].astype(np.int64)))
        keep = np.isin(idx, panel_cols)
        if keep.any():
            k_idx = idx[keep]; k_v = v[keep]; k_row = row_of[keep]
            pos = np.searchsorted(panel_cols, k_idx)
            key = cell_key[k_row] * PANEL + pos
            sums_flat = sums.ravel()
            np.add.at(sums_flat, key, k_v)
            sums = sums_flat.reshape(sums.shape)
    f.close()
    sums = sums.reshape(len(donors), len(subs), PANEL)
    counts = counts.reshape(len(donors), len(subs))
    with np.errstate(invalid="ignore", divide="ignore"):
        pb = np.where(counts[..., None] >= MIN_CELLS,
                      sums / np.maximum(counts[..., None], 1), np.nan)
    return donors, subs, pb, counts


def run_region(region):
    donors, subs, pb, counts = build_pseudobulk(region)
    ok_sub = [j for j in range(len(subs))
              if np.sum(counts[:, j] >= MIN_CELLS) >= 30]
    ok_donor = [i for i in range(len(donors))
                if np.sum(counts[i, ok_sub] >= MIN_CELLS) >= MIN_SUBCLASSES]
    pb = pb[np.ix_(ok_donor, ok_sub, np.arange(PANEL))]
    counts = counts[np.ix_(ok_donor, ok_sub)]
    donors = [donors[i] for i in ok_donor]
    subs = [subs[j] for j in ok_sub]
    nd, ns = len(donors), len(subs)
    # deviation profiles: center each (subclass, gene) over donors
    dev = pb - np.nanmean(pb, axis=0, keepdims=True)
    def coherence(dev_mat, perm=None):
        vals = []
        for a in range(ns):
            for b in range(a + 1, ns):
                for d in range(nd):
                    dd = d if perm is None else perm[d]
                    x, y = dev_mat[d, a], dev_mat[dd, b]
                    m = np.isfinite(x) & np.isfinite(y)
                    if m.sum() >= 50 and np.std(x[m]) > 0 and np.std(y[m]) > 0:
                        vals.append(np.corrcoef(x[m], y[m])[0, 1])
        return float(np.mean(vals)) if vals else None
    coh = coherence(dev)
    null = []
    for _ in range(NPERM):
        null.append(coherence(dev, perm=rng.permutation(nd)))
    null = [x for x in null if x is not None]
    # secondary: donor-mean deviation PC1 vs CPS
    dmean = np.nanmean(dev, axis=1)
    dmean = np.where(np.isfinite(dmean), dmean, 0.0)
    dc = dmean - dmean.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(dc, full_matrices=False)
    pc1 = dc @ vt[0]
    dis = pd.read_csv(DATA / "disease.csv", usecols=["donor_label", "CPS_Global"])
    cps_of = dict(zip(dis["donor_label"].astype(str), dis["CPS_Global"]))
    cps = np.array([cps_of.get(d, np.nan) for d in donors], dtype=float)
    ok = np.isfinite(cps)
    rho_pc1 = float(spearmanr(pc1[ok], cps[ok]).statistic) if ok.sum() >= 10 else None
    if rho_pc1 is not None and rho_pc1 < 0:
        rho_pc1 = -rho_pc1  # PC sign is arbitrary; report magnitude w/ note
    out = {"region": region, "n_donors": nd, "n_subclasses": ns,
           "subclasses": subs, "panel_genes": PANEL,
           "coherence": coh,
           "null_mean": float(np.mean(null)) if null else None,
           "null_p95": float(np.quantile(null, 0.95)) if null else None,
           "null_n": len(null),
           "pc1_cps_rho_abs": rho_pc1, "pc1_var_share": None}
    sv = np.linalg.svd(dc, compute_uv=False)
    out["pc1_var_share"] = float(sv[0] ** 2 / np.sum(sv ** 2))
    print(f"[{region}]", json.dumps({k: out[k] for k in
          ("n_donors", "n_subclasses", "coherence", "null_mean",
           "null_p95", "pc1_cps_rho_abs", "pc1_var_share")}), flush=True)
    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    p = DATA / "c28_separable_donor_state_results.json"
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
