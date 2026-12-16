"""Cycle 22 conversion (top find): Besta adpitfalls shared-donor
audit applied to this watch's own LysoDAM split readout.

Source: Besta, Research Square 2026-12-15, doi
10.21203/rs.3.rs-12111718/v1 (preprint). Abstract read in full
2026-12-16 via OpenAlex. Claim audited here: in multiregion
atlases the same donors recur across regions, so treating
region slopes / donor x region units as independent inflates
false positives (15-16% at nominal 5% in their SEA-AD
reanalysis; their fix is a crossed donor effect).

Our exposure: the cycle-12 LysoDAM split readout pools
donor x region units (AnG + LEC; n=39 AD units) and its
shipped null (delta_perm_p95 ~0.059-0.064) permutes at the
UNIT level. This script recomputes the per-unit couplings by
h5py CSR streaming (no fit, no anndata load; the c20 pattern)
and re-prices the AD-minus-CTRL coupling Delta under two
nulls:
  (a) unit-level permutation (as shipped), and
  (b) donor-clustered permutation (diagnosis labels permuted
      at the DONOR level; a donor's regions move together).
It also reports the within-donor cross-region correlation of
coupling (the dependence the clustered null prices in) and
runs the same pair of nulls on the GPNMB-only coupling arm.

Coupling definition is the shipped one (tests/
test_seaad_lysodam_coupling_readout.py): per-gene z-score vs
CTRL cells, module score = mean over genes, coupling =
Pearson r across a donor-region's cells (>=25 cells) between
the lyso score and the DAM (or GPNMB-only) score.
Groups: AD = ADNC High; CTRL = Not AD / Low (as shipped).
"""
import json, sys
import numpy as np
import h5py
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from alztest.data import seaad_annotations

LYSO = ["LAMP1", "LAMP2", "CTSD", "CTSB", "CTSS", "NPC1", "NPC2",
        "LIPA", "GBA", "PSAP", "ATP6V1H"]
DAM = ["APOE", "TREM2", "TYROBP", "LPL", "CST7", "SPP1", "ITGAX",
       "CLEC7A", "AXL", "CD9", "GPNMB"]
MIN_CELLS = 25
NPERM = 2000
rng = np.random.default_rng(22)


def region_units(region):
    ann = seaad_annotations(region)
    f = h5py.File(DATA / f"{region}-10X-log2.h5ad", "r")
    symbols = np.array([s.decode() if isinstance(s, bytes) else str(s)
                        for s in f["var/gene_symbol"][:]])
    cell_labels = np.array([s.decode() if isinstance(s, bytes) else str(s)
                            for s in f["obs/cell_label"][:]])
    ann = ann.reindex(cell_labels)
    immune = np.where(
        (ann["subclass"].astype(str) == "Immune").values)[0]
    donor_of = np.asarray(ann["donor_label"].astype(str))
    adnc_of = np.asarray(ann["adnc"].astype(str))
    grp_of = np.array([
        "AD" if "High" in str(x)
        else "CTRL" if ("Not AD" in str(x) or "Low" in str(x))
        else "OTHER" for x in adnc_of], dtype=object)
    gene_col = {}
    for g in LYSO + DAM:
        hits = np.where(symbols == g)[0]
        if len(hits):
            gene_col[g] = int(hits[0])
    col_gene = {c: g for g, c in gene_col.items()}
    data_ds, idx_ds, ptr_ds = f["X/data"], f["X/indices"], f["X/indptr"]

    def stream(collect):
        # collect(row_idx, {gene: value}) per immune cell
        B = 512
        for s in range(0, len(immune), B):
            rows = immune[s:s + B]
            lo = int(ptr_ds[rows[0]]); hi = int(ptr_ds[rows[-1] + 1])
            dat = data_ds[lo:hi]; ind = idx_ds[lo:hi]
            ptr = ptr_ds[rows[0]:rows[-1] + 2] - lo
            for j, r in enumerate(rows):
                vals = {}
                for c, v in zip(ind[ptr[j]:ptr[j + 1]].tolist(),
                                dat[ptr[j]:ptr[j + 1]].tolist()):
                    g = col_gene.get(c)
                    if g:
                        vals[g] = v
                collect(int(r), vals)

    # pass 1: CTRL per-gene mean/sd over immune cells
    genes = LYSO + DAM
    cnt = {g: 0 for g in genes}; s1 = {g: 0.0 for g in genes}
    s2 = {g: 0.0 for g in genes}
    def p1(r, vals):
        if grp_of[r] != "CTRL":
            return
        for g in genes:
            v = vals.get(g, 0.0)
            cnt[g] += 1; s1[g] += v; s2[g] += v * v
    stream(p1)
    mu, sd = {}, {}
    for g in genes:
        m = s1[g] / max(cnt[g], 1)
        var = s2[g] / max(cnt[g], 1) - m * m
        mu[g] = m; sd[g] = float(np.sqrt(max(var, 0.0))) + 1e-9
    # pass 2: per donor x region Pearson accumulators
    acc = {}
    def p2(r, vals):
        if grp_of[r] == "OTHER":
            return
        d = donor_of[r]
        a = acc.setdefault(d, [0, 0.0, 0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0])
        lz = np.mean([(vals.get(g, 0.0) - mu[g]) / sd[g] for g in LYSO])
        dz = np.mean([(vals.get(g, 0.0) - mu[g]) / sd[g] for g in DAM])
        gz = (vals.get("GPNMB", 0.0) - mu["GPNMB"]) / sd["GPNMB"]
        a[0] += 1; a[1] += lz; a[2] += dz; a[3] += lz * lz
        a[4] += dz * dz; a[5] += lz * dz
        a[6] += gz; a[7] += gz * gz; a[8] += lz * gz
    stream(p2)
    f.close()
    out = []
    for d, a in sorted(acc.items()):
        n = a[0]
        if n < MIN_CELLS:
            continue
        def pearson(sx, sy, sxx, syy, sxy):
            cov = sxy - sx * sy / n
            vx = sxx - sx * sx / n; vy = syy - sy * sy / n
            return float(cov / np.sqrt(max(vx * vy, 1e-18)))
        grp = grp_of[donor_of == d][0]
        out.append(dict(region=region, donor=d, group=str(grp), n=int(n),
                        coup_dam=pearson(a[1], a[2], a[3], a[4], a[5]),
                        coup_gpnmb=pearson(a[1], a[6], a[3], a[7], a[8])))
    return out


def delta_nulls(units, key):
    donors = sorted({u["donor"] for u in units})
    dgrp = {}
    for u in units:
        dgrp[u["donor"]] = u["group"]
    y = np.array([u[key] for u in units])
    g = np.array([u["group"] for u in units])
    du = np.array([u["donor"] for u in units])
    obs = float(y[g == "AD"].mean() - y[g == "CTRL"].mean())
    # (a) unit-level permutation
    cnt = 0; p95 = []
    for _ in range(NPERM):
        p = rng.permutation(g)
        d = float(y[p == "AD"].mean() - y[p == "CTRL"].mean())
        p95.append(d)
        cnt += int(abs(d) >= abs(obs))
    unit = dict(p95=float(np.percentile(np.abs(p95), 95)),
                p_two=float(cnt / NPERM))
    # (b) donor-clustered permutation
    dlabels = np.array([dgrp[d] for d in donors])
    cnt = 0; p95 = []
    for _ in range(NPERM):
        p = rng.permutation(dlabels)
        pmap = dict(zip(donors, p))
        pg = np.array([pmap[d] for d in du])
        d = float(y[pg == "AD"].mean() - y[pg == "CTRL"].mean())
        p95.append(d)
        cnt += int(abs(d) >= abs(obs))
    clus = dict(p95=float(np.percentile(np.abs(p95), 95)),
                p_two=float(cnt / NPERM))
    return obs, unit, clus


def main():
    units = []
    for region in ("AnG", "LEC"):
        u = region_units(region)
        print(f"{region}: {len(u)} donor units", flush=True)
        units += u
    res = dict(n_units=len(units),
               n_donors=len({u["donor"] for u in units}),
               n_ad_units=sum(u["group"] == "AD" for u in units),
               n_ctrl_units=sum(u["group"] == "CTRL" for u in units))
    # within-donor cross-region coupling correlation (dependence)
    by_donor = {}
    for u in units:
        by_donor.setdefault(u["donor"], {})[u["region"]] = u["coup_dam"]
    pairs = [(v["AnG"], v["LEC"]) for v in by_donor.values()
             if "AnG" in v and "LEC" in v]
    if len(pairs) >= 5:
        pa = np.array(pairs)
        res["cross_region_coupling_r"] = float(
            np.corrcoef(pa[:, 0], pa[:, 1])[0, 1])
        res["n_donors_both_regions"] = len(pairs)
    for key in ("coup_dam", "coup_gpnmb"):
        obs, unit, clus = delta_nulls(units, key)
        res[key] = dict(delta=obs, unit_null=unit, clustered_null=clus)
    (DATA / "c22_besta_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)
    print("C22 BESTA AUDIT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
