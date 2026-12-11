"""Cycle 20 sanity (h5py CSR streaming, low-memory): Pereda Serras
et al. glial-state split (bioRxiv 2026-12-07, doi
10.64898/2026.12.07.772054) replicated in outline on local SEA-AD
LEC Immune (microglia/PVM) cells.

Paper's claim (abstract read via OpenAlex 2026-12-11; bioRxiv full
text was Cloudflare-blocked this cycle, so the paper's own state
gene lists were NOT available): sex tracks glial STATE ABUNDANCE
(a complement-high, homeostatic-retaining microglial state is more
abundant in females at every AD stage; a lipid-processing DAM-like
state also expands with AD), while APOE4 tracks NO abundance change
but shifts inflammatory/interferon PROGRAMS within states.

Proxy programs (canonical markers, labeled proxies, not the
paper's lists):
  lipid/DAM:      APOE LPL SPP1 TREM2 TYROBP CST7
  complement-high homeostatic: C1QA C1QB C1QC P2RY12 CX3CR1 TMEM119
  interferon:     IFIT3 IFIT1 ISG15 USP18 IRF7 OAS1
Per-cell program score = mean log2 expression over the program's
genes (absent genes count 0, as in the stored log2 matrix).
Per-donor: complement share = fraction of Immune cells whose
complement score exceeds their lipid score; mean lipid and mean
interferon scores. Donor is the unit throughout.
  H1 complement share higher in female donors (Mann-Whitney +
      donor-sex-label permutation null, 2000 draws)
  H2 complement share and lipid score rise with ADNC (Spearman vs
      ordinal Not AD/Low/Intermediate/High)
  H3 APOE4 dose (0/1/2) does NOT track complement share but DOES
      track interferon score (Spearman each)
"""
import csv, json, sys
import numpy as np
import h5py
from pathlib import Path
from scipy.stats import spearmanr, mannwhitneyu

rng = np.random.default_rng(0)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from alztest.data import seaad_annotations

sex, apoe = {}, {}
with open(DATA / "donor.csv") as fh:
    for row in csv.DictReader(fh):
        sex[row["donor_label"]] = row["donor_sex"]
with open(DATA / "disease.csv") as fh:
    for row in csv.DictReader(fh):
        g = (row.get("APOE Genotype") or "").replace(" ", "")
        dose = {"2/2": 0, "2/3": 0, "3/3": 0,
                "2/4": 1, "3/4": 1, "4/4": 2}.get(g)
        if dose is not None:
            apoe[row["donor_label"]] = dose

ann = seaad_annotations("LEC")
f = h5py.File(DATA / "LEC-10X-log2.h5ad", "r")
symbols = np.array([s.decode() if isinstance(s, bytes) else str(s)
                    for s in f["var/gene_symbol"][:]])
cell_labels = np.array([s.decode() if isinstance(s, bytes) else str(s)
                        for s in f["obs/cell_label"][:]])
ann = ann.reindex(cell_labels)
immune_rows = np.where(
    (ann["subclass"].astype(str) == "Immune").values)[0]
donor_of = np.asarray(ann["donor_label"].astype(str))
adnc_map = {"Not AD": 0, "Low": 1, "Intermediate": 2, "High": 3}
adnc_of = np.array([adnc_map.get(str(x), -1)
                    for x in np.asarray(ann["adnc"].astype(str))])

PROGS = {
    "lipid": ["APOE", "LPL", "SPP1", "TREM2", "TYROBP", "CST7"],
    "compl": ["C1QA", "C1QB", "C1QC", "P2RY12", "CX3CR1", "TMEM119"],
    "ifn":   ["IFIT3", "IFIT1", "ISG15", "USP18", "IRF7", "OAS1"],
}
gene_prog = {}
for name, genes in PROGS.items():
    got = 0
    for g in genes:
        hits = np.where(symbols == g)[0]
        if len(hits):
            gene_prog[int(hits[0])] = name
            got += 1
    print(f"{name}: {got}/{len(genes)} genes present", flush=True)
print(f"immune cells={len(immune_rows)}", flush=True)

data_ds, idx_ds, ptr_ds = f["X/data"], f["X/indices"], f["X/indptr"]
sums = {}
B = 512
for s in range(0, len(immune_rows), B):
    rows = immune_rows[s:s + B]
    lo, hi = int(ptr_ds[rows[0]]), int(ptr_ds[rows[-1] + 1])
    dat = data_ds[lo:hi]
    ind = idx_ds[lo:hi]
    ptr = ptr_ds[rows[0]:rows[-1] + 2] - lo
    for j, r in enumerate(rows):
        seg_i = ind[ptr[j]:ptr[j + 1]]
        seg_d = dat[ptr[j]:ptr[j + 1]]
        sc = {"lipid": 0.0, "compl": 0.0, "ifn": 0.0}
        for c, v in zip(seg_i.tolist(), seg_d.tolist()):
            p = gene_prog.get(c)
            if p:
                sc[p] += v
        for p in sc:
            sc[p] /= len(PROGS[p])
        d = donor_of[r]
        rec = sums.setdefault(d, [0, 0.0, 0.0, 0])
        rec[0] += 1
        rec[1] += sc["lipid"]
        rec[2] += sc["ifn"]
        rec[3] += int(sc["compl"] > sc["lipid"])
    if s % (B * 10) == 0:
        print(f"  rows {s}/{len(immune_rows)}", flush=True)

rows_out = []
for d, (n, lip, ifn, wins) in sorted(sums.items()):
    if n < 25 or d not in sex or d not in apoe:
        continue
    vals = adnc_of[donor_of == d]
    vals = vals[vals >= 0]
    if len(vals) == 0:
        continue
    rows_out.append(dict(donor=d, n=int(n), sex=sex[d], apoe4=apoe[d],
                         adnc=int(np.bincount(vals).argmax()),
                         lipid=lip / n, compl_share=wins / n,
                         ifn=ifn / n))
print(f"donors analysed={len(rows_out)}", flush=True)

share = np.array([r["compl_share"] for r in rows_out])
fem = np.array([r["sex"] == "Female" for r in rows_out])
adn = np.array([r["adnc"] for r in rows_out], float)
ap4 = np.array([r["apoe4"] for r in rows_out], float)
lip = np.array([r["lipid"] for r in rows_out])
ifn = np.array([r["ifn"] for r in rows_out])

mw = mannwhitneyu(share[fem], share[~fem], alternative="greater")
obs = float(share[fem].mean() - share[~fem].mean())
cnt = 0
for _ in range(2000):
    p = rng.permutation(fem)
    if share[p].mean() - share[~p].mean() >= obs:
        cnt += 1
out = {
    "n_donors": len(rows_out),
    "n_female": int(fem.sum()), "n_male": int((~fem).sum()),
    "H1_compl_share_female_minus_male": obs,
    "H1_mannwhitney_p_greater": float(mw.pvalue),
    "H1_permutation_p": (cnt + 1) / 2001,
    "H2_spearman_share_vs_adnc": float(spearmanr(share, adn).statistic),
    "H2_spearman_lipid_vs_adnc": float(spearmanr(lip, adn).statistic),
    "H3_spearman_apoe4_vs_share": float(spearmanr(ap4, share).statistic),
    "H3_spearman_apoe4_vs_ifn": float(spearmanr(ap4, ifn).statistic),
}
print(json.dumps(out, indent=1), flush=True)
(ROOT / "notes" / "c20_pereda_results.json").write_text(
    json.dumps({"summary": out, "donors": rows_out}, indent=1))
