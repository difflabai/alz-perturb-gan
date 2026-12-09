"""Cycle 19 sanity (chunked, low-memory): cosine-similarity disease
score (Anwer et al., bioRxiv 2026.11.30.770139) on local SEA-AD LEC,
donor-split design. References from train donors only; held-out
donors scored. Arms: real vs donor-label-shuffled references.
"""
import csv, json, sys
import numpy as np
import anndata as ad
from pathlib import Path
from scipy.stats import spearmanr

rng = np.random.default_rng(0)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from alztest.data import seaad_annotations

labels, cps = {}, {}
with open(DATA / "disease.csv") as fh:
    for row in csv.DictReader(fh):
        labels[row["donor_label"]] = row["Cognitive Status"].strip()
        try: cps[row["donor_label"]] = float(row["CPS_Global"])
        except Exception: pass

a = ad.read_h5ad(DATA / "LEC-10X-log2.h5ad", backed="r")
ann = seaad_annotations("LEC").reindex(a.obs.index)
donors = np.asarray(ann["donor_label"].astype(str))
for d, c in zip(ann["donor_label"], ann["cognition"]):
    if isinstance(c, str): labels[str(d)] = c
uniq = sorted(set(donors) & set(labels))
dem = [d for d in uniq if labels[d] == "Dementia"]
nod = [d for d in uniq if labels[d] == "No dementia"]
print(f"dementia={len(dem)} no-dementia={len(nod)} cells={a.shape}", flush=True)

def split(ds):
    ds = list(ds); rng.shuffle(ds); h = len(ds)//2; return ds[:h], ds[h:]
dem_tr, dem_te = split(dem); nod_tr, nod_te = split(nod)
test_donors = dem_te + nod_te

MAXC = 1000
sel = {}
for d in uniq:
    ii = np.where(donors == d)[0]
    if len(ii) > MAXC: ii = rng.choice(ii, MAXC, replace=False)
    sel[d] = np.sort(ii)

def block_X(ii):
    X = a[ii, :].to_memory().X
    return (np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)).astype(np.float32)

def ref_for(ds_list):
    s, n = None, 0
    for d in ds_list:
        ii = sel[d]
        for i in range(0, len(ii), 500):
            X = block_X(ii[i:i+500])
            s = X.sum(0) if s is None else s + X.sum(0); n += len(X)
    return s / max(n, 1)

ref_dem, ref_nod = ref_for(dem_tr), ref_for(nod_tr)
# shuffled arm: random halves of pooled train donors
pool = dem_tr + nod_tr; rng.shuffle(pool)
sh_dem, sh_nod = ref_for(pool[:len(dem_tr)]), ref_for(pool[len(dem_tr):])

def donor_scores(r1, r0):
    n1, n0 = np.linalg.norm(r1), np.linalg.norm(r0)
    out = {}
    for d in test_donors:
        ii = sel[d]; tot, cnt = 0.0, 0
        for i in range(0, len(ii), 500):
            X = block_X(ii[i:i+500])
            xn = np.linalg.norm(X, axis=1) + 1e-9
            tot += float(((X @ r1)/(xn*n1) - (X @ r0)/(xn*n0)).sum()); cnt += len(X)
        out[d] = tot / cnt
    return out

def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(np.mean([np.mean(p > neg) + 0.5*np.mean(p == neg) for p in pos]))

res = {}
for name, (r1, r0) in {"real": (ref_dem, ref_nod), "shuffled": (sh_dem, sh_nod)}.items():
    sc = donor_scores(r1, r0)
    dm = [sc[d] for d in dem_te]; nd = [sc[d] for d in nod_te]
    both = [(cps[d], sc[d]) for d in test_donors if d in cps]
    res[name] = {"auc_donor": auc(dm, nd), "n_dem": len(dm), "n_nod": len(nd),
                 "spearman_vs_CPS": float(spearmanr([x for x,_ in both],[y for _,y in both]).statistic)}
    print(name, res[name], flush=True)
print(json.dumps(res))
Path(ROOT/"notes"/"c19_cosine_sanity_results.json").write_text(json.dumps(res, indent=2))
