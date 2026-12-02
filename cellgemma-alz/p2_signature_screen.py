import numpy as np, anndata as ad, json, sys
from scipy import sparse
sys.path.insert(0,"/home/hatch/workspace/alz-perturb-gan")
BASE="/home/hatch/workspace/cellgemma-alz"
def onehot_bulks(X, labels):
    cats=sorted(set(labels)); pos={c:i for i,c in enumerate(cats)}
    idx=np.array([pos[l] for l in labels])
    OH=sparse.csr_matrix((np.ones(len(idx)),(np.arange(len(idx)),idx)),shape=(len(idx),len(cats)))
    B=(OH.T @ X)
    B=B.toarray() if sparse.issparse(B) else np.asarray(B)
    return cats, B, np.bincount(idx)
def lognorm(B, counts):
    return np.log1p(B/np.maximum(B.sum(1,keepdims=True),1)*1e4)
def cos(a,b):
    d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/d) if d>0 else 0.0

# ---- P2-1a: HypoAD microglia signature (donor-level) ----
h=ad.read_h5ad("/home/hatch/workspace/alz-perturb-gan/data/hypoad_microglia.h5ad", backed='r')
genes_h=list(h.var_names.astype(str))
Xc=h.layers["counts"] if "counts" in h.layers else h.X
donor=np.asarray(h.obs["donor_id"].astype(str)); cond=np.asarray(h.obs["condition"].astype(str))
cats,B,cnt=onehot_bulks(Xc, donor)
LB=lognorm(B,cnt)
donor_cond={}
for d in cats: donor_cond[d]=cond[donor==d][0]
ad_d=[i for i,d in enumerate(cats) if donor_cond[d]=="AD"]
ct_d=[i for i,d in enumerate(cats) if donor_cond[d]=="CTL"]
sig_micro_hypo = LB[ad_d].mean(0)-LB[ct_d].mean(0)
print("HypoAD microglia signature: AD donors",len(ad_d),"CTL donors",len(ct_d), "sig norm",round(float(np.linalg.norm(sig_micro_hypo)),3), flush=True)

# ---- P2-1b: SEA-AD signatures (AnG, log2 space, donor-level) ----
from alztest.data import load_seaad_obs, seaad_annotations
import pandas as pd
obs=load_seaad_obs("AnG"); ann=seaad_annotations("AnG")
print("SEAAD obs cols:", list(obs.columns)[:12], "| ann cols:", list(ann.columns)[:12] if hasattr(ann,'columns') else type(ann), flush=True)
np.savez_compressed(f"{BASE}/run/p2_signatures_partial.npz", genes_hypo=genes_h, sig_micro_hypo=sig_micro_hypo)
print("saved partial (hypo)", flush=True)
