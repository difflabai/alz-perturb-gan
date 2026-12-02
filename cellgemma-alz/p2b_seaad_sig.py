import numpy as np, anndata as ad, sys
sys.path.insert(0,"/home/hatch/workspace/alz-perturb-gan")
from alztest.data import load_seaad_obs, seaad_annotations
BASE="/home/hatch/workspace/cellgemma-alz"
a=load_seaad_obs("AnG"); ann=seaad_annotations("AnG")
labels=np.asarray(a.obs_names.astype(str))
ann=ann.reindex(labels)
keep=np.isin(ann["subclass"].astype(str), ["Astrocyte","Immune"]) & np.isin(ann["adnc"].astype(str), ["High","Not AD"])
print("kept cells:", int(keep.sum()), "of", len(labels), flush=True)
sub=a[keep].to_memory()
ann_k=ann[keep]
grp=(ann_k["donor_label"].astype(str)+"|"+ann_k["subclass"].astype(str)).to_numpy()
from scipy import sparse
cats=sorted(set(grp)); pos={c:i for i,c in enumerate(cats)}
idx=np.array([pos[g] for g in grp])
OH=sparse.csr_matrix((np.ones(len(idx)),(np.arange(len(idx)),idx)),shape=(len(idx),len(cats)))
X=sub.X; X=X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)
B=np.asarray((OH.T @ X).todense()); cnt=np.bincount(idx)
MB=B/np.maximum(cnt,1)[:,None]
donor_adnc={d:ann_k[ann_k["donor_label"]==d]["adnc"].iloc[0] for d in ann_k["donor_label"].unique()}
out={}
for sc in ["Astrocyte","Immune"]:
    cols=[i for i,c in enumerate(cats) if c.endswith("|"+sc)]
    hi=[i for i in cols if donor_adnc[cats[i].split("|")[0]]=="High"]
    lo=[i for i in cols if donor_adnc[cats[i].split("|")[0]]=="Not AD"]
    out["sig_seaad_"+sc]=MB[hi].mean(0)-MB[lo].mean(0)
    print(sc, "High donors", len(hi), "NotAD donors", len(lo), "sig norm", round(float(np.linalg.norm(out["sig_seaad_"+sc])),3), flush=True)
np.savez_compressed(f"{BASE}/run/p2_seaad_signatures.npz", genes=np.asarray(a.var_names.astype(str)), **out)
print("saved", flush=True)
