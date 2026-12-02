import numpy as np, anndata as ad, sys
from scipy import sparse
sys.path.insert(0,"/home/hatch/workspace/alz-perturb-gan")
from alztest.data import load_seaad_obs, seaad_annotations
BASE="/home/hatch/workspace/cellgemma-alz"
def cos(a,b):
    d=np.linalg.norm(a)*np.linalg.norm(b); return float(a@b/d) if d>0 else 0.0
rng=np.random.default_rng(1)
a=load_seaad_obs("AnG"); ann=seaad_annotations("AnG")
ann=ann.reindex(np.asarray(a.obs_names.astype(str)))
keep=(ann["subclass"].astype(str)=="Astrocyte") & np.isin(ann["adnc"].astype(str), ["High","Not AD"])
sub=a[keep.values].to_memory(); ann_k=ann[keep.values]
donors=np.asarray(ann_k["donor_label"].astype(str))
cats=sorted(set(donors)); pos={c:i for i,c in enumerate(cats)}
idx=np.array([pos[d] for d in donors])
OH=sparse.csr_matrix((np.ones(len(idx)),(np.arange(len(idx)),idx)),shape=(len(idx),len(cats)))
X=sub.X; X=X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)
B=np.asarray((OH.T @ X).todense()); cnt=np.bincount(idx)
MB=B/np.maximum(cnt,1)[:,None]
adnc={d: ann_k[ann_k["donor_label"]==d]["adnc"].iloc[0] for d in cats}
HI=[i for i,d in enumerate(cats) if adnc[d]=="High"]; LO=[i for i,d in enumerate(cats) if adnc[d]=="Not AD"]
print("donors High", len(HI), "NotAD", len(LO), flush=True)
za=np.load(f"{BASE}/run/bulks_astro.npz", allow_pickle=True)
genes=[str(g) for g in za["genes"]]; keys=[str(k) for k in za["keys"]]; b={k: za["b_"+k] for k in keys}
# signature gene order = same positional space (verified 36591/36601)
for t in ["COG3","C1orf159","EED","NEK1","DRG2","SLC9A8","INPP5D","APP"]:
    lfc=b[t]-b["INT"]; ex=[]
    for it in range(200):
        hi=rng.choice(HI,size=len(HI),replace=True); lo=rng.choice(LO,size=len(LO),replace=True)
        sig=MB[hi].mean(0)-MB[lo].mean(0)
        sup=np.argsort(-np.abs(sig))[:2000]; ss=sig[sup]; v=lfc[sup]
        c=cos(v,-ss); null=np.mean([cos(v,-rng.permutation(ss)) for _ in range(20)])
        ex.append(c-null)
    ex=np.array(ex)
    print(f"  {t:9s} excess median {np.median(ex):+.3f} | sign-stable {np.mean(np.sign(ex)==np.sign(np.median(ex)))*100:.0f}% | 10-90 pct [{np.quantile(ex,0.1):+.3f}, {np.quantile(ex,0.9):+.3f}]", flush=True)
