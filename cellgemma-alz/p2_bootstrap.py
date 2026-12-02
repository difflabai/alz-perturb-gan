import numpy as np, anndata as ad, sys
from scipy import sparse
sys.path.insert(0,"/home/hatch/workspace/alz-perturb-gan")
BASE="/home/hatch/workspace/cellgemma-alz"
def cos(a,b):
    d=np.linalg.norm(a)*np.linalg.norm(b); return float(a@b/d) if d>0 else 0.0
rng=np.random.default_rng(1)
# HypoAD donor bulks
h=ad.read_h5ad("/home/hatch/workspace/alz-perturb-gan/data/hypoad_microglia.h5ad", backed='r')
donor=np.asarray(h.obs["donor_id"].astype(str)); cond=np.asarray(h.obs["condition"].astype(str))
cats=sorted(set(donor)); pos={c:i for i,c in enumerate(cats)}
idx=np.array([pos[d] for d in donor])
OH=sparse.csr_matrix((np.ones(len(idx)),(np.arange(len(idx)),idx)),shape=(len(idx),len(cats)))
B=np.asarray((OH.T @ h.layers["counts"]).todense())
LB=np.log1p(B/np.maximum(B.sum(1,keepdims=True),1)*1e4)
dc={d:cond[donor==d][0] for d in cats}
AD=[i for i,d in enumerate(cats) if dc[d]=="AD"]; CT=[i for i,d in enumerate(cats) if dc[d]=="CTL"]
genes_h=[str(g) for g in h.var_names]
# GSE LFCs from cache
zg=np.load(f"{BASE}/run/bulks_gse.npz", allow_pickle=True)
gk=[str(k) for k in zg["keys"]]; gb={k: zg["b_"+k] for k in gk}; gg=[str(g) for g in zg["genes"]]
gi={g:i for i,g in enumerate(gg)}
cands=["AGFG2","INPP5D","MS4A6A","RABEP1","PVR","EED"]
print("HypoAD signature bootstrap (200x): fraction of bootstraps where excess-over-permnull keeps its sign")
for t in cands:
    lfc=gb[t]-gb["Non-Targeting"]
    signs=[]
    for it in range(200):
        a_idx=rng.choice(AD,size=len(AD),replace=True); c_idx=rng.choice(CT,size=len(CT),replace=True)
        sig=LB[a_idx].mean(0)-LB[c_idx].mean(0)
        shared=[g for g in genes_h if g in gi]
        s=np.array([sig[genes_h.index(g)] if False else sig[shared.index(g)] for g in []]) # placeholder
        sv=np.array([sig[genes_h.index(g)] for g in shared]) if False else None
        # faster: precompute index map once outside loop would be better; do direct:
        signs.append(sig)
    # redo efficiently below
    break
# efficient version
hmap={g:i for i,g in enumerate(genes_h)}
shared=[g for g in genes_h if g in gi]; sh_idx=[hmap[g] for g in shared]
for t in cands:
    lfc=np.array([ (gb[t]-gb["Non-Targeting"])[gi[g]] for g in shared])
    ex=[]
    for it in range(200):
        a_idx=rng.choice(AD,size=len(AD),replace=True); c_idx=rng.choice(CT,size=len(CT),replace=True)
        sig=(LB[a_idx].mean(0)-LB[c_idx].mean(0))[sh_idx]
        sup=np.argsort(-np.abs(sig))[:2000]; ss=sig[sup]; v=lfc[sup]
        c=cos(v,-ss); null=np.mean([cos(v,-rng.permutation(ss)) for _ in range(20)])
        ex.append(c-null)
    ex=np.array(ex)
    print(f"  {t:8s} excess median {np.median(ex):+.3f} | sign-stable in {np.mean(np.sign(ex)==np.sign(np.median(ex)))*100:.0f}% of bootstraps | 10-90 pct [{np.quantile(ex,0.1):+.3f}, {np.quantile(ex,0.9):+.3f}]")
