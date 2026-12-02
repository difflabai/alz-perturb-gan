import numpy as np, anndata as ad, gzip
from scipy import sparse
import pandas as pd
BASE="/home/hatch/workspace/cellgemma-alz"
def bulks(path, col, symmap=None, min_cells=300, cache=None):
    import os
    if cache and os.path.exists(cache):
        z=np.load(cache, allow_pickle=True)
        return [str(x) for x in z["genes"]], {str(k): z["b_"+str(k)] for k in z["keys"]}
    a=ad.read_h5ad(path, backed='r'); labels=np.asarray(a.obs[col].astype(str))
    genes=np.asarray(a.var_names.astype(str)); X=a.X; raw={}
    cnt={}
    for t in sorted(set(labels)):
        idx=np.where(labels==t)[0]; cnt[t]=len(idx)
        if len(idx)<min_cells: continue
        s=None
        for i in range(0,len(idx),4000):
            blk=X[idx[i:i+4000]]; blk=blk.toarray() if sparse.issparse(blk) else np.asarray(blk)
            s=blk.sum(0) if s is None else s+blk.sum(0)
        raw[t]=s
    if symmap is not None:
        syms=np.array([symmap.get(g) for g in genes]); keep=syms!=None
        uniq=sorted(set(syms[keep])); pos={s:i for i,s in enumerate(uniq)}
        agg={}
        for t,s in raw.items():
            v=np.zeros(len(uniq)); np.add.at(v,[pos[x] for x in syms[keep]], s[keep]); agg[t]=v
        out={t: np.log1p(v/max(v.sum(),1)*1e4) for t,v in agg.items()}
        if cache: np.savez_compressed(cache, genes=np.array(uniq), keys=np.array(list(out.keys())), **{"b_"+k:v for k,v in out.items()})
        return uniq, out
    out={t: np.log1p(s/max(s.sum(),1)*1e4) for t,s in raw.items()}
    if cache: np.savez_compressed(cache, genes=np.array(list(genes)), keys=np.array(list(out.keys())), **{"b_"+k:v for k,v in out.items()})
    return list(genes), out
def cos(a,b):
    d=np.linalg.norm(a)*np.linalg.norm(b); return float(a@b/d) if d>0 else 0.0
rng=np.random.default_rng(0)
def screen(lfcs, sig, genes_sig, genes_lfc, label, topk=2000, nperm=200):
    gi={g:i for i,g in enumerate(genes_lfc)}; si={g:i for i,g in enumerate(genes_sig)}
    shared=[g for g in genes_sig if g in gi]
    s=np.array([sig[si[g]] for g in shared]); support=np.argsort(-np.abs(s))[:topk]
    ss=s[support]; rows=[]
    for ko,lfc in lfcs.items():
        v=np.array([lfc[gi[g]] for g in shared])[support]
        c=cos(v,-ss)
        null=np.array([cos(v,-rng.permutation(ss)) for _ in range(nperm)])
        rows.append(dict(screen=label, ko=ko, reversal_cosine=round(c,4), null_mean=round(float(null.mean()),4), null_sd=round(float(null.std()),4), p=(1+int((null>=c).sum()))/(nperm+1)))
    rows.sort(key=lambda r:-r["reversal_cosine"]); return rows
z1=np.load(f"{BASE}/run/p2_signatures_partial.npz", allow_pickle=True); z2=np.load(f"{BASE}/run/p2_seaad_signatures.npz", allow_pickle=True)
sigs={"hypo_micro":(z1["sig_micro_hypo"], [str(g) for g in z1["genes_hypo"]]),
      "seaad_astro":(z2["sig_seaad_Astrocyte"], [str(g) for g in z2["genes"]]),
      "seaad_micro":(z2["sig_seaad_Immune"], [str(g) for g in z2["genes"]])}
allrows=[]
g,b=bulks("/home/hatch/workspace/alz-perturb-gan/data/iAstrocytes.h5ad","target_gene",cache=f"{BASE}/run/bulks_astro.npz")
lfcs={t:v-b["INT"] for t,v in b.items() if t!="INT"}
print("astro KOs:", len(lfcs), flush=True)
allrows+=screen(lfcs, *sigs["seaad_astro"], g, label="neuroko_astro_vs_seaad_astro"); pd.DataFrame(allrows).to_csv(f"{BASE}/run/p2_screen.csv", index=False)
allrows+=screen(lfcs, *sigs["hypo_micro"], g, label="neuroko_astro_vs_hypo_micro_crosscell"); pd.DataFrame(allrows).to_csv(f"{BASE}/run/p2_screen.csv", index=False)
g,b=bulks("/home/hatch/workspace/alz-perturb-gan/data/iNeurons.h5ad","perturbation",cache=f"{BASE}/run/bulks_neuron.npz")
lfcs={t:v-b["INT"] for t,v in b.items() if t!="NT"}
print("neuron KOs:", len(lfcs), flush=True)
allrows+=screen(lfcs, *sigs["seaad_astro"], g, label="neuroko_neuron_vs_seaad_astro_crosscontext"); pd.DataFrame(allrows).to_csv(f"{BASE}/run/p2_screen.csv", index=False)
symmap={}
with gzip.open("/home/hatch/workspace/alz-perturb-gan/data/gse289721/GSM8797509_SS001_features.tsv.gz","rt") as f:
    for line in f:
        p=line.rstrip("\n").split("\t")
        if len(p)>=3 and p[2]=="Gene Expression": symmap[p[0]]=p[1]
g,b=bulks("/home/hatch/workspace/alz-perturb-gan/data/gse289721_perturbseq.h5ad","target",symmap=symmap,min_cells=200,cache=f"{BASE}/run/bulks_gse.npz")
lfcs={t:v-b["Non-Targeting"] for t,v in b.items() if t!="Non-Targeting"}
print("gse targets:", len(lfcs), flush=True)
allrows+=screen(lfcs, *sigs["hypo_micro"], g, label="gse_micro_vs_hypo_micro")
allrows+=screen(lfcs, *sigs["seaad_micro"], g, label="gse_micro_vs_seaad_micro")
df=pd.DataFrame(allrows); df.to_csv(f"{BASE}/run/p2_screen.csv", index=False)
for sname, sub in df.groupby("screen"):
    print("\n==",sname); print(sub.head(8).to_string(index=False))
print("\nsaved run/p2_screen.csv")
