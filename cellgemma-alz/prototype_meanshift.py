"""CPU prototype (Iteration 6, run early because 1-5 depend on its numbers):
Emulate CellGemma's evaluation contract on AD data we hold.
- Pseudobulk per perturbation (CellGemma card: pseudobulk, protein-coding subset
  approximated by all genes here, library-size norm, log1p).
- Mean-shift baseline = leave-one-target-out global mean delta (the honest
  analogue of the shipped mean_delta_global.json, which is fit on train perts).
- Score: Pearson Delta (pred LFC vs true LFC) for the baseline, per held-out
  target; residual share = ||true-baseline|| / ||true|| in LFC space.
Datasets: GSE289721 (iPSC microglia CRISPRi, 7 targets) full;
NeuroKO iAstrocytes top targets incl INT control, backed aggregation.
No GPU. No model weights. This measures the bar, not CellGemma itself.
"""
import numpy as np, anndata as ad, json
from scipy import sparse

def pearson(a,b):
    a=a-a.mean(); b=b-b.mean()
    d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/d) if d>0 else 0.0

def pseudobulks(path, col, keep_targets=None, seed=0):
    a = ad.read_h5ad(path, backed='r')
    labels = np.asarray(a.obs[col].astype(str))
    genes = np.asarray(a.var_names.astype(str))
    targets = sorted(set(labels))
    if keep_targets: targets=[t for t in targets if t in keep_targets]
    out={}
    X = a.X
    for t in targets:
        idx = np.where(labels==t)[0]
        # aggregate in blocks to bound memory
        s=None
        for i in range(0,len(idx),2000):
            blk = X[idx[i:i+2000]]
            blk = blk.toarray() if sparse.issparse(blk) else np.asarray(blk)
            s = blk.sum(0) if s is None else s+blk.sum(0)
        v = s/ max(s.sum(),1) * 1e4
        out[t]= np.log1p(v).astype(np.float64)
    return genes, out

def loo_meanshift(bulks, ctrl):
    res={}
    perts=[t for t in bulks if t!=ctrl]
    for t in perts:
        others=[p for p in perts if p!=t]
        global_delta=np.mean([bulks[p]-bulks[ctrl] for p in others],axis=0)
        true=bulks[t]-bulks[ctrl]
        pred=global_delta
        resid=true-pred
        res[t]=dict(pearson_delta_baseline=pearson(pred,true),
                    residual_share=float(np.linalg.norm(resid)/max(np.linalg.norm(true),1e-12)),
                    true_lfc_norm=float(np.linalg.norm(true)),
                    top_resid_genes=int(np.sum(np.abs(resid)>np.std(resid)*2)))
    return res

print("== GSE289721 (human iPSC microglia, CRISPRi, poly(I:C) screen hits) ==")
g,b = pseudobulks("/home/hatch/workspace/alz-perturb-gan/data/gse289721_perturbseq.h5ad","target")
print("genes:",len(g),"targets:",list(b))
r=loo_meanshift(b,"Non-Targeting")
for k,v in r.items(): print(k, {kk:round(vv,3) for kk,vv in v.items()})
print("mean baseline PearsonDelta:", round(float(np.mean([v['pearson_delta_baseline'] for v in r.values()])),3))
print("mean residual share:", round(float(np.mean([v['residual_share'] for v in r.values()])),3))
json.dump(r, open("/home/hatch/workspace/cellgemma-alz/gse289721_meanshift.json","w"), indent=1)

print("\n== NeuroKO iAstrocytes (subset: INT + 11 named KOs from astro prep) ==")
keep={"INT","CCDC6","PLEKHA1","SLC2A4RG","GLCCI1","MAMSTR","CREB5","FOXF1","PLD3","CD55","RIN3","APP"}
g2,b2 = pseudobulks("/home/hatch/workspace/alz-perturb-gan/data/iAstrocytes.h5ad","target_gene",keep_targets=keep)
print("genes:",len(g2),"targets:",list(b2))
r2=loo_meanshift(b2,"INT")
for k,v in r2.items(): print(k, {kk:round(vv,3) for kk,vv in v.items()})
print("mean baseline PearsonDelta:", round(float(np.mean([v['pearson_delta_baseline'] for v in r2.values()])),3))
print("mean residual share:", round(float(np.mean([v['residual_share'] for v in r2.values()])),3))
json.dump(r2, open("/home/hatch/workspace/cellgemma-alz/neuroko_astro_meanshift.json","w"), indent=1)

# Prompt-construction check: NeuroKO var_names are symbols -> a verbatim
# CellGemma Source: block can be built. GSE289721 var_names are Ensembl IDs.
print("\nNeuroKO var symbol sample:", g2[:5], "| GSE289721 var sample:", g[:3])
top = [g2[i] for i in np.argsort(b2["INT"])[::-1][:20] if b2["INT"][i]>0]
print("Example Source: top-20 (INT pseudobulk):", " ".join(top))
