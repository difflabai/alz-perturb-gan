import numpy as np, anndata as ad, json, gzip
from scipy import sparse
BASE="/home/hatch/workspace/cellgemma-alz"
PREAMBLE=("Examine how the single-cell sample, captured in 'Source:', responds "
"transcriptionally to the perturbation under the stated experimental "
"conditions. You are given the dataset-wide average prediction in 'Mean "
"Global prediction:' and you need to predict the residual from that mean "
"to the true final expression.")
kg=json.load(open(f"{BASE}/hf_assets/kg_sentences.json"))
def top_genes(v, genes, k=1000):
    ranked=[genes[i] for i in np.argsort(v)[::-1] if v[i]>0]
    return " ".join(ranked[:k])
def bulk_from_labels(path, col, symmap=None):
    a=ad.read_h5ad(path, backed='r'); labels=np.asarray(a.obs[col].astype(str))
    genes=np.asarray(a.var_names.astype(str)); X=a.X; out={}
    for t in sorted(set(labels)):
        idx=np.where(labels==t)[0]; s=None
        for i in range(0,len(idx),4000):
            blk=X[idx[i:i+4000]]; blk=blk.toarray() if sparse.issparse(blk) else np.asarray(blk)
            s=blk.sum(0) if s is None else s+blk.sum(0)
        out[t]=s
    if symmap is not None:
        syms=np.array([symmap.get(g) for g in genes])
        keep=syms!=None
        uniq=sorted(set(syms[keep])); pos={s:i for i,s in enumerate(uniq)}
        agg={}
        for t,s in out.items():
            v=np.zeros(len(uniq))
            np.add.at(v,[pos[x] for x in syms[keep]], s[keep])
            agg[t]=v
        return uniq, agg
    return list(genes), out
def to_log(bulks):
    return {t: np.log1p(s/max(s.sum(),1)*1e4).astype(np.float64) for t,s in bulks.items()}
def build(dataset, genes, bulks_log, ctrl, targets):
    cases=[]; store={}
    for t in targets:
        others=[p for p in targets if p!=t]
        loo=np.mean([bulks_log[p]-bulks_log[ctrl] for p in others],axis=0)
        baseline=np.maximum(0.0, bulks_log[ctrl]+loo)
        pert=f"Gene knockdown: {kg[t].strip()}" if t in kg else f"Gene knockdown: {t}"
        prompt=(f"{PREAMBLE}\n\n{pert}\n\nSource: {top_genes(bulks_log[ctrl],genes)}\n\n"
                f"Mean Global prediction: {top_genes(baseline,genes)}\nTarget: ")
        cases.append(dict(case_id=f"{dataset}:{t}", dataset=dataset, target=t, prompt=prompt))
        store[f"{dataset}:{t}"]=dict(genes=genes, ctrl=bulks_log[ctrl],
            true_lfc=bulks_log[t]-bulks_log[ctrl], baseline_lfc=loo)
        print("built",dataset,t,"kg:",t in kg, flush=True)
    return cases, store
all_cases=[]; all_store={}
# NeuroKO astrocytes (symbols native)
g,b=bulk_from_labels("/home/hatch/workspace/alz-perturb-gan/data/iAstrocytes.h5ad","target_gene")
keep=["CCDC6","PLEKHA1","SLC2A4RG","GLCCI1","MAMSTR","CREB5","FOXF1","PLD3","CD55","RIN3","APP"]
bl=to_log({k:b[k] for k in keep+["INT"]})
c,s=build("neuroko_astro", g, bl, "INT", keep); all_cases+=c; all_store.update(s)
# GSE289721 (Ensembl -> symbol via GEO features)
symmap={}
with gzip.open("/home/hatch/workspace/alz-perturb-gan/data/gse289721/GSM8797509_SS001_features.tsv.gz","rt") as f:
    for line in f:
        p=line.rstrip("\n").split("\t")
        if len(p)>=3 and p[2]=="Gene Expression": symmap[p[0]]=p[1]
g2,b2=bulk_from_labels("/home/hatch/workspace/alz-perturb-gan/data/gse289721_perturbseq.h5ad","target",symmap=symmap)
tg=["AGFG2","EED","INPP5D","MS4A6A","PVR","RABEP1"]
bl2=to_log({k:b2[k] for k in tg+["Non-Targeting"]})
c,s=build("gse289721", g2, bl2, "Non-Targeting", tg); all_cases+=c; all_store.update(s)
# matched controls: closest baseline expression of the target gene itself
pairs={}
for cid, d in all_store.items():
    ds, t = cid.split(":")
    genes=d["genes"]; gi=genes.index(t) if t in genes else None
    expr=d["ctrl"][gi] if gi is not None else 0.0
    best=None
    for cid2, d2 in all_store.items():
        ds2,t2=cid2.split(":")
        if ds2!=ds or t2==t: continue
        gi2=d2["genes"].index(t2) if t2 in d2["genes"] else None
        e2=d2["ctrl"][gi2] if gi2 is not None else 0.0
        dist=abs(np.log10(expr+1e-3)-np.log10(e2+1e-3))
        if best is None or dist<best[1]: best=(cid2,dist)
    pairs[cid]=best[0]
    print("pair",cid,"->",best[0],flush=True)
json.dump(all_cases, open(f"{BASE}/run/prompts.json","w"))
json.dump(pairs, open(f"{BASE}/run/matched_pairs.json","w"), indent=1)
np.savez_compressed(f"{BASE}/run/scoring.npz", **{f"{k}|{f}":v for k,d in all_store.items() for f,v in d.items()})
print("TOTAL cases:", len(all_cases))
