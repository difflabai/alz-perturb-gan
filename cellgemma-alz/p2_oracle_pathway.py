import numpy as np, json, re
import torch, torch.nn as nn
import safetensors.torch
BASE="/home/hatch/workspace/cellgemma-alz"
# ---------- P2-5: KG-neighborhood audit of CellGemma's lists ----------
kg=json.load(open(f"{BASE}/hf_assets/kg_sentences.json"))
def partners(g):
    if g not in kg: return set()
    out=set()
    for line in kg[g].strip().split("\n")[1:]:
        toks=line.split()
        if len(toks)>=3 and toks[0]==g and toks[1]=="functional": out.add(toks[2])
        elif len(toks)>=2: out.add(toks[-1])
    return out
z=np.load(f"{BASE}/run/scoring.npz")
def get(cid, f):
    k=f"{cid}|{f}"; return z[k] if k in z else None
outs={json.loads(l)["case_id"]: json.loads(l) for l in open(f"{BASE}/run/outputs.jsonl")}
pairs=json.load(open(f"{BASE}/run/matched_pairs.json"))
rng=np.random.default_rng(0)
print("== P2-5 KG-neighborhood audit (top-100 predicted vs true-residual top-100 neighborhoods)")
res5=[]
for cid,o in outs.items():
    genes=[str(g) for g in get(cid,"genes")]
    tl=get(cid,"true_lfc"); bl=get(cid,"baseline_lfc"); ctrl=get(cid,"ctrl")
    resid=tl-bl
    toks=o["text"].split()
    pred=[t[1:] for t in toks if t.startswith(("+","-"))][:100]
    true_top=[genes[i] for i in np.argsort(-np.abs(resid))[:100]]
    neigh=set()
    for gname in true_top: neigh|=partners(gname)
    hit=np.mean([p in neigh for p in pred]) if pred else 0.0
    pool=[genes[i] for i in np.argsort(-ctrl)[:3000]]
    null=np.mean([np.mean([p in neigh for p in rng.choice(pool,size=min(100,len(pred)),replace=False)]) for _ in range(20)]) if pred else 0.0
    res5.append((cid,round(float(hit),3),round(float(null),3)))
    print(f"  {cid:26s} kg-hit {hit:.3f} vs null {null:.3f}")
print("  mean hit", round(float(np.mean([r[1] for r in res5])),3), "mean null", round(float(np.mean([r[2] for r in res5])),3))
# ---------- P2-4: oracle decoder ceiling (GSE289721, LOO over 6 targets) ----------
class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim=12, hidden_dims=[32,32,32], max_exp_arg=88.0):
        super().__init__(); self.input_dim=input_dim; self.max_exp_arg=max_exp_arg
        self.bn0=nn.BatchNorm1d(input_dim+1)
        layers=[self.bn0]; d=input_dim+1
        for h in hidden_dims: layers+=[nn.Linear(d,h), nn.ReLU()]; d=h
        self.mlp=nn.Sequential(*layers, nn.Linear(d,1))
    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1,1)
        x=self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe=ctrl-torch.where(x>=0, eps, -eps)
        exp_term=(x/ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta=ctrl_safe*(torch.exp(exp_term)-1.0)
        return torch.where(x>0, x, neg_delta)+eps
dec=ExpressionDecoder(); dec.load_state_dict(safetensors.torch.load_file(f"{BASE}/hf_assets/k562_model.safetensors")); dec.eval()
targets=["AGFG2","EED","INPP5D","MS4A6A","PVR","RABEP1"]
scores=json.load(open(f"{BASE}/run/scores.json"))
base_by={cid: r["pearson_base"] for cid, r in scores["results"].items()}
def rows_for(up, down, genes, baseline_expr):
    g2i={g:i for i,g in enumerate(genes)}; feats=[]; ctrls=[]; idxs=[]
    for is_up, gl in ((1.0,up),(0.0,down)):
        for rank,g in enumerate(gl):
            idx=g2i[g]
            feats.append([is_up,float(rank),float(len(up)),float(len(down))]+[0.0]*7+[1.0]); ctrls.append(baseline_expr[idx]); idxs.append(idx)
    return feats, ctrls, idxs
def run_decoder(model, up, down, genes, baseline_expr, resid_true):
    feats,ctrls,idxs=rows_for(up,down,genes,baseline_expr)
    resid=np.zeros(len(genes))
    if feats:
        with torch.no_grad():
            resid[idxs]=model(torch.tensor(feats,dtype=torch.float32), torch.tensor(ctrls,dtype=torch.float32)).numpy().flatten()
    return resid
def oracle_lists(cid):
    genes=[str(g) for g in get(cid,"genes")]; tl=get(cid,"true_lfc"); bl=get(cid,"baseline_lfc"); ctrl=get(cid,"ctrl")
    resid=tl-bl; order=np.argsort(-resid)
    up=[genes[i] for i in order[:300] if resid[i]>0]; down=[genes[i] for i in order[::-1][:300] if resid[i]<0]
    return genes, tl, bl, np.maximum(0.0, ctrl+bl), resid
def pear(a,b):
    a=a-a.mean(); b=b-b.mean(); d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/d) if d>0 else 0.0
print("== P2-4 oracle-list reconstruction: shipped k562 decoder vs LOO-trained decoder (GSE)")
k562_scores=[]; trained_scores=[]
for held in targets:
    cid=f"gse289721:{held}"
    genes, tl, bl, be, resid = oracle_lists(cid)
    order=np.argsort(-resid); up=[genes[i] for i in order[:300] if resid[i]>0]; down=[genes[i] for i in order[::-1][:300] if resid[i]<0]
    pred_k = bl + run_decoder(dec, up, down, genes, be, resid)
    k562_scores.append(pear(tl, pred_k))
    torch.manual_seed(0); m=ExpressionDecoder(); opt=torch.optim.Adam(m.parameters(), lr=2e-3, weight_decay=1e-4)
    train_rows=[]
    for t2 in targets:
        if t2==held: continue
        g2, tl2, bl2, be2, r2 = oracle_lists(f"gse289721:{t2}")
        o2=np.argsort(-r2); up2=[g2[i] for i in o2[:300] if r2[i]>0]; dn2=[g2[i] for i in o2[::-1][:300] if r2[i]<0]
        f2,c2,i2=rows_for(up2,dn2,g2,be2); train_rows.append((f2,c2,r2[i2]))
    for ep in range(200):
        for f2,c2,y in train_rows:
            pred=m(torch.tensor(f2,dtype=torch.float32), torch.tensor(c2,dtype=torch.float32)).flatten()
            loss=((pred-torch.tensor(y,dtype=torch.float32))**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); pred_t = bl + run_decoder(m, up, down, genes, be, resid)
    trained_scores.append(pear(tl, pred_t))
    print(f"  held {held:8s} baseline {base_by[cid]:.3f} | oracle+k562decoder {k562_scores[-1]:.3f} | oracle+LOO-trained {trained_scores[-1]:.3f}")
print("  means: k562", round(float(np.mean(k562_scores)),3), "| LOO-trained", round(float(np.mean(trained_scores)),3), "| baseline", round(float(np.mean([base_by[f'gse289721:{t}'] for t in targets])),3))
