import json, numpy as np, torch
from torch import nn
import safetensors.torch
BASE="/home/hatch/workspace/cellgemma-alz"
class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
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
cfg=json.load(open(f"{BASE}/hf_assets/config.json"))
dec=ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
dec.load_state_dict(safetensors.torch.load_file(f"{BASE}/hf_assets/k562_model.safetensors")); dec.eval()
def pearson(a,b):
    a=a-a.mean(); b=b-b.mean(); d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/d) if d>0 else 0.0
def parse(text, g2i):
    toks=text.split(); up=[]; down=[]
    for t in toks:
        if t.startswith("+") and t[1:].upper() in g2i: up.append(t[1:].upper())
        elif t.startswith("-") and t[1:].upper() in g2i: down.append(t[1:].upper())
    return up, down
def reconstruct(up, down, genes, baseline):
    g2i={g:i for i,g in enumerate(genes)}
    resid=np.zeros_like(baseline)
    if up or down:
        feats=[]; ctrls=[]; idxs=[]
        for is_up, gl in ((1.0,up),(0.0,down)):
            for rank,g in enumerate(gl):
                idx=g2i[g]
                feats.append([is_up,float(rank),float(len(up)),float(len(down))]+[0.0]*7+[1.0])
                ctrls.append(baseline[idx]); idxs.append(idx)
        with torch.no_grad():
            deltas=dec(torch.tensor(feats,dtype=torch.float32), torch.tensor(ctrls,dtype=torch.float32)).cpu().numpy().flatten()
        resid[idxs]=deltas
    return resid
z=np.load(f"{BASE}/run/scoring.npz", allow_pickle=True)
pairs=json.load(open(f"{BASE}/run/matched_pairs.json"))
outs={}
for line in open(f"{BASE}/run/outputs.jsonl"):
    if line.strip():
        r=json.loads(line); outs[r["case_id"]]=r
parsed={}
results={}
for cid, r in outs.items():
    genes=list(z[f"{cid}|genes"]); ctrl=z[f"{cid}|ctrl"]; true=z[f"{cid}|true_lfc"]; base=z[f"{cid}|baseline_lfc"]
    g2i={g:i for i,g in enumerate(genes)}
    up,down=parse(r["text"], g2i); parsed[cid]=(up,down)
    baseline_expr=np.maximum(0.0, ctrl+base)
    resid=reconstruct(up,down,genes,baseline_expr)
    pred_lfc=base+resid
    # decoder-free rank score: signed rank-weighted vector vs true residual
    s=np.zeros_like(base)
    for rank,g in enumerate(up): s[g2i[g]]=1.0-rank/max(len(up),1)
    for rank,g in enumerate(down): s[g2i[g]]=-(1.0-rank/max(len(down),1))
    results[cid]=dict(n_up=len(up), n_down=len(down),
        pearson_base=pearson(base,true), pearson_cellgemma=pearson(pred_lfc,true),
        rank_corr_resid=pearson(s, true-base), seconds=r["seconds"], n_tokens=r["n_tokens"], hit_cap=r["hit_cap"])
# gene-specific fraction: top-50 true-residual genes; correct = in pred set; specific = correct and not in matched pair's pred set
gsf={}
for cid,(up,down) in parsed.items():
    genes=list(z[f"{cid}|genes"]); true=z[f"{cid}|true_lfc"]; base=z[f"{cid}|baseline_lfc"]
    resid_true=np.abs(true-base); top=[genes[i] for i in np.argsort(resid_true)[::-1][:50]]
    pred=set(up)|set(down)
    mp=pairs[cid]; mup,mdown=parsed.get(mp,([],[])); mpred=set(mup)|set(mdown)
    correct=[g for g in top if g in pred]
    specific=[g for g in correct if g not in mpred]
    gsf[cid]=dict(n_correct=len(correct), frac_specific=(len(specific)/len(correct) if correct else 0.0), matched=mp)
for ds in ["neuroko_astro","gse289721"]:
    sub={k:v for k,v in results.items() if k.startswith(ds)}
    cg=np.mean([v["pearson_cellgemma"] for v in sub.values()]); bs=np.mean([v["pearson_base"] for v in sub.values()])
    fr=[gsf[k]["frac_specific"] for k in sub]
    print(f"\n== {ds}: baseline {bs:.3f} -> CellGemma {cg:.3f} (delta {cg-bs:+.3f}, bar +0.05) | median gene-specific {np.median(fr):.3f} (bar 0.35)")
    for k,v in sub.items():
        print(f"  {k.split(':')[1]:10s} base {v['pearson_base']:.3f} cg {v['pearson_cellgemma']:.3f} rankcorr {v['rank_corr_resid']:.3f} up/down {v['n_up']}/{v['n_down']} gsf {gsf[k]['frac_specific']:.2f} (ncorr {gsf[k]['n_correct']}, vs {gsf[k]['matched'].split(':')[1]}) tok {v['n_tokens']} cap {v['hit_cap']}")
json.dump(dict(results=results, gsf=gsf), open(f"{BASE}/run/scores.json","w"), indent=1)
print("\nsaved run/scores.json")
