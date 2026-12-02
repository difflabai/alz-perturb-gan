import numpy as np, sys, json
sys.path.insert(0,"/home/hatch/workspace/alz-perturb-gan")
import torch
from alztest.harness import ConditionalPGAN, energy_distance, shift_cosine
BASE="/home/hatch/workspace/cellgemma-alz"
class EmbedPGAN(ConditionalPGAN):
    def __init__(self, data_dim, emb, seed=0):
        self.emb=emb  # dict label->vector
        super().__init__(data_dim, emb.shape[1], seed=seed)
    def _set_cond(self, idx):
        v=torch.tensor(self.emb[idx], dtype=torch.float32)
        self.G.cond.copy_(v); self.D.cond.copy_(v)
    def sample_vec(self, vec, n, seed=999):
        v=torch.tensor(vec, dtype=torch.float32)
        self.G.cond.copy_(v)
        gen=torch.Generator().manual_seed(seed)
        out=self.trainer.sample(n, generator=gen, output_noise=False)
        return out.numpy().astype(np.float64)
def run(seed_file, held_name, seeds=(0,1)):
    z=np.load(seed_file, allow_pickle=True)
    Xtr, ytr, Xte, yte = z["Xtr"], z["ytr"], z["Xte"], z["yte"]
    conds=[str(c) for c in z["conds"]]
    held=conds.index(held_name); ctrl=conds.index("INT")
    train_labels=[i for i in range(len(conds)) if i!=held]
    mtr=np.isin(ytr, train_labels)
    # pseudobulk LFCs from TRAIN cells only
    bulks={k: Xtr[ytr==k].mean(0) for k in train_labels+[held]}
    lfcs=np.stack([bulks[k]-bulks[ctrl] for k in train_labels])
    mu=lfcs.mean(0); U,S,Vt=np.linalg.svd(lfcs-mu, full_matrices=False)
    emb_train=(lfcs-mu)@Vt[:11].T
    scale=emb_train.std(0)+1e-9; emb_train=emb_train/scale
    emb={lab: emb_train[i] for i,lab in enumerate(train_labels)}
    emb_held=((bulks[held]-bulks[ctrl]-mu)@Vt[:11].T)/scale
    # remap labels to 0..K-1 for fit grouping
    remap={lab:i for i,lab in enumerate(train_labels)}
    ytr_r=np.array([remap[y] for y in ytr[mtr]])
    emb_arr=np.stack([emb[lab] for lab in train_labels])
    real_held=Xte[yte==held]; real_ctrl=Xte[yte==ctrl]
    res={}
    for seed in seeds:
        # arm 1: one-hot (n_cond = all conds, held-out unit untrained)
        m1=ConditionalPGAN(Xtr.shape[1], len(conds), seed=seed)
        m1.fit(Xtr[mtr], ytr[mtr], steps=300)
        g1=m1.sample(held, 512, seed=999)
        # arm 2: measured-residual embedding
        m2=EmbedPGAN(Xtr.shape[1], emb_arr, seed=seed)
        m2.fit(Xtr[mtr], ytr_r, steps=300)
        g2=m2.sample_vec(emb_held, 512, seed=999)
        # arm 3: shuffled embedding (another KO's vector)
        other=train_labels[1] if train_labels[1]!=held else train_labels[2]
        g3=m2.sample_vec(emb[other], 512, seed=999)
        gen_ctrl=m2.sample_vec(emb[ctrl] if ctrl in emb else emb_arr[0], 512, seed=998)
        for name,g in [("onehot",g1),("embed",g2),("embed_shuffled",g3)]:
            res[f"{name}_seed{seed}"]=dict(
                ED=round(float(energy_distance(g, real_held)),4),
                shift_cos=round(float(shift_cosine(g, gen_ctrl, real_held, real_ctrl)),4),
                bulk_pearson=round(float(np.corrcoef(g.mean(0), real_held.mean(0))[0,1]),4))
        print(held_name, "seed", seed, res, flush=True)
    return res
out={}
for held in ["FOXF1","APP"]:
    out[held]=run("/home/hatch/workspace/alz-perturb-gan/data/neuroko_astro_prep_seed0.npz", held)
json.dump(out, open(f"{BASE}/run/p2_embed_pgan.json","w"), indent=1)
print(json.dumps(out, indent=1))
