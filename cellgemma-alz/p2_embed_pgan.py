"""Historical P2-7 oracle. Inference requires measured cells from the target KO."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def oracle_conditions(cells, labels, train_labels, held, ctrl):
    """Fit a basis on training KOs and project the held KO's measured shift."""
    if not np.any(labels == held):
        raise ValueError(
            "The P2-7 oracle requires measured cells from the held knockout"
        )
    control = cells[labels == ctrl].mean(0)
    train = np.stack([cells[labels == k].mean(0) - control for k in train_labels])
    center = train.mean(0)
    _, _, vt = np.linalg.svd(train - center, full_matrices=False)
    basis = vt[:11].T
    projected = (train - center) @ basis
    scale = projected.std(0) + 1e-9
    embeddings = dict(zip(train_labels, projected / scale))
    held_shift = cells[labels == held].mean(0) - control
    return embeddings, ((held_shift - center) @ basis) / scale


def run(seed_file, held_name, seeds=(0, 1)):
    import torch
    from alztest.harness import ConditionalPGAN, energy_distance, shift_cosine

    class EmbedPGAN(ConditionalPGAN):
        def __init__(self, data_dim, emb, seed=0):
            self.emb = emb
            super().__init__(data_dim, emb.shape[1], seed=seed)

        def _set_cond(self, idx):
            v = torch.tensor(self.emb[idx], dtype=torch.float32)
            self.G.cond.copy_(v)
            self.D.cond.copy_(v)

        def sample_vec(self, vec, n, seed=999):
            v = torch.tensor(vec, dtype=torch.float32)
            self.G.cond.copy_(v)
            gen = torch.Generator().manual_seed(seed)
            out = self.trainer.sample(n, generator=gen, output_noise=False)
            return out.numpy().astype(np.float64)

    with np.load(seed_file, allow_pickle=True) as z:
        Xtr, ytr, Xte, yte = z["Xtr"], z["ytr"], z["Xte"], z["yte"]
        conds = list(map(str, z["conds"]))
    held = conds.index(held_name)
    ctrl = conds.index("INT")
    train_labels = [i for i in range(len(conds)) if i != held]
    mtr = np.isin(ytr, train_labels)
    emb, emb_held = oracle_conditions(Xtr, ytr, train_labels, held, ctrl)
    # remap labels to 0..K-1 for fit grouping
    remap = {lab: i for i, lab in enumerate(train_labels)}
    ytr_r = np.array([remap[y] for y in ytr[mtr]])
    emb_arr = np.stack([emb[lab] for lab in train_labels])
    real_held = Xte[yte == held]
    real_ctrl = Xte[yte == ctrl]
    res = {}
    for seed in seeds:
        # arm 1: one-hot (n_cond = all conds, held-out unit untrained)
        m1 = ConditionalPGAN(Xtr.shape[1], len(conds), seed=seed)
        m1.fit(Xtr[mtr], ytr[mtr], steps=300)
        g1 = m1.sample(held, 512, seed=999)
        # arm 2: oracle conditioning on the measured target response
        m2 = EmbedPGAN(Xtr.shape[1], emb_arr, seed=seed)
        m2.fit(Xtr[mtr], ytr_r, steps=300)
        g2 = m2.sample_vec(emb_held, 512, seed=999)
        # arm 3: shuffled embedding (another KO's vector)
        other = train_labels[1]
        g3 = m2.sample_vec(emb[other], 512, seed=999)
        gen_ctrl = m2.sample_vec(emb[ctrl], 512, seed=998)
        for name, g in [("onehot", g1), ("embed", g2), ("embed_shuffled", g3)]:
            res[f"{name}_seed{seed}"] = dict(
                ED=round(float(energy_distance(g, real_held)), 4),
                shift_cos=round(
                    float(shift_cosine(g, gen_ctrl, real_held, real_ctrl)), 4
                ),
                bulk_pearson=round(
                    float(np.corrcoef(g.mean(0), real_held.mean(0))[0, 1]), 4
                ),
            )
        print(held_name, "seed", seed, res, flush=True)
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "seed_file", type=Path, help="Path to neuroko_astro_prep_seed0.npz"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "run" / "archive" / "p2_embed_pgan_oracle.json",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_watch"))
    results = {held: run(args.seed_file, held) for held in ("FOXF1", "APP")}
    with args.out.open("w") as out:
        json.dump(results, out, indent=1)
