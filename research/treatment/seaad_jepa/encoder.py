"""Compact, unlabelled masked-cell learners for the SEA-AD critic test."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from prepare import HISTORICAL, array_file, check, checked, sha, split_plan

LATENT = 50
WARMUP = 200
STEPS = 1200
BATCH = 256
HIDDEN = 128
MASK = 0.4
EMA = 0.99
WEIGHT = 0.2


def load_training(inputs, fold):
    """The fitter never needs a validation expression matrix, even at startup."""
    base = inputs / fold
    receipt = json.loads((base / "receipt.json").read_text())
    digest = receipt["train"]["sha256"]
    check(receipt["fold"] == fold, "Mixed split receipts")
    data = array_file(checked(base / "train.npz", digest))
    ids, _, stage = split_plan(fold)
    check(
        ids == list(data["ids"]) and list(data["stage"]) == [stage[d] for d in ids],
        "Unregistered training donors",
    )
    check(
        set(data["donor"]) == set(range(len(ids))), "Not all donors have training cells"
    )
    return data, digest


def coordinates(x, mean, sd):
    return (torch.log1p(x * (1e4 / x.sum(-1, keepdim=True).clamp_min(1))) - mean) / sd


def make_net(n_genes):
    return nn.Sequential(
        nn.Linear(n_genes, HIDDEN),
        nn.LayerNorm(HIDDEN),
        nn.SiLU(),
        nn.Linear(HIDDEN, LATENT),
    )


def fingerprint(module):
    h = hashlib.sha256()
    for name, v in sorted(module.state_dict().items()):
        h.update(name.encode())
        if torch.is_tensor(v):
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(json.dumps(v, sort_keys=True, allow_nan=False).encode())
    return h.hexdigest()


def atomic_torch(obj, path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def standardize(z):
    return (z - z.mean(0)) / z.var(0, unbiased=False).add(1e-5).sqrt()


@torch.no_grad()
def whitening(z):
    """Fit on unmasked training cells only. Report rank before rescaling."""
    z = z.detach().cpu().double()
    center = z.mean(0)
    gram = (z - center).T @ (z - center) / len(z)
    values, axes = torch.linalg.eigh(gram)
    prob = values.clamp_min(0) / values.clamp_min(0).sum()
    rank = (-(prob * torch.log(prob.clamp_min(1e-15))).sum()).exp()
    check(
        torch.isfinite(values).all() and values[-1] > 0 and values[0] > 1e-9,
        "Degenerate encoder covariance",
    )
    transform = (axes * values.clamp_min(1e-5).rsqrt()) @ axes.T
    metrics = {
        "effective_rank": float(rank),
        "min_variance": values[0].item(),
        "max_variance": values[-1].item(),
    }
    return center.float(), transform.float(), metrics


class Frozen(nn.Module):
    """Freeze all weights, leaving autograd from outputs to input enabled."""

    def __init__(self, net, center, transform):
        super().__init__()
        self.net = net
        self.register_buffer("center", center)
        self.register_buffer("transform", transform)
        self.requires_grad_(False).eval()

    def forward(self, x):
        return (self.net(x) - self.center) @ self.transform


def fit(z, donor, *, seed, arm, steps=STEPS):
    check(arm in ("jepa", "recon"), "Unknown encoder")
    start = time.perf_counter()
    torch.manual_seed(seed)
    dev = z.device
    g = torch.Generator(device=dev).manual_seed(seed + 1)
    net = make_net(z.size(-1)).to(dev)
    target = copy.deepcopy(net).requires_grad_(False).eval()
    decoder = nn.Linear(LATENT, z.size(-1)).to(dev)
    pred = nn.Sequential(
        nn.Linear(LATENT, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, LATENT)
    ).to(dev)
    opt = torch.optim.AdamW(
        [*net.parameters(), *decoder.parameters(), *pred.parameters()],
        lr=0.001,
        weight_decay=0.01,
    )
    donor = torch.as_tensor(donor, dtype=torch.long, device=dev)
    prob = torch.bincount(donor).float().reciprocal()[donor]
    # Equal expected mass per donor. No pathology labels in this sampler.
    draws = torch.multinomial(prob, steps * BATCH, replacement=True, generator=g).view(
        steps, BATCH
    )
    loss_rows = []
    start_hash = fingerprint(net)
    warm_hash = None
    for i, rows in enumerate(draws, 1):
        x = z[rows]
        hide = torch.rand(x.shape, device=dev, generator=g) < MASK
        student = net(x.masked_fill(hide, 0.0))
        mse = ((decoder(student) - x).square() * hide).sum() / hide.sum().clamp_min(1)
        with torch.no_grad():
            clean = standardize(target(x))
        # Center across the batch to discourage solving the cosine term with
        # a constant vector. The reconstruction loss anchors individual genes.
        distance = 1 - F.cosine_similarity(standardize(pred(student)), clean).mean()
        weight = WEIGHT if i > WARMUP and arm == "jepa" else 0.0
        loss = mse + weight * distance
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for p, q in zip(target.parameters(), net.parameters()):
                p.lerp_(q, 1 - EMA)
        if i == WARMUP:
            warm_hash = fingerprint(net)
        if i in (1, WARMUP, steps) or i % 200 == 0:
            loss_rows.append([i, mse.item(), distance.item()])
    net = net.cpu().eval()
    with torch.no_grad():
        y = torch.cat([net(x.cpu()) for x in z.split(1024)])
        center, transform, stats = whitening(y)
    return {
        "net": net.state_dict(),
        "center": center,
        "transform": transform,
        "n_genes": z.size(-1),
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "diagnostics": dict(
            **stats,
            seconds=time.perf_counter() - start,
            curve=loss_rows,
            init_hash=start_hash,
            warm_hash=warm_hash,
            final_hash=fingerprint(net),
        ),
    }


def name(out, fold, arm, seed):
    return out / fold / f"{arm}-{seed}.pt"


def restore(path, training_sha, fold, arm, seed):
    q = torch.load(path, weights_only=True, map_location="cpu")
    check(
        (q["training_sha256"], q["fold"], q["arm"], q["gan_seed"], q["steps"])
        == (training_sha, fold, arm, seed, STEPS),
        "Wrong encoder or training fold",
    )
    net = make_net(q["n_genes"])
    net.load_state_dict(q["net"])
    check(fingerprint(net) == q["diagnostics"]["final_hash"], "Encoder digest mismatch")
    return Frozen(net, q["center"], q["transform"])


def run(args):
    torch.set_num_threads(1)
    for fold in args.folds:
        data, digest = load_training(args.inputs, fold)
        z = coordinates(
            *(
                torch.from_numpy(data[k]).to(args.device)
                for k in ("counts", "mean", "sd")
            )
        )
        for s in args.seeds:
            seed = 200000 + 100 * (9 if fold == HISTORICAL else int(fold)) + s
            for arm in args.arms:
                path = name(args.out, fold, arm, s)
                if path.exists():
                    restore(path, digest, fold, arm, s)
                    continue
                q = fit(z, data["donor"], seed=seed, arm=arm)
                q.update(
                    gan_seed=s,
                    fold=fold,
                    training_sha256=digest,
                    source_sha256=sha(__file__),
                )
                atomic_torch(q, path)
                print(
                    json.dumps(
                        dict(
                            fold=fold,
                            seed=s,
                            arm=arm,
                            sha256=sha(path),
                            **q["diagnostics"],
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
            if set(args.arms) == {"jepa", "recon"}:
                a, b = [
                    torch.load(
                        name(args.out, fold, arm, s),
                        weights_only=True,
                        map_location="cpu",
                    )["diagnostics"]
                    for arm in args.arms
                ]
                check(
                    a["warm_hash"] == b["warm_hash"]
                    and a["final_hash"] != b["final_hash"],
                    "Masked reconstruction control or JEPA objective failed",
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--folds", nargs="+", default=["original", "0", "1", "2"])
    p.add_argument(
        "--arms", nargs="+", choices=["jepa", "recon"], default=["jepa", "recon"]
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    run(p.parse_args())
