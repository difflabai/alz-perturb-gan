"""An independent CPU replay of the encoder fit, changing only teacher pairing.

This diagnostic stays separate from encoder.py because the registered GAN fits
and their ongoing provenance checks use the frozen original source. The replay
must agree on full student weights when permutation is turned off.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import encoder as e
from prepare import check, sha


def unrelated(ids, rng):
    """Every target is used once. Repeats of the same cell are not alternatives."""
    require_n = len(ids)
    check(
        require_n > 1 and max(np.unique(ids, return_counts=True)[1]) <= require_n // 2,
        "Impossible negative pairing",
    )
    for _ in range(1000):
        index = rng.permutation(require_n)
        if (ids[index] != ids).all():
            return index
    raise ValueError("Cannot find distinct cell targets")


def replay(z, donor, *, seed, shuffle, steps=e.STEPS):
    start = time.perf_counter()
    check(z.device.type == "cpu", "Use the CPU reference stream")
    torch.manual_seed(seed)
    stream = torch.Generator().manual_seed(seed + 1)
    selection = np.random.default_rng(seed + 37213)
    net = e.make_net(z.size(1))
    target = copy.deepcopy(net).eval().requires_grad_(False)
    decoder = nn.Linear(e.LATENT, z.size(1))
    head = nn.Sequential(
        nn.Linear(e.LATENT, e.HIDDEN), nn.SiLU(), nn.Linear(e.HIDDEN, e.LATENT)
    )
    opt = torch.optim.AdamW(
        [*net.parameters(), *decoder.parameters(), *head.parameters()],
        lr=0.001,
        weight_decay=0.01,
    )
    donor = torch.as_tensor(donor, dtype=torch.long)
    weight = torch.bincount(donor).float().reciprocal()[donor]
    indices = torch.multinomial(
        weight, steps * e.BATCH, replacement=True, generator=stream
    ).view(steps, -1)
    init = e.fingerprint(net)
    warm = None
    changed = 0
    for i, idx in enumerate(indices, 1):
        x = z[idx]
        hide = torch.rand(x.shape, generator=stream) < e.MASK
        student = net(x.masked_fill(hide, 0.0))
        recon = ((decoder(student) - x).square() * hide).sum() / hide.sum().clamp_min(1)
        with torch.no_grad():
            teacher = e.standardize(target(x))
            if shuffle and i > e.WARMUP:
                perm = unrelated(idx.numpy(), selection)
                teacher = teacher[perm]
                changed += len(perm)
        distance = 1 - F.cosine_similarity(e.standardize(head(student)), teacher).mean()
        loss = recon + (e.WEIGHT if i > e.WARMUP else 0.0) * distance
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for p, q in zip(target.parameters(), net.parameters(), strict=True):
                p.lerp_(q, 1 - e.EMA)
        if i == e.WARMUP:
            warm = e.fingerprint(net)
    net.eval()
    with torch.no_grad():
        center, transform, stats = e.whitening(
            torch.cat([net(x) for x in z.split(1024)])
        )
    stats.update(
        init_hash=init,
        warm_hash=warm,
        final_hash=e.fingerprint(net),
        seconds=time.perf_counter() - start,
        changed=changed,
    )
    return {
        "arm": "shuffled" if shuffle else "replay",
        "seed": seed,
        "n_genes": z.size(1),
        "steps": steps,
        "net": net.state_dict(),
        "center": center,
        "transform": transform,
        "diagnostics": stats,
    }


def run(inputs, enc, out, folds, seeds):
    torch.set_num_threads(1)
    for f in folds:
        train, digest = e.load_training(inputs, f)
        z = e.coordinates(
            *(torch.from_numpy(train[k]) for k in ("counts", "mean", "sd"))
        )
        for s in seeds:
            original = e.name(enc, f, "jepa", s)
            e.restore(original, digest, f, "jepa", s)
            ref = torch.load(original, weights_only=True, map_location="cpu")
            seed = 200000 + 100 * int(f) + s
            check(ref["seed"] == seed, "Unexpected seed")
            for shuffle in [False, True] if s == 0 else [True]:
                arm = "shuffled" if shuffle else "replay"
                path = e.name(out, f, arm, s)
                if path.is_file():
                    e.restore(path, digest, f, arm, s)
                    q = torch.load(path, weights_only=True, map_location="cpu")
                    check(
                        q["original_sha256"] == sha(original)
                        and q["source_sha256"] == sha(__file__),
                        "Mismatched replay",
                    )
                else:
                    q = replay(z, train["donor"], seed=seed, shuffle=shuffle)
                    q.update(
                        fold=f,
                        gan_seed=s,
                        training_sha256=digest,
                        original_sha256=sha(original),
                        source_sha256=sha(__file__),
                    )
                a, b = q["diagnostics"], ref["diagnostics"]
                check(
                    a["init_hash"] == b["init_hash"]
                    and a["warm_hash"] == b["warm_hash"],
                    "Warm-up differs",
                )
                check(
                    (a["final_hash"] != b["final_hash"]) == shuffle,
                    "Independent replay mismatch",
                )
                check(
                    a["changed"] == ((e.STEPS - e.WARMUP) * e.BATCH if shuffle else 0),
                    "Wrong number of shuffled targets",
                )
                if not shuffle:
                    for k in ("center", "transform"):
                        check(torch.equal(q[k], ref[k]), "Whitening replay mismatch")
                if not path.exists():
                    e.atomic_torch(q, path)
                print(
                    json.dumps(
                        {
                            "arm": arm,
                            "fold": f,
                            "seed": s,
                            "changed": a["changed"],
                            "seconds": a["seconds"],
                            "rank": a["effective_rank"],
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "enc", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--folds", nargs="+", default=["0", "1", "2"], choices=["0", "1", "2"]
    )
    p.add_argument(
        "--seeds", nargs="+", type=int, default=list(range(5)), choices=range(5)
    )
    run(**vars(p.parse_args()))
