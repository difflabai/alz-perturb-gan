"""Arithmetic diagnostic for one v17 operation. Never changes the fitted primary runs."""

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from particlegan._unified_v17 import prior
from scipy.special import softmax

from comparison import COMP, FRACTIONS, SEEDS, output, read, sha, verify, weights
from propose_mixes import propose, spec

PRIOR = "d96e93c9b12450089b8dfb74da1646a2a8951dfd8ed8463c43ad86027017966b"


def exact(v, w):
    if (
        v.shape != (64, 16, 16)
        or v.dtype != torch.float32
        or not torch.isfinite(v).all()
    ):
        raise ValueError("Unexpected matrix")
    a = v.double()
    G = a @ a.transpose(-1, -2)
    G = (G + G.transpose(-1, -2)) / 2
    I = torch.eye(16, dtype=a.dtype, device=a.device)
    regular = G + 0.001 * I
    L = torch.linalg.cholesky(regular)
    logdet = 2 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    distance = (
        (G.diagonal(dim1=-2, dim2=-1).sum(-1) - logdet) / 16 - 1 + math.log1p(0.001)
    )
    penalty = 18 * (w.double() * (torch.sqrt(1 + distance.clamp_min(0) / 2) - 1)).mean()
    with torch.no_grad():
        deviation = torch.linalg.matrix_norm(G - I, ord="fro") / 4
        size = torch.maximum(deviation, torch.sqrt(2 * distance.clamp_min(0)))
    if not (torch.isfinite(penalty) and torch.isfinite(size).all()):
        raise ValueError("Numerics")
    return penalty.float(), size.float(), regular.detach()


def diagnostic(log):
    original = prior._whitened_burg_pullback_v17

    def guarded(*args, **kw):
        try:
            return original(*args, **kw)
        except torch.linalg.LinAlgError as exc:
            op = [
                f
                for f, _ in traceback.walk_tb(exc.__traceback__)
                if f.f_code is original.__code__
            ]
            if len(op) != 1 or "cholesky" not in str(exc):
                raise
            info = op[0].f_locals
            if "gram" not in info or "whitened" not in info:
                raise
            result, err, m = exact(info["whitened"], info["w_sub"])
            saved = info["gram"].detach() + 0.001 * torch.eye(16)
            index = torch.where(torch.linalg.cholesky_ex(saved).info != 0)[0]
            if not len(index):
                raise ValueError("Unrelated error") from exc
            frame = sys._getframe()
            while frame and frame.f_code is not propose.__code__:
                frame = frame.f_back
            if frame is None:
                raise ValueError("Outside experiment") from exc
            log.append(
                {
                    "step": int(frame.f_locals["step"]),
                    "indices": index.tolist(),
                    "saved_min": float(
                        torch.linalg.eigvalsh(saved[index].double()).min()
                    ),
                    "recomputed_min": float(torch.linalg.eigvalsh(m[index]).min()),
                }
            )
            return result, err

    return patch.object(prior, "_whitened_burg_pullback_v17", guarded)


def run(f, s, check):
    q = read(f"estimates_{f}.csv.gz")
    a = read(f"proposals_{f}_{s}.csv.gz")
    dev = q[q.role.eq("development")]
    x, y, w = dev[COMP].to_numpy(), dev.direct.to_numpy(), weights(dev)
    initial = a[a.method.eq("Initial")].sort_values("error", kind="stable").head(24)
    top = initial[COMP].to_numpy()
    log = []
    rows = []
    before = json.loads(Path(f"run_{f}_{s}.json").read_text())["failure"]
    with diagnostic(log):
        for step, mix in propose(top, s):
            old = a[a.method.eq("ParticleGAN") & a.step.eq(step)]
            if len(old):
                np.testing.assert_array_equal(mix, old[COMP].to_numpy())
            loss = np.average(
                (x @ softmax(4 * mix, axis=1).T - y[:, None]) ** 2, axis=0, weights=w
            )
            rows.append(
                pd.DataFrame(mix, columns=COMP).assign(
                    step=step,
                    index=np.arange(len(mix)),
                    error=loss,
                    selected=(np.arange(len(mix)) == np.argmin(loss)).astype(int),
                    seed=s,
                    percent=f,
                    method="Precision check",
                )
            )
    if bool(log) != bool(before) or (
        log and before[0] != f"Numerical failure at step {log[0]['step']}"
    ):
        raise ValueError("Unexpected first failure")
    file = Path(f"precision_{f}_{s}.json")
    msg = json.dumps(log, indent=2) + "\n"
    if check:
        if file.read_text() != msg:
            raise ValueError("Changed arithmetic")
    else:
        file.write_text(msg)
    output(f"diagnostic_{f}_{s}.csv.gz", pd.concat(rows), check)
    print(f, s, len(log), "recomputed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--percent", type=int, choices=FRACTIONS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    verify("TRAINING.sha256")
    if (
        spec()["release"] != "0.19.0"
        or sha(prior.__file__) != PRIOR
        or os.environ.get("MKL_CBWR") != "COMPATIBLE"
    ):
        raise ValueError("Changed engine")
    for f in reversed(FRACTIONS) if args.percent is None else [args.percent]:
        for seed in SEEDS if args.seed is None else [args.seed]:
            run(f, seed, args.check)
