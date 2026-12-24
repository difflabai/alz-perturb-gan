"""Train on only the registered donors. No outcome data in the training API."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

import encoder
import hybrid
import model as m
from prepare import HISTORICAL, check, sha


def run(args):
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(0.05, device)
    expected = m.ORIGINAL if args.fold == HISTORICAL else m.CURRENT
    check(m.RELEASE == expected, f"Need ParticleGAN {expected}")
    total = m.N_STEPS[expected]
    n = args.timing or total
    check(0 < n <= total, "Invalid run length")
    data, digest = encoder.load_training(args.inputs, args.fold)
    for s in args.seeds:
        for arm in args.arms:
            tag = {
                "fold": args.fold,
                "version": m.RELEASE,
                "arm": arm,
                "seed": s,
                "training_sha256": digest,
                "steps": n,
                "device": str(device),
                "split_compute": args.split_compute,
                "cells_per_bag": m.CELLS[expected],
                "bags": m.BAGS[expected],
                "torch_version": str(torch.__version__),
            }
            dst = args.out / args.fold / f"{arm}-{s}"
            if args.timing:
                dst = args.out / "timing" / args.fold / f"{arm}-{s}"
            dst.mkdir(mode=0o700, parents=True, exist_ok=True)
            net = None
            if arm in ("jepa", "recon"):
                path = encoder.name(args.enc, args.fold, arm, s)
                net = encoder.restore(path, digest, args.fold, arm, s)
                tag["encoder_sha256"] = sha(path)
            if (dst / "complete.json").exists() and not args.timing:
                done = json.loads((dst / "complete.json").read_text())
                check(
                    all(done[k] == v for k, v in tag.items())
                    and all(sha(dst / k) == v for k, v in done["weights"].items()),
                    "Fit conflict",
                )
                continue
            source = {
                Path(p).name: sha(p)
                for p in (__file__, m.__file__, encoder.__file__, hybrid.__file__)
            }
            obs = (hybrid.SplitObservations if args.split_compute else m.Observations)(
                data, arm, device, net
            )
            net_hash = encoder.fingerprint(net) if net is not None else None
            f = m.Fit(obs, args.fold, s)
            print(json.dumps(dict(event="started", **tag)), flush=True)
            weights, history = {}, []
            start = time.perf_counter()
            for step in range(1, n + 1):
                d, g = f.step()
                if step == 1:
                    grad = f.gradients()
                if step in (1, 10, 100, n, n // 4, n // 2) or step % 250 == 0:
                    d, g = float(d), float(g)
                    check(math.isfinite(d) and math.isfinite(g), "Non-finite loss")
                    row = {
                        "step": step,
                        "seconds": time.perf_counter() - start,
                        "d": d,
                        "g": g,
                    }
                    history.append(row)
                    print(json.dumps(row), flush=True)
                if step in (total // 4, total // 2, total) and not args.timing:
                    path = dst / f"step-{step}.pt"
                    q = f.state()
                    check(
                        all(
                            (
                                torch.isfinite(t).all()
                                if torch.is_tensor(t)
                                else bool(json.dumps(t, allow_nan=False))
                            )
                            for obj in q.values()
                            for t in obj.values()
                        ),
                        "Non-finite state",
                    )
                    encoder.atomic_torch(dict(**tag, step=step, **q), path)
                    weights[path.name] = sha(path)
            if net is not None:
                check(
                    net_hash == encoder.fingerprint(net)
                    and all(p.grad is None for p in net.parameters()),
                    "Frozen encoder changed",
                )
            report = dict(
                **tag,
                initial=f.initial,
                gradients=grad,
                encoder_state=net_hash,
                source=source,
                weights=weights,
                curve=history,
                seconds=time.perf_counter() - start,
                peak_mib=(
                    torch.cuda.max_memory_allocated(device) / 2**20
                    if device.type == "cuda"
                    else 0
                ),
            )
            tmp = dst / "receipt.partial"
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(dst / "complete.json")
            print(
                json.dumps(
                    dict(
                        event="finished",
                        **tag,
                        seconds=report["seconds"],
                        peak_mib=report["peak_mib"],
                        gradients=grad,
                    )
                ),
                flush=True,
            )
            del f, obs, net
            import gc

            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "enc", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--fold", required=True, choices=["original", "0", "1", "2"])
    p.add_argument("--arms", nargs="+", choices=m.ARMS, required=True)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=m.SEEDS, default=list(m.SEEDS)
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--split-compute", action="store_true")
    p.add_argument("--timing", type=int)
    run(p.parse_args())
