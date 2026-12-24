"""Generate profiles from frozen checkpoints using training libraries only.

All arms receive the same stage-independent depth schedules and the same
particle-index seeds. No held-out expression is read by this module.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import encoder
import model as m
from prepare import HISTORICAL, PLAN, array_file, check, checked, log_counts, save, sha

HERE = Path(__file__).resolve().parent
CHUNK = 32
PER_BAG = 128
FINAL_BAGS = 512
EARLY_BAGS = 64
PROBE_SAMPLES = 512
ARCHIVE = "archived"


def checkpoints(release):
    n = m.N_STEPS[release]
    return n // 4, n // 2, n


def read_weights(archive, models, fold, arm, seed, step, train_hash):
    if arm == ARCHIVE:
        check(
            fold == HISTORICAL and m.RELEASE == m.ORIGINAL, "Unexpected archive context"
        )
        spec = json.loads(PLAN.read_text())
        row = spec["models"][seed]
        file = "final.pt" if step == 20000 else f"checkpoint{step:05d}.pt"
        path = archive / row["attempt"] / "fit" / file
        digest = json.loads((HERE / "archive_hashes.json").read_text())[
            f"{seed}-{step}"
        ]
        if step == 20000:
            check(row["checkpoint_SHA256"] == digest, "Archive digest")
        q = torch.load(checked(path, digest), map_location="cpu", weights_only=True)
        check(
            q["particlegan_version"] == m.ORIGINAL
            and q["seed"] == seed
            and q["fold"] == 0
            and q["completed_updates"] == q["policy"]["completed_steps"] == step
            and q["released_hyperparameters"] == spec["hyperparameters"],
            "Archive identity",
        )
        models = q["policy"]["models"]
        return models["generator"], models["prior"], digest
    folder = models / fold / f"{arm}-{seed}"
    report = json.loads((folder / "complete.json").read_text())
    path = folder / f"step-{step}.pt"
    digest = report["weights"][path.name]
    q = torch.load(checked(path, digest), map_location="cpu", weights_only=True)
    for key, value in [
        ("training_sha256", train_hash),
        ("arm", arm),
        ("fold", fold),
        ("version", m.RELEASE),
        ("seed", seed),
        ("steps", m.N_STEPS[m.RELEASE]),
    ]:
        check(q[key] == report[key] == value, f"Checkpoint metadata: {key}")
    check(q["step"] == step, "Step mismatch")
    return q["g"], q["prior"], digest


def reconstruct_models(weights, prior_state, device):
    r, opts = m.make_recipe(m.RELEASE)
    width = weights["log_theta"].numel()
    g = m.CountGenerator(torch.ones(width), torch.ones(width), zd=r.z_dim, zc=8)
    g.load_state_dict(weights, strict=True)
    prior = r.make_prior(**opts)
    # Both recipes register persistent reference moments before saving.
    # Recreate those slots and require the checkpoint to supply each value.
    r.apply_prior_policy(prior)
    prior.load_state_dict(prior_state, strict=True)
    return g.eval().requires_grad_(False).to(device), prior.eval().requires_grad_(False)


def classifier(data, train_hash, path):
    from bench_core import TypeClassifier

    torch.manual_seed(0)
    clf = TypeClassifier(50)
    if path.exists():
        q = torch.load(path, weights_only=True, map_location="cpu")
        check(q["training_sha256"] == train_hash, "Classifier provenance")
        clf.load_state_dict(q["state"])
    else:
        pcs = (
            ((log_counts(data["counts"]) - data["mean"]) / data["sd"])
            @ data["W"]
            / data["pc_sd"]
        )
        clf.fit(pcs, data["subtype"])
        encoder.atomic_torch(
            {"training_sha256": train_hash, "state": clf.state_dict()}, path
        )
    return clf.requires_grad_(False).eval()


def template(data, fold, n_bags):
    """The same independently seeded batches are prefixes at earlier steps."""
    by = [np.flatnonzero(data["donor"] == i) for i in range(len(data["stage"]))]
    libraries = data["counts"].sum(1)
    base = 90000 if fold == HISTORICAL else int(fold) * 10000
    plan = []
    check(n_bags % CHUNK == 0, "Uneven generation")
    for i in range(n_bags // CHUNK):
        seed = 24122026 + base + 19 * i
        rng = np.random.default_rng(seed)
        rows = [rng.choice(by[d], PER_BAG) for d in rng.integers(len(by), size=CHUNK)]
        plan.append((seed, torch.from_numpy(libraries[np.stack(rows)])))
    return plan


@torch.no_grad()
def generate(g, prior, clf, data, fold, step, device):
    n_bags = FINAL_BAGS if step == m.N_STEPS[m.RELEASE] else EARLY_BAGS
    plan = template(data, fold, n_bags)
    mean, sd, w, pc_sd = [
        torch.as_tensor(data[k], device=device) for k in ("mean", "sd", "W", "pc_sd")
    ]
    n_genes = len(mean)
    n = PER_BAG * CHUNK
    # Keep per-chunk statistics for Monte Carlo error, never as extra donors.
    chunks = torch.zeros((4, len(plan), n_genes), device=device)
    sq = torch.zeros_like(chunks)
    zero = torch.zeros_like(chunks)
    mix = torch.zeros((4, len(plan), 6), device=device)
    clec = int(np.flatnonzero(data["genes"] == "CLEC5A").item())
    clec_by_type = torch.zeros_like(mix)
    confidence = torch.zeros((4, len(plan)), device=device)
    example = torch.zeros((4, PROBE_SAMPLES, n_genes), device=device)
    for i, (seed, lib) in enumerate(plan):
        lib = lib.to(device)
        z, _ = prior.sample(CHUNK, generator=torch.Generator().manual_seed(seed + 1))
        z = z.to(device)
        for stage in range(4):
            c = torch.zeros((CHUNK, 7), device=device)
            c[:, 3] = stage / 3
            # Common random streams. Different rates can change the internal
            # rejection paths of gamma and Poisson samplers.
            if device.type == "cuda":
                torch.cuda.manual_seed(seed + 2)
            else:
                torch.manual_seed(seed + 2)
            cell_gen = torch.Generator(device=device).manual_seed(seed + 3)
            count_gen = torch.Generator(device=device).manual_seed(seed + 4)
            mu, theta = g.parameters_nb(z, c, PER_BAG, lib, cell_gen)
            rate = torch.distributions.Gamma(
                theta, theta / mu, validate_args=False
            ).rsample()
            counts = torch.poisson(rate, generator=count_gen).view(n, n_genes)
            torch._assert_async(
                ((counts >= 0) & torch.isfinite(counts)).all(), "Invalid count"
            )
            x = torch.log1p(counts * (1e4 / counts.sum(-1, keepdim=True).clamp_min(1)))
            chunks[stage, i] = x.mean(0)
            sq[stage, i] = x.square().mean(0)
            zero[stage, i] = (counts == 0).float().mean(0)
            prob = clf(((x - mean) / sd) @ w / pc_sd).softmax(1)
            conf, pred = prob.max(1)
            labels = torch.nn.functional.one_hot(pred, num_classes=6).float()
            mix[stage, i] = labels.mean(0)
            clec_by_type[stage, i] = (labels * x[:, clec : clec + 1]).sum(0)
            confidence[stage, i] = conf.mean()
            # One or more samples per bag, distributed over the entire fit.
            k = PROBE_SAMPLES // n_bags
            rows = x.reshape(CHUNK, PER_BAG, n_genes)[:, :k].reshape(-1, n_genes)
            example[stage, i * CHUNK * k : (i + 1) * CHUNK * k] = rows
    # Float64 aggregation after each chunk. Store cell probes privately.
    means = chunks.cpu().numpy().astype(np.float64)
    return {
        "profile": means.mean(1),
        "block_means": means,
        "second": sq.cpu().numpy().mean(1, dtype=np.float64),
        "zero": zero.cpu().numpy().mean(1, dtype=np.float64),
        "mixture": mix.cpu().numpy().mean(1, dtype=np.float64),
        "clec_sums": clec_by_type.cpu().numpy().sum(1, dtype=np.float64),
        "confidence": confidence.cpu().numpy().mean(1, dtype=np.float64),
        "probe": example.cpu().numpy(),
        "cells_per_stage": np.array(n_bags * PER_BAG),
    }


def predict(args):
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(0.05, device)
    for fold in args.folds:
        expected = m.ORIGINAL if fold == HISTORICAL else m.CURRENT
        check(m.RELEASE == expected, f"Install ParticleGAN {expected}")
        data, digest = encoder.load_training(args.inputs, fold)
        clf_path = args.out / fold / "classifier.pt"
        clf = classifier(data, digest, clf_path).to(device)
        for seed in args.seeds:
            for arm in args.arms:
                if (
                    args.ready
                    and arm != ARCHIVE
                    and not (
                        args.models / fold / f"{arm}-{seed}" / "complete.json"
                    ).exists()
                ):
                    continue
                for step in args.steps or checkpoints(expected):
                    check(step in checkpoints(expected), "Unexpected checkpoint")
                    dest = args.out / fold / f"{arm}-{seed}-{step}.npz"
                    weights, prior_state, file_hash = read_weights(
                        args.archive, args.models, fold, arm, seed, step, digest
                    )
                    if dest.exists():
                        meta = array_file(dest)
                        check(
                            meta["checkpoint"] == file_hash
                            and meta["training"] == digest
                            and meta["predictor"] == sha(__file__)
                            and meta["device"] == str(device)
                            and meta["classifier"] == sha(clf_path),
                            "Prediction provenance",
                        )
                        continue
                    start = time.perf_counter()
                    g, prior = reconstruct_models(weights, prior_state, device)
                    result = generate(g, prior, clf, data, fold, step, device)
                    check(
                        all(np.isfinite(a).all() for a in result.values()),
                        "Non-finite samples",
                    )
                    result.update(
                        checkpoint=file_hash,
                        training=digest,
                        predictor=sha(__file__),
                        classifier=sha(clf_path),
                        device=str(device),
                        arm=arm,
                        seed=seed,
                        fold=fold,
                        step=step,
                        version=expected,
                    )
                    result_hash = save(dest, result)
                    print(
                        json.dumps(
                            {
                                "file": dest.name,
                                "fold": fold,
                                "seconds": time.perf_counter() - start,
                                "sha256": result_hash,
                                "n": int(result["cells_per_stage"]) * 4,
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "models", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--folds", nargs="+", choices=["original", "0", "1", "2"], required=True
    )
    p.add_argument("--arms", nargs="+", choices=[*m.ARMS, ARCHIVE], required=True)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=m.SEEDS, default=list(m.SEEDS)
    )
    p.add_argument("--steps", type=int, nargs="+")
    p.add_argument(
        "--ready", action="store_true", help="Run only for completed training jobs"
    )
    predict(p.parse_args())
