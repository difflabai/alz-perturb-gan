"""Refit the donor-held-out ParticleGAN study and check every saved prediction.

Fresh training is in memory. Each field must match the published model before
we report its held-out results. No weights or participant records are published
or changed by this command.
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/treatment/current_v17"
SOURCE = ROOT / "data"
RELEASE = "0.19.0"
RECIPES = ("unified_v21", "unified_v17")
SEEDS = (22, 251)


def add_options(parser):
    parser.add_argument(
        "--source",
        type=Path,
        help=f"Folder of processed study inputs (default {SOURCE})",
    )
    parser.add_argument(
        "--recipe",
        choices=RECIPES,
        help=f"Recipe for both groups in each update (default {RECIPES[0]})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Simultaneous refits (default 2). Each seed uses one CPU thread.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check the published locks and predictions without donor data or refitting",
    )


def invoke(*args, capture=False):
    # Each process initializes the library after its thread limits are set.
    env = os.environ.copy()
    env.pop("MKL_CBWR", None)
    env.pop("PYTHONOPTIMIZE", None)
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    return subprocess.run(
        [sys.executable, "-B", *args],
        cwd=STUDY,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )


def summary(arm):
    # The full output of label_score has already been checked byte for byte.
    with (STUDY / "labels/tests.csv").open(encoding="utf-8") as f:
        checks = [r for r in csv.DictReader(f) if r["method"] == arm]
    if not checks or any(r["passes"] not in ("True", "False") for r in checks):
        raise ValueError("Missing comparison")
    for row in checks:
        if row["reference"] == "empirical":
            print(
                f"{row['cohort']} {row['metric']} (lower is better)  "
                f"model {float(row['model_error']):.4f}  measured {float(row['reference_error']):.4f}"
            )
    print(
        "Passed every comparison against the five alternatives?",
        "yes" if all(r["passes"] == "True" for r in checks) else "no",
    )
    print(
        "These are expression measurements. See research/treatment/current_v17/LABELS.md for limits."
    )


def run(args):
    workers = 2 if args.workers is None else args.workers
    recipe = args.recipe or RECIPES[0]
    if sys.flags.optimize:
        raise ValueError("Study checks require assertions")
    if workers < 1:
        raise ValueError("Use a positive number of workers")
    if version("particlegan") != RELEASE:
        raise RuntimeError(
            f"Install ParticleGAN {RELEASE} from research/treatment/requirements.txt"
        )
    arm = recipe.removeprefix("unified_") + "-mixed"
    print(
        f"ParticleGAN {RELEASE}   {recipe}   32 draws per group per update",
        flush=True,
    )
    invoke("label_lock.py", "--lock", "--check")
    if args.verify_only:
        print("Checked the archived models. No new training or outcome comparison.")
        return

    source = (args.source or SOURCE).resolve(strict=True)
    if not source.is_dir():
        raise NotADirectoryError(source)
    with tempfile.TemporaryDirectory(prefix="study-refit-") as work:
        invoke("refit_inputs.py", "current_v17", source, work)

        def refit(seed):
            invoke(
                "label_lock.py",
                "--cache",
                work,
                "--arm",
                arm,
                "--seed",
                str(seed),
                "--check",
            )

        with ThreadPoolExecutor(max_workers=min(workers, len(SEEDS))) as pool:
            list(pool.map(refit, SEEDS))
        print(
            "Matched all saved arrays from both seeds on all three donor splits.",
            flush=True,
        )
        invoke("label_score.py", work, source, "--check", capture=True)
    summary(arm)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_options(cli)
    run(cli.parse_args())
