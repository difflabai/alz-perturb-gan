"""Freeze a medication screen. This program never loads a laboratory outcome."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import screen as s
from populations import ARCHIVE, populations

SCALES = [s.ALPHA, s.ALPHA / 2, 2 * s.ALPHA, -s.ALPHA, 0]
PHASE1 = s.HERE / "predicted"
PHASE2 = s.HERE / "measured"


def order(values):
    """Larger gain first. Break 9-decimal ties by the complete parent key."""
    values = values.round(9).sort_index()
    if not np.isfinite(values).all() or not values.index.is_unique:
        raise ValueError("Invalid ranks")
    return values.rank(ascending=False, method="first").astype(int)


def select(panel, estimates, folder, check):
    table = panel[
        [
            "medicine",
            "external_id",
            "family",
            "um",
            "lowest",
            "highest",
            "lines",
            "peak_um",
            "peak_screen",
        ]
    ].copy()
    if not table.index.equals(estimates.index):
        raise ValueError("Panel order")
    methods = [m for m in s.METHODS if m in estimates]
    for m in estimates:
        table[m] = estimates[m].round(9)
        table[m + "_rank"] = order(estimates[m])
    for label, n in s.RUNS.items():
        use = table if label == "screen" else table[table.peak_screen]
        lists = {
            s.METHODS[m]: list(use.nsmallest(n, m + "_rank").index) for m in methods
        }
        if any(len(set(keys)) != n for keys in lists.values()):
            raise ValueError("Incomplete nominations")
        s.save(folder / (label + "_picks.json"), lists, check)
    ranked = table.sort_values("particles_rank").reset_index()
    s.save(folder / "ranks.csv", ranked, check)
    return ranked


def summarize(runs, panel, folder, check=False):
    measured = folder == PHASE2
    names = list(s.METHODS) + ["small", "large"]
    if measured:
        names.remove("nearest")
    estimates = {}
    if set(runs.method) != set(names):
        raise ValueError("Incomplete methods")
    for name in names:
        a = runs[runs.method.eq(name)]
        n = s.N_FOLDS * (
            1
            if name in ("observations", "mean", "projection", "nearest")
            else len(s.SEEDS)
        )
        if a.duplicated(["fold", "seed", "key"]).any() or len(a) != n * len(panel):
            raise ValueError("Incomplete run")
        grid = a.pivot(index="key", columns=["fold", "seed"], values="gain").loc[
            panel.index
        ]
        if grid.shape != (len(panel), n) or not np.isfinite(grid).all().all():
            raise ValueError("Incomplete grid")
        estimates[name] = grid.mean(axis=1)
    return select(panel, pd.DataFrame(estimates), folder, check)


def simulation(guesses, source, cache, panel):
    rows, audit = [], []
    base = guesses["ridge"]
    if any(
        not x.index.equals(panel.index) or not x.columns.equals(base.columns)
        for x in guesses.values()
    ):
        raise ValueError("RNA order")
    genes = None
    for fold, keep, direct, projected, particles, files, counts in populations(
        base.columns, source, cache
    ):
        if genes is None:
            genes = keep
        elif not genes.equals(keep):
            raise ValueError("Mismatched genes")
        unit = s.unit(base[keep].to_numpy())
        gap = direct.gap()
        if not np.isfinite(gap) or gap <= 0:
            raise ValueError("No measured contrast")

        def append(method, values, seed=0, fold=fold):
            rows.append(
                pd.DataFrame(
                    {
                        "key": panel.index,
                        "fold": fold,
                        "seed": seed,
                        "method": method,
                        "gain": np.round(values, 12),
                    }
                )
            )

        for method, cloud in (
            ("mean", direct.means()),
            ("observations", direct),
            ("projection", projected),
        ):
            _distance, val = cloud.gains(unit, [gap * s.ALPHA])
            append(method, val[0])
        if "nearest" in guesses:
            near = s.unit(guesses["nearest"][keep].to_numpy())
            append("nearest", direct.means().gains(near, [gap * s.ALPHA])[1][0])
        for seed, cloud in particles.items():
            start, values = cloud.gains(unit, [gap * fraction for fraction in SCALES])
            for method, value in zip(
                ["particles", "small", "large", "reverse"], values[:-1], strict=True
            ):
                append(method, value, seed)
            np.testing.assert_allclose(values[-1], 0, atol=1e-9)
            append("centers", cloud.means().gains(unit, [gap * s.ALPHA])[1][0], seed)
            audit.append(
                {
                    "fold": fold,
                    "seed": seed,
                    "group0": counts[0],
                    "group1": counts[1],
                    "genes": len(keep),
                    "particles_per_label": len(cloud.start),
                    "training_gap": gap,
                    "start_distance": start,
                    "step": gap * s.ALPHA,
                    "zero_max_abs_gain": max(abs(values[-1])),
                    "model_sha256": files[seed],
                }
            )
    return (
        pd.concat(rows, ignore_index=True),
        pd.DataFrame(audit),
        pd.DataFrame({"gene": genes}),
    )


def inputs():
    files = [
        s.HERE / p for p in ("screen.py", "populations.py", "simulate.py", "PLAN.md")
    ] + [s.PANEL / p for p in ("compounds.csv", "amounts.csv", "vectors.csv.gz")]
    files += [
        s.BASE / p
        for p in (
            "extended/enrolled.csv",
            "extended/products.csv",
            "repurpose/products.csv",
            "repurpose/freeze.json",
        )
    ]
    files += [
        s.V17 / p
        for p in (
            "v17.py",
            "context_data.py",
            "reconstruct.py",
            "formulation_check/profiles.json",
        )
    ]
    if not s.BONE:
        files.append(s.PANEL / "identity.csv")
    files += [
        s.V17 / p
        for p in {
            "alz": ["shared_data.py", "age_fit.py", "shared/inputs.json"],
            "copd": ["lung_data.py", "lung/inputs.json"],
            "osteo": ["formation_fit.py", "formation/profile_map.csv.gz"],
        }[s.STUDY]
    ]
    return {str(p.relative_to(s.BASE)): s.sha(p) for p in files}


def lock(folder, hashes, check=False):
    artifacts = [
        "models.csv",
        "genes.csv",
        "runs.csv.gz",
        "ranks.csv",
        "screen_picks.json",
        "peak_picks.json",
    ]
    if folder == PHASE1:
        artifacts.append("split.csv")
    receipt = {
        "study": s.STUDY,
        "recipe": s.RECIPE,
        "trained_on": "0.19.1",
        "inference_stack": {
            p: version(p)
            for p in (
                "particlegan",
                "numpy",
                "pandas",
                "torch",
                "rdkit",
                "scipy",
                "scikit-learn",
            )
        },
        "model_archive": str(ARCHIVE.relative_to(s.BASE)),
        "inputs": inputs(),
        "profiles": hashes,
        "outputs": {name: s.sha(folder / name) for name in artifacts},
    }
    s.save(folder / "lock.json", receipt, check)


def verify(folder):
    receipt = json.loads((folder / "lock.json").read_text())
    if receipt["inputs"] != inputs() or any(
        s.sha(folder / k) != v for k, v in receipt["outputs"].items()
    ):
        raise ValueError("Changed inputs, code or results since the lock")
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "phase", choices=("predict", "measured", "check-predictions", "check-measured")
    )
    ap.add_argument("--source", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    train, panel, split = s.rows()
    measured = "measured" in args.phase
    folder = PHASE2 if measured else PHASE1
    if measured or args.phase.startswith("check-"):
        verify(PHASE1)
    if measured:
        guesses = {"ridge": s.vectors(panel.index)}
        hashes = {"observed": s.signature(guesses["ridge"])}
    else:
        guesses = s.forecasts(train, panel)
        hashes = {m: s.signature(df) for m, df in guesses.items()}
        s.save(
            PHASE1 / "split.csv",
            split.reset_index(),
            args.check or args.phase.startswith("check-"),
        )
    if args.phase.startswith("check-"):
        if hashes != verify(folder)["profiles"]:
            raise ValueError("Changed chemical forecast")
    else:
        if not args.source or not args.cache:
            ap.error("Provide --source and --cache to rerun the tissue models")
        runs, audit, genes = simulation(guesses, args.source, args.cache, panel)
        for label, df in (
            ("models.csv", audit),
            ("genes.csv", genes),
            ("runs.csv.gz", runs),
        ):
            s.save(folder / label, df, args.check)
    # Re-read the published aggregates so the public replay uses the same precision.
    checking = args.check or args.phase.startswith("check-")
    ranked = summarize(s.read(folder / "runs.csv.gz"), panel, folder, checking)
    lock(folder, hashes, checking)
    print(
        s.STUDY,
        len(panel),
        "medicines",
        s.N_FOLDS * len(s.SEEDS),
        "models",
        folder.name,
    )
    print(
        ranked.head(5)[
            ["medicine", "particles", "mean_rank", "reverse_rank"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
