"""Evaluate complete donor units and export expression contrasts for the paired drug readout."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from inputs import external, spaces
from scipy.spatial.distance import cdist

from v17 import HERE, SEEDS, STEPS, configuration, output, replay


def norm(x):
    if not np.isfinite(x).all() or np.linalg.norm(x) < 1e-12:
        raise ValueError("Invalid reference direction")
    return x / np.linalg.norm(x)


def observed(pc, labels, groups, k):
    take = labels == k
    _, inverse, counts = np.unique(
        groups[take], return_inverse=True, return_counts=True
    )
    weights = 1 / (len(counts) * counts[inverse])
    assert len(counts) > 0 and np.isclose(weights.sum(), 1)
    return pc[take].astype(float), weights


def empirical(pc, labels, donor):
    return [observed(pc, labels, donor, k) for k in (0, 1)]


def mix(pair):
    return np.vstack([x for x, w in pair]), np.concatenate([w / 2 for x, w in pair])


def centers(pair):
    return np.stack([w @ x for x, w in pair])


def measure(real, predicted):
    """Energy score for two discrete distributions, with each group equally important."""
    truth = centers(real)
    estimate = centers(predicted)
    delta = estimate[1] - estimate[0]
    actual = truth[1] - truth[0]
    cos = norm(delta) @ norm(actual) if np.linalg.norm(delta) > 1e-10 else np.nan
    error = np.linalg.norm(delta - actual)
    energy = []
    wrong = []
    for k, (x, w) in enumerate(real):
        for j, (z, p) in enumerate(predicted):
            # Average energy score E|Z-x| - 0.5 E|Z-Z'| over observations. Lower is better.
            score = w @ cdist(x, z) @ p - 0.5 * (p @ cdist(z, z) @ p)
            (energy if j == k else wrong).append(score)
    return {
        "energy": np.mean(energy),
        "swapped_minus_assigned": np.mean(wrong) - np.mean(energy),
        "mean_error": np.linalg.norm(estimate - truth, axis=1).mean(),
        "contrast_error": error,
        "contrast_cosine": cos,
        "predicted_size": np.linalg.norm(delta),
        "observed_size": np.linalg.norm(actual),
    }


def supports(space):
    idx = np.isin(space.donor, space.train)
    pair = empirical(space.coord[idx], space.labels[idx], space.donor[idx])
    yield "pooled", 0, 0, [mix(pair)] * 2
    yield "empirical", 0, 0, pair
    for seed in SEEDS:
        with np.load(output(space, seed)) as state:
            assert state["training_sha256"].item() == space.signature()
            assert int(state["seed"]) == seed
            replay(state)
            for step in STEPS:
                points = state[f"support_{step}"].astype(float)
                yield (
                    "unified_v17",
                    seed,
                    step,
                    [(x, np.repeat(1 / len(x), len(x))) for x in points],
                )


def directions(folder):
    cols = {}
    detailed = []
    covered = []
    for space in spaces(folder):
        space.validate()
        test = np.isin(space.donor, space.test)
        panels = [
            ("held_out", space.coord[test], space.labels[test], space.donor[test]),
            *external(folder, space),
        ]
        for name, x, y, donor in panels:
            for k in (0, 1):
                covered.append(
                    {
                        "fold": space.name,
                        "cohort": name,
                        "group": k,
                        "observations": int((y == k).sum()),
                        "units": len(set(donor[y == k])),
                    }
                )
        for method, seed, step, pred in supports(space):
            direction = centers(pred)
            if method == "empirical" or step == STEPS[-1]:
                key = (
                    space.name
                    + "-"
                    + ("empirical" if method == "empirical" else str(seed))
                )
                cols[key] = pd.Series(
                    norm(space.dual @ (direction[1] - direction[0])), index=space.genes
                )
            for name, x, y, donor in panels:
                target = empirical(x, y, donor)
                detailed.append(
                    {
                        "fold": space.name,
                        "cohort": name,
                        "method": method,
                        "seed": seed,
                        "updates": step,
                        **measure(target, pred),
                    }
                )
    vectors = pd.DataFrame(cols).fillna(0).sort_index()
    return (
        vectors.rename_axis("gene").reset_index(),
        pd.DataFrame(detailed),
        pd.DataFrame(covered),
    )


def weights(directions, fold=None):
    """Average unit gene directions within a fold or, for external drug prompts, across folds."""
    x = directions.set_index("gene")
    if fold is not None:
        x = x[[k for k in x if k.startswith(fold + "-")]]
    empirical = x.filter(regex=r"-empirical$")
    model = x.filter(regex=r"-(22|251)$")
    assert len(empirical.columns) == (3 if fold is None else 1)
    assert len(model.columns) == 2 * len(empirical.columns)
    return {"empirical": empirical.mean(axis=1), "v17": model.mean(axis=1)}


def tables(folder):
    torch.set_num_threads(1)
    configuration()
    vec, detailed, n = directions(folder)
    overview = (
        detailed.groupby(["cohort", "method", "updates"], sort=False)[
            [
                "energy",
                "swapped_minus_assigned",
                "mean_error",
                "contrast_error",
                "contrast_cosine",
                "predicted_size",
                "observed_size",
            ]
        ]
        .mean()
        .reset_index()
    )
    return {
        "directions": vec,
        "diagnostics": detailed,
        "learning": overview,
        "coverage": n,
    }


def report(result, write):
    for name, df in result.items():
        dest = HERE / (name + ".csv")
        if write:
            df.to_csv(dest, index=False, float_format="%.10g")
        else:
            pd.testing.assert_frame_equal(
                df, pd.read_csv(dest), check_dtype=False, rtol=1e-6, atol=1e-7
            )
        print(name, len(df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    report(tables(args.data), args.write)
