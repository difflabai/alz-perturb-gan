"""Audit the original recall model using baseline memory measurements alone."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

# isort: split
from cohort import HERE, table

OLD = HERE.parent / "pri002_recall"
sys.path.insert(0, str(OLD))
from visits import ARMS, FEATURES, load_visits, training


def coverage(cache, write):
    d = load_visits(cache)
    rows = []
    for fold in range(3):
        held = d[d.fold == fold]
        q = held[FEATURES].to_numpy()
        for arm in ARMS:
            raw, meta = training(d, fold, arm)
            inside_obs = Delaunay(raw[:, :2]).find_simplex(q, tol=1e-9) >= 0
            for seed in (22, 251):
                for variant in ("primary", "challenger"):
                    path = OLD / "weights" / f"{arm}-fold{fold}-{variant}-{seed}.npz"
                    with np.load(path) as a:
                        for key, expected in meta.items():
                            np.testing.assert_array_equal(a[key], expected)
                        for step in (750, 1500, 3000):
                            cloud = (
                                a[f"draws_{step}"][:, :2].astype(float) * a["sd"][:2]
                                + a["mean"][:2]
                            )
                            inside_box = (
                                (q >= cloud.min(axis=0)) & (q <= cloud.max(axis=0))
                            ).all(axis=1)
                            inside_hull = Delaunay(cloud).find_simplex(q, tol=1e-9) >= 0
                            for (_, p), obs, box, hull in zip(
                                held.iterrows(), inside_obs, inside_box, inside_hull
                            ):
                                rows.append(
                                    {
                                        "assigned": p.arm,
                                        "participant": p.number,
                                        "fold": fold,
                                        "condition": arm,
                                        "variant": variant,
                                        "seed": seed,
                                        "step": step,
                                        "inside_training": obs,
                                        "inside_generated_box": box,
                                        "inside_generated_hull": hull,
                                    }
                                )
    table("recall_coverage.csv", pd.DataFrame(rows), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    coverage(a.cache, a.write)
