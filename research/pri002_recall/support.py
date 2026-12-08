"""Check which held baseline profiles lie inside the training arms' observed ranges."""

import argparse
from pathlib import Path

import pandas as pd
from scipy.spatial import Delaunay
from visits import ARMS, FEATURES, load_visits, output, training


def support(cache, write):
    d = load_visits(cache)
    parts = []
    for fold in range(3):
        held = d.loc[d.fold.eq(fold), ["arm", "number", "fold", *FEATURES]].copy()
        for arm in ARMS:
            raw, _ = training(d, fold, arm)
            hull = Delaunay(raw[:, :2])
            held[f"inside_{arm}"] = (
                hull.find_simplex(held[FEATURES].to_numpy(), tol=1e-9) >= 0
            )
        parts.append(held)
    out = pd.concat(parts).sort_values(["arm", "number"])
    output(out, "support.csv", write)
    print(out.groupby(["inside_active", "inside_placebo"]).size().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    support(a.cache, a.write)
