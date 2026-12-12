"""Inspect the stability of the unexpectedly strong intermediate joint readout."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from anticipate import PANEL, project
from holdout import forecasts
from sea_data import REGIONS, SUBSETS, get_data, study
from signal_test import pair_corr
from trajectories import adjustment, people
from vascular_model import HERE, SEEDS, inputs, predictions, save, space


def individual(folder):
    meta, x = inputs(folder)
    cells = x["microglia"]
    rows = []
    for i in range(3):
        s = space(cells, meta, i)
        for seed in SEEDS:
            single = predictions(s, HERE, seed)
            # Repeat within the projection routine to get exactly one seed's direction.
            for name, step, change in project(s, cells, [single] * len(SEEDS)):
                if step:
                    rows.append(
                        {
                            "fold": i,
                            "seed": seed,
                            "method": name,
                            "step": step,
                            **dict(zip(PANEL, change, strict=True)),
                        }
                    )
    return pd.DataFrame(rows)


def consensus(u, expected):
    whole = u[PANEL].mean().to_numpy()
    np.testing.assert_allclose(whole, expected, atol=1e-12)
    yield "all", whole
    for seed in SEEDS:
        yield f"seed {seed}", u.loc[u.seed == seed, PANEL].mean().to_numpy()
    for k in range(3):
        yield f"omit fold {k}", u.loc[u.fold != k, PANEL].mean().to_numpy()
    for _, row in u.iterrows():
        yield f"fold {row.fold} seed {row.seed}", row[PANEL].to_numpy(float)


def run(folder, write):
    seattle = folder / "sea"
    get_data(seattle)
    data = study(seattle)
    visits = people(pd.read_excel(seattle / "cognition.xlsx"))
    previous = forecasts().set_index(["method", "step"])[PANEL]
    control = previous.loc[("direct", 0)].to_numpy()
    rows = []
    for (method, step), u in individual(folder).groupby(["method", "step"]):
        expected = previous.loc[(method, step)].to_numpy()
        final = previous.loc[(method, 3000)].to_numpy()
        for slice_id, v in consensus(u, expected):
            length = np.linalg.norm(v)
            if length == 0:
                raise ValueError("No direction")

            def cosine(z, v=v, length=length):
                return float(v @ z / length / np.linalg.norm(z))

            row = {
                "method": method,
                "step": step,
                "subset": slice_id,
                "length": length,
                "relative_length": length / np.linalg.norm(control),
                "vs_pooled": cosine(expected),
                "vs_direct": cosine(control),
                "vs_final": cosine(final),
            }
            for region in REGIONS:
                meta, x = data[region][SUBSETS[0]]
                idx = meta.index.intersection(visits.index)
                y = visits.loc[idx, ["memory", "executive"]].to_numpy()
                score = x.loc[idx, PANEL].to_numpy() @ v[:, None] / length
                r = pair_corr(score, y, adjustment(meta.loc[idx]))[0]
                row[region + "_memory"] = r[0]
                row[region + "_executive"] = r[1]
            rows.append(row)
    result = pd.DataFrame(rows)
    save("stability.csv", result, write)
    print(result[~result.subset.str.startswith("fold")].round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(a.folder, a.write)
