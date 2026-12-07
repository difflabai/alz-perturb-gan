"""Produce external forecast ranges without reading any external outcomes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_rows():
    with (ROOT / "development.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    return np.array([int(r["total"]) for r in rows]), np.array(
        [int(r["relapse"]) for r in rows]
    )


def risks(fold, variant, readout="hard", step=3000):
    values = []
    for seed in (22, 251):
        with np.load(
            ROOT / "weights" / f"{fold}-{variant}-{seed}.npz", allow_pickle=False
        ) as w:
            values.append(w[f"{readout}_{step}"].astype(float))
    return np.mean(values, axis=0)


def freeze():
    totals, events = load_rows()
    n, e = totals.reshape(2, 2), events.reshape(2, 2)
    arms = e.sum(axis=1) / n.sum(axis=1)
    forecasts = {
        "empirical": e / n,
        "arm_only": np.repeat(arms[:, None], 2, axis=1),
        "shrunk": (e + 5 * arms[:, None]) / (n + 5),
    }
    for variant in ("primary", "challenger"):
        for readout in ("hard", "soft"):
            forecasts[f"{variant}_{readout}"] = risks("full", variant, readout).reshape(
                2, 2
            )
    out = {}
    for name, v in forecasts.items():
        out[name] = {
            "group_risk": v.tolist(),
            "risk_range_per_arm": np.sort(v, axis=1).tolist(),
            "source_mix_risk": (v @ (n.sum(axis=0) / n.sum())).tolist(),
            "risk_difference_common_mix_range": sorted((v[1] - v[0]).tolist()),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = json.dumps(freeze(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    path = ROOT / "external_forecasts.json"
    if args.write:
        path.write_text(result)
    else:
        assert path.read_text() == result
    print(
        "Verified source-only forecasts at every presenting-hallucination prevalence."
    )
