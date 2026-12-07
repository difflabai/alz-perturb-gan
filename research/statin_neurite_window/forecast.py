"""Make source-only potency predictions for each whole-compound holdout."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def distributions(fold, test):
    all_rows = rows("development.csv")
    train = [r for r in all_rows if int(r["fold"]) != fold]
    data = np.genfromtxt(
        ROOT / "development.csv",
        delimiter=",",
        names=True,
        usecols=("z_a", "ec50", "id", "fold"),
    )
    data = data[data["fold"] != fold]
    cutoff = np.median(data["z_a"])
    x = np.array([float(r["z_a"]) for r in train])
    y = np.log10([float(r["ec50"]) for r in train])
    assert np.array_equal(x, data["z_a"])
    coefficient, intercept = np.polyfit(x, y, 1)
    residuals = y - (coefficient * x + intercept)
    ref = {}
    for var in ("primary", "challenger"):
        arr = []
        for seed in (22, 251):
            with np.load(ROOT / "weights" / f"fold{fold}-{var}-{seed}.npz") as w:
                assert w["train_sha256"] == hashlib.sha256(data.tobytes()).hexdigest()
                assert list(w["training_markers"]) == list(data["id"])
                assert w["cutoff"] == cutoff
                arr.append(w["draws"].astype(float) * w["sd"] + w["mean"])
        ref[var] = np.concatenate(arr, axis=1)
    answer = {}
    for r in test:
        z = float(r["z_a"])
        group = int(z > cutoff)
        samples = {
            "pooled": y,
            "group": y[(x > cutoff) == group],
            "linear": (coefficient * z + intercept) + residuals,
            **{k: v[group] for k, v in ref.items()},
        }
        answer[r["name"]] = {
            "z_a": z,
            "bin": group,
            "methods": {
                k: {
                    "mean_log10": float(np.mean(v)),
                    "median_log10": float(np.median(v)),
                    "p_le_1uM": float(np.mean(v <= 0)),
                }
                for k, v in samples.items()
            },
        }
    return {"cutoff": float(cutoff), "n_training": len(train), "predictions": answer}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    obj = distributions(-1, rows("holdout_inputs.csv"))
    s = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path = ROOT / "forecasts.json"
    if args.write:
        path.write_text(s)
    else:
        assert path.read_text() == s
    print("Verified nonstatin-trained forecasts for seven held-out statins.")
