"""Check whether paired configuration changes produced different learned tensors."""

import argparse
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent


def compare(folders):
    rows = []
    for folder in folders:
        for seed in (22, 251):
            models = [
                torch.load(
                    folder / f"{name}-{seed}.pt", map_location="cpu", weights_only=True
                )
                for name in ("primary", "challenger")
            ]
            deltas = {}
            for module in ("generator", "critic", "prior"):
                left, right = (model[module] for model in models)
                if left.keys() != right.keys():
                    raise ValueError("Different checkpoint tensor layout")
                deltas[module] = max(
                    (value - right[key]).abs().max().item()
                    for key, value in left.items()
                    if torch.is_tensor(value)
                )
            rows.append(
                dict(
                    group=folder.relative_to(ROOT.parent).as_posix(),
                    seed=seed,
                    identical_tensors=all(v == 0 for v in deltas.values()),
                    **deltas,
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Summarize all registered treatment fits"
    )
    args = parser.parse_args()
    if args.all:
        groups = (ROOT.parent / "fit_groups.txt").read_text().splitlines()
        pairs = compare([ROOT.parent / group for group in groups])
        print(
            f"{pairs.identical_tensors.sum()} of {len(pairs)} matched-seed pairs have identical tensors"
        )
    else:
        pairs = compare([ROOT / "fits" / f"fold-{fold}" for fold in (0, 1)])
        pairs.to_csv(ROOT / "fit_comparison.csv", index=False, float_format="%.12g")
