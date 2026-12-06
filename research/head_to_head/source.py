"""Build source-only training contrasts from both original placebo trial partitions."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


def prepare():
    parent = ROOT.parent / "patient_outcomes"
    fields = ["study", "condition", "arm", "effect", "se"]
    partitions = [
        pd.read_csv(parent / name)[fields]
        for name in ("development.csv", "reserved.csv")
    ]
    if set(partitions[0].study) & set(partitions[1].study):
        raise ValueError("A source study appears in both partitions")
    source = pd.concat(partitions, ignore_index=True).sort_values(
        ["study", "condition", "arm"]
    )
    if source[fields].isna().any().any() or (source.se <= 0).any():
        raise ValueError("Missing source contrast or invalid standard error")
    source.to_csv(ROOT / "development.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    prepare()
