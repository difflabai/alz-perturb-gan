"""Recover earlier and later amyloid measurements on verified sample identities."""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / "paper_watch/drug_screen/amyloid/sample_results.csv"
sys.path.insert(0, str(ROOT.parent / "molecular_counterscreen"))
from extract import identity


def recover(out):
    if (
        hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        != "ead3df0fe6ce7c7ba8f8dc64145ae9455f115a7504885168230249e6fd8a4609"
    ):
        raise ValueError("Changed Kondo sample audit")
    raw = pd.read_csv(SOURCE).query("vehicle == False").dropna(subset=["parent"]).copy()
    raw[["point", "scaffold"]] = pd.DataFrame(
        [identity(s) for s in raw.parent], index=raw.index
    )
    raw = raw.dropna(subset=["point", "scaffold"])
    if (raw.groupby("point").scaffold.nunique() > 1).any():
        raise ValueError("Multiple scaffolds for one parent")
    groups = raw.groupby("point")
    coverage = groups[["ab42", "ratio", "survival"]].median()
    coverage["first_pass"] = (
        (coverage.ab42 <= 0.8) & (coverage.ratio <= 1) & (coverage.survival >= 0.9)
    )
    coverage["has_repeat"] = groups.retest_source_row.count() > 0
    confirmed = raw.dropna(subset=["retest_source_row", "retest_ab42", "retest_ratio"])
    if confirmed.retest_source_row.duplicated().any():
        raise ValueError("A secondary sample appears more than once")
    cols = ["ab42", "ratio", "survival", "retest_ab42", "retest_ratio"]
    groups = confirmed.groupby("point")
    result = groups[cols].median()
    result["name"] = groups.screen_name.min()
    result["scaffold"] = groups.scaffold.first()
    result["samples"] = groups.size()
    result["proxy"] = pd.concat(
        [0.8 - result.ab42, 1 - result.ratio, result.survival - 0.9], axis=1
    ).min(axis=1)
    result["target"] = pd.concat(
        [0.9 - result.retest_ab42, 1 - result.retest_ratio], axis=1
    ).min(axis=1)
    out.mkdir(parents=True, exist_ok=True)
    result.reset_index().to_csv(out / "pairs.csv", index=False, float_format="%.12g")
    coverage.reset_index().to_csv(
        out / "coverage.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    recover(p.parse_args().out)
