"""Recalculate one published Tissue-JEPA comparison from its confusion counts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from verify import close, require

REVISION = "b268442da6329ea046732f1ae0cbd462bcaf6861"
ORIGIN = (
    f"https://raw.githubusercontent.com/WeiminWu2000/Tissue-JEPA/{REVISION}/evidence/"
)
DIGEST = {
    "scores.csv": "d58437117242a5f836b1e7045b6dc5fcae0813d99c5682ac6b18ce22a8909132",
    "scores.json": "44e6295a2266fbe1959f8bbb29e0ae74b3e5b94200d4aef5b5f08146a060c266",
}
SEEDS = (17, 42, 73)


def read(root, key):
    p = root / key
    if not p.exists():
        with urlopen(ORIGIN + key, timeout=40) as f:
            raw = f.read()
    else:
        raw = p.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST[key], "Unexpected source digest")
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    return raw.decode()


def f1(cm):
    require(
        len(cm) == 7
        and all(
            len(r) == 7 and all(isinstance(n, int) and n >= 0 for n in r) for r in cm
        ),
        "Invalid confusion table",
    )
    return [2 * row[i] / (sum(row) + sum(v[i] for v in cm)) for i, row in enumerate(cm)]


def run(cache, out):
    table = json.loads(read(cache, "scores.json"))
    printed = {
        r["model"]: r
        for r in csv.DictReader(io.StringIO(read(cache, "scores.csv")))
        if r["section"] == "pooled"
    }
    rows = table["pooled"]["metrics"]
    keys = ["fixed", *[str(s) + k for s in SEEDS for k in "BSC"]]
    results = {}
    for k in keys:
        row = rows[k]
        matrix = row["confusion"]
        totals = [sum(r) for r in matrix]
        require(
            sum(totals) == int(printed[k]["n"]) == 3110
            and totals == row["support"] == rows["fixed"]["support"],
            "Class supports",
        )
        for i, counts in enumerate(matrix):
            for j, v in enumerate(counts):
                sections = sum(
                    d["metrics"][k]["confusion"][i][j]
                    for name, d in table.items()
                    if name != "pooled"
                )
                require(sections == v, "Inconsistent section counts")
        score = f1(matrix)
        for x, y in zip(score, row["f1"], strict=True):
            close(x, y, "Class F1")
        close(mean(score), row["macro"], "Macro F1")
        results[k] = 100 * mean(score)
        require(
            abs(results[k] - float(printed[k]["macro_f1_percent"])) < 5.1e-7,
            "CSV disagreement",
        )
    b, s, c = [mean(results[str(seed) + k] for seed in SEEDS) for k in "BSC"]
    for k, v in zip("BSC", (b, s, c), strict=True):
        close(v, 100 * table["pooled"]["means"][k], "Seed average")
    values = {
        "revision": REVISION,
        "source_sha256": DIGEST,
        "sections": len(table) - 1,
        "centers": 3110,
        "pooled_macro_f1_pct": results,
        "paired_minus_supervised_pp": c - b,
        "shuffled_minus_supervised_pp": s - b,
        "paired_minus_shuffled_pp": c - s,
        "shuffled_share_of_gain": (s - b) / (c - b),
        "positive_pairing_differences": sum(
            results[f"{i}C"] > results[f"{i}S"] for i in SEEDS
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(values, indent=2, allow_nan=False) + "\n"
    out.write_text(payload)
    print(payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.cache, args.out)
