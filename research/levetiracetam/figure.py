"""Recover paired integer score changes from the two sets of lines in LEV-AD Fig 2A."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image
from study import ROOT

SHA = "20ad4565666dd6deb4dd5505dcc0710d33ba734523854ed301465e6ddd505e01"


def lines(pixels, x0, x1, inset, cutoff):
    # Test the interior of each possible integer-to-integer segment. This
    # avoids endpoint markers, mean bars, and bounding boxes of the groups.
    x = np.arange(x0 + inset, x1 - inset)
    pairs = []
    dot = (47, 87, 99) if x0 == 227 else (214, 129, 25)
    for left in range(-20, 21):
        for right in range(-20, 21):
            if not all(
                np.array_equal(pixels[round(341.1 - 13.18 * k), col], dot)
                for k, col in ((left, x0), (right, x1))
            ):
                continue
            score = left + (right - left) * (x - x0) / (x1 - x0)
            y = np.rint(341.1 - 13.18 * score).astype(int)
            darkness = np.minimum.reduce(
                [pixels[y + d, x].max(axis=1) for d in (-1, 0, 1)]
            )
            if (darkness < cutoff).mean() >= 0.94:
                pairs.append((left, right))
    return pairs


def extract(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Use the publisher's 1923-by-690 PNG for Figure 2")
    rgb = np.asarray(Image.open(path).convert("RGB"))
    if rgb.shape != (690, 1923, 3) or not np.all(
        rgb[[77, 209, 341, 473], 420] == (220, 221, 222)
    ):
        raise ValueError("Figure scale changed")
    rng = np.random.default_rng(20261207)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["row", "epi", "fold", "placebo", "drug"])
    row = 0
    for group, (x0, x1, n) in enumerate([(227, 389, 13), (588, 750, 9)]):
        paired = lines(rgb, x0, x1, 31, 200)
        if len(paired) != n or paired != lines(rgb, x0, x1, 40, 155):
            raise ValueError("Ambiguous Stroop line recovery")
        # The lines are in placebo-then-drug score order. Shuffle each group
        # once before splitting, irrespective of direction or size of response.
        folds = np.empty(n, dtype=int)
        folds[rng.permutation(n)] = np.arange(n) % 4
        for (placebo, drug), fold in zip(paired, folds, strict=True):
            row += 1
            w.writerow([row, group, fold, placebo, drug])
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("png", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    recovered = extract(a.png)
    out = ROOT / "paired.csv"
    if a.write:
        out.write_text(recovered)
    elif out.read_text() != recovered:
        raise ValueError("Pair extraction differs")
