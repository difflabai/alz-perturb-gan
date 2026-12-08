"""Trace each colored segment at both resolutions and enumerate same-score joins."""

import argparse
from collections import Counter
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pandas as pd
from diet import extract, table
from PIL import Image


def segments(path):
    with Image.open(path) as im:
        img = np.asarray(im.convert("RGB"), dtype=int)
    scale = img.shape[1] / 1694
    r, g, b = img.transpose(2, 0, 1)
    masks = {
        "gray": (img.max(2) < 140) & ((img.max(2) - img.min(2)) < 36),
        "green": (g - r > 22) & (g - b > 25),
        "orange": (r - g > 40) & (g - b > 28),
    }
    found = []
    for visit, (left, right) in enumerate([(1055, 1304), (1304, 1552)]):
        xs = np.linspace(left, right, 75)[4:-4]
        fraction = (xs - left) / (right - left)
        for color, mask in masks.items():
            for start, end in product(range(12, 36), repeat=2):
                # Labeled 15, 20 and 25 ticks are at y=128, 238 and 347.
                ys = scale * (128 + (start + fraction * (end - start) - 15) * 21.9)
                width = max(1, round(2 * scale))
                ins = [
                    mask[
                        np.rint(ys).astype(int) + offset,
                        np.rint(xs * scale).astype(int),
                    ]
                    for offset in range(-width, width + 1)
                ]
                if np.logical_or.reduce(ins).mean() > 0.90:
                    found.append((visit, color, start, end))
    return found


def trajectories(cache, write):
    d = extract(cache)
    edges = segments(cache / "raw2-000.jpg")
    assert edges == segments(cache / "gr2.jpg")
    table(
        pd.DataFrame(edges, columns=["interval", "color", "from_score", "to_score"]),
        "segments.csv",
        write,
    )
    colors = {
        i: ("orange" if i == 5 else "green" if i in (8, 10, 14, 15) else "gray")
        for i in d.index
    }
    base = {}
    for i in d.index:
        matches = [
            (a, b)
            for visit, color, a, b in edges
            if visit == 0 and color == colors[i] and a - b == d.at[i, "gain"]
        ]
        assert len(matches) == 1
        base[i] = matches[0]
    assert len(base) == 10 and sum(e[0] == 0 for e in edges) == 10
    # Participant 01 is explicitly missing the washout visit in Table 1.
    blocks = []
    for color, score in sorted(
        {(colors[i], pair[1]) for i, pair in base.items() if i != 1}
    ):
        ids = [
            i
            for i, pair in base.items()
            if i != 1 and colors[i] == color and pair[1] == score
        ]
        ends = [
            b for visit, c, a, b in edges if visit == 1 and c == color and a == score
        ]
        assert len(ids) == len(ends)
        blocks.append(
            [dict(zip(ids, perm, strict=True)) for perm in permutations(ends)]
        )
    rows = []
    for link, choice in enumerate(product(*blocks), 1):
        last = {k: v for block in choice for k, v in block.items()}
        for i, (before, on) in base.items():
            rows.append([link, i, before, on, last.get(i, np.nan)])
    f = pd.DataFrame(
        rows, columns=["linkage", "subject", "baseline", "month3", "washout"]
    )
    assert f.linkage.nunique() == 2
    table(f, "trajectories.csv", write)
    out = []
    for link, h in f.groupby("linkage"):
        for cut in (3, 4, 5):
            early = (h.baseline - h.month3) >= cut
            retained = (h.baseline - h.washout) >= cut
            complete = h.washout.notna()
            counts = Counter(zip(early[complete], retained[complete], strict=True))
            out.append(
                [
                    link,
                    cut,
                    early.sum(),
                    (early & complete).sum(),
                    counts[True, True],
                    counts[False, True],
                    (early & ~complete).sum(),
                ]
            )
    table(
        pd.DataFrame(
            out,
            columns=[
                "linkage",
                "gain_cut",
                "on_diet_responders",
                "responders_with_washout",
                "retained_gain",
                "new_gain_off_diet",
                "responders_missing_washout",
            ],
        ),
        "persistence.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    trajectories(a.cache, a.write)
