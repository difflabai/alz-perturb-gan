"""Recover the monthly English dementia risks from the preprint's native Figure 2A."""

import argparse
import csv
import io
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from wales import ROOT, centers, source

URL = "https://www.medrxiv.org/content/10.64898/2026.07.20.26358345v1.full.pdf"
SHA = "7a4a5f736a8fcbed549ed3ae0f43559cb00f9161cef7aee42ab8e8877ef5a91a"


def measure(image):
    a = np.array(image.convert("RGB")).astype(int)
    r, g, b = a.transpose(2, 0, 1)
    grey = (
        (r > 138) & (r < 226) & (b - r >= 5) & (b - r <= 22) & (g >= r) & (g - r < 12)
    )
    blue = (b - r > 46) & (r < 174) & (g - r > 21)
    # Calibrate the evenly spaced x coordinates from the thin interval stems.
    grid = np.arange(-96, 97)
    rough = np.linspace(126, 1013, len(grid))
    xs = []
    for x in rough:
        cols = np.arange(round(x) - 2, round(x) + 3)
        xs.append(cols[grey[60:915, cols].sum(axis=0).argmax()])
    slope, intercept = np.polyfit(grid, xs, 1)
    assert 4.5 < slope < 4.7 and abs(intercept - 569.5) < 1.0
    xt = intercept + slope * grid
    yt = centers((r[100:930, 99] < 248) & (r[100:930, 99] == g[100:930, 99])) + 100
    assert len(yt) == 5
    ymap = np.polyfit(yt, [25, 20, 15, 10, 5], 1)
    output = []
    for m, xf in zip(grid, xt, strict=True):
        x = round(xf)
        # Isolate marks in the data region, away from axes, legend and annotation.
        rough_y = np.interp(
            m,
            [-96, -72, -48, -24, 0, 24, 48, 72, 96],
            [105, 177, 264, 394, 519, 625, 750, 818, 875],
        )
        ya, yb = round(rough_y - 58), round(rough_y + 58)
        cols = np.arange(x - 2, x + 3)
        ys, counts = zip(
            *[
                (np.flatnonzero(grey[ya:yb, j]) + ya, grey[ya:yb, j].sum())
                for j in cols
            ],
            strict=True,
        )
        idx = int(np.argmax(counts))
        stem = ys[idx]
        # Fit the marker center from both ends of the plotted binomial interval.
        assert len(stem) >= 5, (m, len(stem))
        mid = (stem[0] + stem[-1]) / 2
        # Independent center from the blue disk, restricted to its immediate region.
        yy = np.arange(round(mid) - 8, round(mid) + 9)
        weights = blue[yy, x - 1 : x + 2].sum(axis=1)
        dot = float(np.average(yy, weights=weights)) if weights.sum() else mid
        output.append(
            (
                m,
                int(cols[idx]),
                float(mid),
                float(dot),
                float(np.polyval(ymap, mid)),
                float(np.polyval(ymap, dot)),
            )
        )
    return output


def extract(pdf, tmp):
    prefix = tmp / "figure"
    subprocess.run(
        ["pdfimages", "-f", "8", "-l", "8", "-png", str(pdf), str(prefix)], check=True
    )
    rows = measure(Image.open(str(prefix) + "-000.png"))
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "birth_month",
            "x_px",
            "interval_mid_y",
            "dot_y",
            "risk_percent",
            "dot_risk_percent",
        ]
    )
    w.writerows([[m, x, *[f"{v:.5f}" for v in z]] for m, x, *z in rows])
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        text = extract(source(URL, SHA, a.pdf or tmp / "england.pdf"), tmp)
    dest = ROOT / "england.csv"
    if a.write:
        dest.write_text(text)
    else:
        assert dest.read_text() == text
    print("Verified both readings of English monthly cohort risks")
