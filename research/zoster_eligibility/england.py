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


def disk_centers(xs, rough, r, g, b):
    """Fit each visible blue disk while masking the red trend and overlapping neighbors."""
    signal = np.clip((b - r - 19) / 48, 0, 1)
    visible = ~((r - g > 12) & (r - b > 5))
    ys = rough.copy()
    for sweep in range(5):
        order = range(len(xs)) if sweep % 2 == 0 else reversed(range(len(xs)))
        for i in order:
            xf = xs[i]
            yc = round(rough[i])
            xx, yy = np.meshgrid(
                np.arange(round(xf) - 3, round(xf) + 4), np.arange(yc - 56, yc + 57)
            )
            neighbors = np.zeros(xx.shape)
            if sweep:
                for j in (i - 1, i + 1):
                    if 0 <= j < len(xs):
                        disk = np.clip(4.1 - np.hypot(xx - xs[j], yy - ys[j]), 0, 1)
                        neighbors = np.maximum(neighbors, disk)
            candidates = (
                np.arange(yc - 52, yc + 53, 0.25)
                if sweep == 0
                else np.arange(
                    max(yc - 52, ys[i] - 8), min(yc + 52, ys[i] + 8) + 0.125, 0.25
                )
            )
            shape = np.clip(
                4.1 - np.hypot(xx[None] - xf, yy[None] - candidates[:, None, None]),
                0,
                1,
            )
            errors = (
                visible[yy, xx] * (np.maximum(shape, neighbors) - signal[yy, xx]) ** 2
            ).sum(axis=(1, 2))
            ys[i] = np.median(candidates[errors <= errors.min() + 1e-8])
    return ys


def measure(image):
    a = np.array(image.convert("RGB")).astype(int)
    r, g, b = a.transpose(2, 0, 1)
    grey = (
        (r > 138) & (r < 226) & (b - r >= 5) & (b - r <= 22) & (g >= r) & (g - r < 12)
    )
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
    rough_curve = np.interp(
        grid,
        [-96, -72, -48, -24, 0, 24, 48, 72, 96],
        [105, 177, 264, 394, 519, 625, 750, 818, 875],
    )
    dots = disk_centers(xt, rough_curve, r, g, b)
    output = []
    for m, xf, rough_y, dot in zip(grid, xt, rough_curve, dots, strict=True):
        x = round(xf)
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
