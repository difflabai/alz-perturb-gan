"""Read relapse plateaus in FDA Figure 5 and bound 24-week relapse-free time."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from data import ROOT, record
from PIL import Image

LABEL_SHA = "89eaffb41bcc699c760b34a6e16611c591bb53ad9982e71dcc77ca327f539ffa"


def bands(image, active):
    # Original embedded raster. The 0–28 week ticks are at x=207 and
    # x=1620. The 0–40% relapse ticks are at y=745 and y=28.
    plot = image[177:742, 210:1450]
    ink = (plot < 50) if active else ((plot >= 125) & (plot <= 179))
    three_high = ink[:-2] & ink[1:-1] & ink[2:]
    horizontal = np.lib.stride_tricks.sliding_window_view(three_high, 7, axis=1).all(
        axis=-1
    )
    rows = np.flatnonzero(horizontal.sum(axis=1) > 6)
    xs, risk = [207], [0.0]
    for run in np.split(rows, np.where(np.diff(rows) > 1)[0] + 1):
        cols = np.flatnonzero(horizontal[run].any(axis=0)) + 213
        y = 178 + float(np.median(run))
        xs.extend(cols.tolist())
        risk.extend([0.40 * (745 - y) / (745 - 28)] * len(cols))
    order = np.argsort(xs)
    xs, risk = np.asarray(xs)[order], np.asarray(risk)[order]
    if np.any(np.diff(risk) < -0.001):
        raise ValueError("Relapse readings decrease or pick up the figure legend")
    # The curve is monotone. Missing dash segments and changes between
    # plateaus lie between their neighbors. Allow 2 pixels of vertical error.
    t = np.linspace(0, 24, 2401)
    x = 207 + t * (1620 - 207) / 28
    left = np.searchsorted(xs, x - 1, side="right") - 1
    right = np.searchsorted(xs, x + 1, side="left")
    tol = 0.40 * 2 / (745 - 28)
    lo = np.maximum(0.0, risk[np.maximum(0, left)] - tol)
    hi = np.minimum(1.0, risk[right] + tol)
    lo[0] = hi[0] = 0.0
    # Monotone left and right Riemann sums bound the area under incidence.
    dt = t[1] - t[0]
    free = [24 - float(hi[1:].sum() * dt), 24 - float(lo[:-1].sum() * dt)]
    return {
        "relapse_at_24_weeks": [float(lo[-1]), float(hi[-1])],
        "restricted_mean_weeks_relapse_free": free,
    }


def read_label(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != LABEL_SHA:
        raise ValueError("Unexpected October 2026 FDA label bytes")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["pdfimages", "-f", "32", "-l", "32", "-png", str(pdf), f"{tmp}/curve"],
            check=True,
        )
        image = np.asarray(Image.open(Path(tmp) / "curve-000.png").convert("L"))
    if image.shape != (1100, 1649):
        raise ValueError("Unexpected FDA figure geometry")
    drug, placebo = bands(image, True), bands(image, False)
    a, b = (
        drug["restricted_mean_weeks_relapse_free"],
        placebo["restricted_mean_weeks_relapse_free"],
    )
    return {
        "continue": drug,
        "switch": placebo,
        "extra_relapse_free_weeks_through_24": [a[0] - b[1], a[1] - b[0]],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fdalabel", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    record(ROOT / "withdrawal.json", read_label(a.fdalabel), a.write)
