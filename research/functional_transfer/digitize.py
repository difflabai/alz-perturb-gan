"""Read published vector marker centers in Bassil et al. Figure 5 (PyMuPDF)."""

import argparse
import csv
import hashlib
from pathlib import Path

import pymupdf

# panel, compound, left/right major log ticks, zero ordinate, log10 at left, decades
PANELS = [
    ("e", "DLKi", 78.188, 145.685, 229.791, -2, 4),
    ("f", "Indirubin-3'-monoxime", 221.896, 289.393, 230.947, -2, 4),
    ("g", "Saracatinib", 367.501, 434.997, 228.329, -2, 4),
    ("l", "VX-680", 80.181, 161.544, 540.348, -3, 5),
    ("m", "GNE-495", 229.316, 296.811, 535.999, -2, 4),
    ("n", "PF06260933", 80.180, 161.543, 635.181, -3, 5),
    ("o", "JNK-IN-8", 228.094, 295.590, 634.139, -2, 4),
]
COLORS = {
    (0, 0, 1): "map2",
    (0, 0.753, 0): "synapsin",
    (1, 0, 0): "cell_marker",
    (0.678, 0.027, 0.890): "nfl",
}
SOURCE_HASH = "ec963bf04b8b8d3834ebce75ed65ce89e09e6f59d18d1d851bd30e5af9e8f4e1"


def digitize(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("source differs from the published PDF used for calibration")
    with pymupdf.open(pdf) as doc:
        paths = doc[8].get_drawings()
    for panel, name, left, right, zero, low, decades in PANELS:
        points = {}
        for path in paths:
            rect = path["rect"]
            color = tuple(round(c, 3) for c in (path.get("fill") or ()))
            x, y = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
            if not (
                color in COLORS
                and left < x < right
                and zero - 63 < y < zero + 1
                and 1.20 < rect.width < 1.27
                and 1.20 < rect.height < 1.27
            ):
                continue
            # Different marker shapes at a shared nominal dose vary by <0.01 point.
            key = next((k for k in points if abs(x - k) < 0.03), x)
            points.setdefault(key, {})[COLORS[color]] = y
        for index, (x, values) in enumerate(sorted(points.items()), start=1):
            if not {"map2", "synapsin"}.issubset(values):
                continue
            row = dict(
                compound=name,
                point=f"{panel}{index}",
                panel=panel,
                role="development" if panel in "efg" else "reserved",
                dose_uM=round(10 ** (low + (x - left) / (right - left) * decades), 4),
                x_pt=round(x, 4),
                zero_pt=zero,
            )
            for label in COLORS.values():
                y = values.get(label)
                row[f"{label}_y_pt"] = round(y, 4) if y is not None else ""
                row[label] = (
                    round((zero - y) * 100 / 61.638, 3) if y is not None else ""
                )
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_pdf", type=Path)
    args = parser.parse_args()
    rows = list(digitize(args.source_pdf))
    with Path(__file__).with_name("markers.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
