"""Read Welsh birth-cohort means from the native figure's grey circular markers."""

import argparse
import csv
import hashlib
import io
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent
URL = "https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41586-025-08800-x/MediaObjects/41586_2025_8800_Fig3_HTML.png"
SHA = "a4a17abffaaf61753ada6c2455fe8b0d9c709e5ede3c1c627df0df4bb78f05c7"
# Approximate marker locations on a 680 x 700 preview of the 1040 x 1071 panel.
# Exclude the clipped markers at the extreme left and right, outside the bandwidth.
MARKS = [
    (92, 96),
    (110, 190),
    (128, 184),
    (146, 212),
    (164, 233),
    (182, 180),
    (200, 278),
    (218, 249),
    (235, 272),
    (253, 291),
    (271, 281),
    (289, 299),
    (307, 341),
    (325, 352),
    (342, 331),
    (360, 330),
    (379, 411),
    (400, 449),
    (420, 431),
    (440, 428),
    (460, 438),
    (480, 434),
    (500, 459),
    (520, 493),
    (540, 493),
    (560, 510),
    (581, 537),
    (601, 550),
    (621, 543),
    (641, 594),
]


def source(url, sha, path):
    if not path.exists():
        request = Request(url, headers={"User-Agent": "research-reproduction/1.0"})
        with urlopen(request, timeout=45) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Different source file at {url}")
    return path


def centers(groups):
    xs = np.flatnonzero(groups)
    return np.array([x.mean() for x in np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)])


def recover(path):
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(float)
    g = rgb.mean(axis=2)
    # The axis ticks mark 52 weeks and four percentage points.
    xt = centers(g[992, 125:1000] < 150) + 125
    yt = centers(g[180:900, 110] < 156) + 180
    assert len(xt) == 7 and len(yt) == 3
    xmap = np.polyfit(xt, np.arange(-156, 157, 52), 1)
    ymap = np.polyfit(yt, [20, 16, 12], 1)
    angle = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    dx, dy = np.cos(angle), np.sin(angle)
    rows = []
    for px, py in MARKS:
        x0, y0 = px * 1040 / 680, py * 1071 / 700
        grid = np.arange(-3, 3.1, 0.25)
        xx, yy = np.meshgrid(x0 + grid, y0 + grid)
        x, y = xx.ravel()[:, None], yy.ravel()[:, None]
        ring = map_coordinates(g, [y + 6 * dy, x + 6 * dx], order=1)
        outer = map_coordinates(g, [y + 8.5 * dy, x + 8.5 * dx], order=1)
        criterion = np.minimum(outer - ring, 145).mean(axis=1)
        k = criterion.argmax()
        assert criterion[k] > 35
        cx, cy = float(x[k, 0]), float(y[k, 0])
        rows.append((cx, cy, float(np.polyval(xmap, cx)), float(np.polyval(ymap, cy))))
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["x_px", "y_px", "weeks", "risk_percent"])
    writer.writerows([[f"{v:.4f}" for v in row] for row in rows])
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        content = recover(source(URL, SHA, a.image or Path(tmp) / "fig3.png"))
    dest = ROOT / "wales.csv"
    if a.write:
        dest.write_text(content)
    else:
        assert content == dest.read_text()
    print("Verified Welsh cohort marker centers and both axes")
