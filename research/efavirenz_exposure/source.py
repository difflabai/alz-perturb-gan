"""Recover visibly distinct centers from Figure 1 of Decloedt et al."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGE_SHA = "a25deff851fcb2ee253bf77f3e842c501047294dbda5941fbb7c76351efc22ac"
PAGE = "https://oup.silverchair-cdn.com/article-minimal/5237774"
# Crop, measured marker radius, and two labelled tick positions (pixel, log10 value) per axis.
PANELS = {
    "a": (
        (315, 418, 1580, 1065),
        17.3,
        ((487.5, 2), (1586.5, 5)),
        ((944.5, 2), (373.5, 4)),
    ),
    "c": (
        (325, 1660, 1610, 2350),
        17.7,
        ((307, 2), (1629.5, 5)),
        ((2375.5, 0), (1497.5, 3)),
    ),
    "d": (
        (2128, 1720, 3420, 2150),
        17.5,
        ((2111, 3), (3451.5, 4.5)),
        ((2375, 0), (1477, 1.5)),
    ),
}


def record(name, data, write):
    path = ROOT / name
    if write:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    elif json.loads(path.read_text()) != data:
        raise ValueError(f"Replay differs in {name}")


def get_figure():
    import requests
    from bs4 import BeautifulSoup

    page = requests.get(PAGE, timeout=25)
    page.raise_for_status()
    soup = BeautifulSoup(page.content, "html.parser")
    slide = next(
        a["href"]
        for a in soup.select("a.download-slide")
        if "dky481f1.jpeg" in a["href"]
    )
    response = requests.get(
        slide.split("image=", 1)[1].split("&sec=", 1)[0], timeout=25
    )
    response.raise_for_status()
    return response.content


def scale(pixel, ticks):
    (a, lo), (b, hi) = ticks
    return lo + (pixel - a) * (hi - lo) / (b - a)


def centers(image, panel, threshold=0.20):
    import cv2
    from scipy.ndimage import maximum_filter

    (x1, y1, x2, y2), radius, xt, yt = PANELS[panel]
    mask = (image[y1:y2, x1:x2] < 100).astype(np.uint8)
    y, x = np.where(cv2.distanceTransform(mask, cv2.DIST_L2, 5) >= radius - 1.8)
    angle = np.arange(180) * 2 * np.pi / 180

    def ring(r):
        xx = np.clip(
            x[:, None] + np.rint(r * np.cos(angle)).astype(int), 0, mask.shape[1] - 1
        )
        yy = np.clip(
            y[:, None] + np.rint(r * np.sin(angle)).astype(int), 0, mask.shape[0] - 1
        )
        return mask[yy, xx]

    # Seek circles with visible boundary on at least 20% of the circumference.
    support = np.zeros(mask.shape, np.float32)
    support[y, x] = (ring(radius - 1) * (1 - ring(radius + 1))).mean(axis=1)
    cy, cx = np.where(
        (support >= threshold) & (support == maximum_filter(support, size=13))
    )
    found = []
    for col, row in sorted(
        zip(cx, cy, strict=True), key=lambda p: -support[p[1], p[0]]
    ):
        if all(np.hypot(col - u, row - v) >= 10 for u, v in found):
            found.append((col, row))
    rows = [
        {
            "mark": f"{panel}-{x1 + int(u)}-{y1 + int(v)}",
            "x": float(scale(x1 + u, xt)),
            "y": float(scale(y1 + v, yt)),
            "support": float(support[v, u]),
        }
        for u, v in found
    ]
    rows.sort(key=lambda r: hashlib.sha256(r["mark"].encode()).digest())
    for i, r in enumerate(rows):
        r["fold"] = i % 5
    return rows


def extract(image_bytes):
    import cv2

    if hashlib.sha256(image_bytes).hexdigest() != IMAGE_SHA:
        raise ValueError("Wrong figure edition")
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    return {p: centers(image, p) for p in PANELS}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    record(
        "points.json",
        extract(a.image.read_bytes() if a.image else get_figure()),
        a.write,
    )
