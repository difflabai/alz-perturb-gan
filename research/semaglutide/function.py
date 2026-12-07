"""Extract late function from publisher Figure 3 and the cited CTAD slide 23."""

import argparse
import hashlib
import io
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from progression import ARMS, ROOT, asset, record

SLIDE = (
    "https://sciencehub.novonordisk.com/content/dam/sciencehub/global/en/"
    "congresses-and-scientific-publications/congresses/ctad2025/johannsen1/"
    "sliders/Symposium_4_Cummings_Jeffrey_V2_OH.pdf"
)
FIGURE_HASH = "65ebc9d30823b34bbc9af0476f89b8d7d76b5632ec3a39ccb9ed8fc7f20b51cd"
SLIDE_HASH = "f8e9a2a7a670b10eca6169e9f0a73f5d96556fc98611b20da0aa0c56a3efe8b0"
RANDOMIZED = {"evoke": [928, 927], "plus": [976, 977]}
# Figure 3, rows below each panel, for the two extension visits.
LANCET_N = {"evoke": [[419, 470], [227, 248]], "plus": [[398, 428], [208, 213]]}


def point(n, mean, se):
    return {"n": int(n), "mean": round(float(mean), 6), "se": round(float(se), 6)}


def lancet(cache):
    image = np.asarray(
        Image.open(io.BytesIO(asset("gr3_lrg.jpg", FIGURE_HASH, cache))), dtype=int
    )
    if image.shape != (1851, 1961, 3):
        raise ValueError("Unexpected Figure 3 dimensions")
    red, green, blue = image.transpose(2, 0, 1)
    masks = [
        (blue - red > 75) & (blue - green > 35),
        (red - blue > 65) & (red - green > 80),
    ]
    result = {}
    # The two tick positions are 0 and −12 ADL points. Isolate each late whisker.
    for trial, zero, bottom, ymin in [
        ("evoke", 60.5, 704.5, 400),
        ("plus", 1027, 1672, 1260),
    ]:
        result[trial] = {}
        scale = (bottom - zero) / 12
        for visit, (week, x) in enumerate([(130, 1254), (156, 1441)]):
            items = {}
            for arm, mask, n in zip(ARMS, masks, LANCET_N[trial][visit], strict=True):
                widths = mask[ymin : int(bottom), x - 11 : x + 12].sum(axis=1)
                rows = np.flatnonzero(widths >= 9) + ymin
                groups = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
                if len(groups) < 3:
                    raise ValueError("Missing whisker or marker")
                top, low = [np.mean(g) for g in (groups[0], groups[-1])]
                items[arm] = point(
                    n, (zero - (top + low) / 2) / scale, (low - top) / (2 * scale)
                )
            result[trial][str(week)] = items
    return result


def ctad(cache):
    if cache:
        data = (cache / "ctad.pdf").read_bytes()
    else:
        response = requests.get(SLIDE, timeout=45)
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != SLIDE_HASH:
        raise ValueError("Changed conference slide deck")
    with tempfile.TemporaryDirectory() as directory:
        pdf = Path(directory) / "slides.pdf"
        pdf.write_bytes(data)
        svg = pdf.with_suffix(".svg")
        subprocess.run(
            ["pdftocairo", "-f", "23", "-l", "23", "-svg", pdf, svg], check=True
        )
        paths = ET.parse(svg).findall(".//{http://www.w3.org/2000/svg}path")
        text = subprocess.check_output(
            ["pdftotext", "-layout", "-f", "23", "-l", "23", pdf, "-"], text=True
        )
    counts = {}
    for arm, label in zip(ARMS, ["Oral semaglutide", "Placebo"], strict=True):
        line = next(
            line
            for line in text.splitlines()
            if line.strip().startswith(label) and line.count(label) == 2
        )
        nums = [int(n) for n in re.findall(r"\b\d+\b", line)]
        if len(nums) != 16:
            raise ValueError("Missing trial counts on slide")
        counts[arm] = [nums[5:7], nums[13:15]]
    result = {}
    # Vector error bars in PDF coordinates (bottom-up). Use each panel's own
    # horizontal ticks at 0 and −10: their axes have different scales.
    for i, (trial, zero, lower, xs) in enumerate(
        [
            ("evoke", 269.261719, 204.351562, [243.67, 271.89]),
            ("plus", 275.058594, 201.539062, [580.87, 608.69]),
        ]
    ):
        scale = (zero - lower) / 10
        result[trial] = {}
        for visit, (week, x) in enumerate(zip(["130", "156"], xs, strict=True)):
            items = {}
            for elem in paths:
                color = elem.get("stroke", "")
                if "9.799" in color:
                    arm = "semaglutide"
                elif "76.098" in color:
                    arm = "placebo"
                else:
                    continue
                nums = list(
                    map(float, re.findall(r"-?\d+(?:\.\d+)?", elem.get("d", "")))
                )
                if len(nums) != 4 or max(abs(nums[0] - x), abs(nums[2] - x)) > 0.25:
                    continue
                y1, y2 = nums[1::2]
                if abs(y1 - y2) < 1:
                    continue
                if arm in items:
                    raise ValueError("Ambiguous vector whisker")
                items[arm] = point(
                    counts[arm][i][visit],
                    ((y1 + y2) / 2 - zero) / scale,
                    abs(y2 - y1) / (2 * scale),
                )
            if set(items) != set(ARMS):
                raise ValueError("Missing vector whisker")
            result[trial][week] = items
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    record(
        ROOT / "function.json",
        {"lancet": lancet(a.cache), "ctad": ctad(a.cache)},
        a.write,
    )
