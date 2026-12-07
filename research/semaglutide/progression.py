"""Digitize completed assessment windows in the published CDR stage curves (S7)."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
BASE = "https://ars.els-cdn.com/content/image/1-s2.0-S0140673626004599-"
APPENDIX = "5807bd19e35e4130244949a1886c37a28f9dbe546700633e3922c75e60e382df"
WEEKS = [39, 65, 91, 117, 143]
ARMS = ["semaglutide", "placebo"]


def asset(name, digest, cache=None):
    if cache is None:
        response = requests.get(BASE + name, timeout=45)
        response.raise_for_status()
        data = response.content
    else:
        data = (Path(cache) / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed publisher asset: {name}")
    return data


def record(path, data, write):
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if write:
        path.write_text(text)
    elif path.read_text() != text:
        raise ValueError(f"Replay differs: {path.name}")


def read_curve(trial, cache=None):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        pdf = path / "appendix.pdf"
        pdf.write_bytes(asset("mmc1.pdf", APPENDIX, cache))
        subprocess.run(
            ["pdfimages", "-f", "37", "-l", "37", "-png", pdf, path / "s7"], check=True
        )
        image = np.asarray(Image.open(path / "s7-000.png").convert("RGB"), dtype=int)
    if image.shape != (1265, 1310, 3):
        raise ValueError("S7 calibration changed")
    # Tick centres (baseline and 100%) in the embedded figure's pixels.
    zero, top = (459, 40) if trial == "evoke" else (1079, 660)
    result = {arm: [] for arm in ARMS}
    overlaps = []
    for week in WEEKS:
        x = round(191 + week * (936 - 191) / 156)
        strip = image[top + 8 : zero - 8, x - 4 : x + 5]
        red, green, blue = strip.transpose(2, 0, 1)
        navy = np.all(strip == [35, 44, 89], axis=-1)
        grey = (red > blue + 5) & (red >= green) & (green > blue)
        y_navy = np.median(np.where(navy)[0])
        if not np.isfinite(y_navy):
            raise ValueError("Missing treatment trace")
        if grey.any():
            y_grey = np.median(np.where(grey)[0])
        else:
            y_grey = y_navy
            overlaps.append(week)
        for arm, y in zip(ARMS, [y_navy, y_grey], strict=True):
            result[arm].append(round((zero - (y + top + 8)) / (zero - top), 6))
    if any(np.any(np.diff(v) < 0) for v in result.values()):
        raise ValueError("Cumulative incidence fell")
    return {
        "trial": trial,
        "week": WEEKS,
        "risk": result,
        "grey_occluded_weeks": overlaps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=["evoke", "plus"])
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    record(ROOT / f"{args.trial}.json", read_curve(args.trial, args.cache), args.write)
