"""Read the two trial figures and integrate each trial's own primary endpoint."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from data import ARMS, ROOT, record
from PIL import Image

GEM_PDF = "64102ef13e8eceb302cbd201a8bd0c03cc7fd13f6d98761414232477e0871d42"
GUIDAGE_JPEG = "781d3e90e18d711bea7435f1d597c7f163b05f01fae304850a973f6150385259"
DAYS_PER_MONTH = 365.25 / 12


def summarize(month, lines):
    out = {}
    for h in (48, 60):
        grid = np.r_[month[month < h], h]
        values = {
            arm: np.stack([np.interp(grid, month, v) for v in lines[arm]])
            for arm in ARMS
        }
        areas = {
            arm: np.trapz(1 - v, grid, axis=1) * DAYS_PER_MONTH
            for arm, v in values.items()
        }
        p, g = areas["placebo"], areas["ginkgo"]
        out[str(h)] = {
            "diagnosis_free_days": {arm: row[1] for arm, row in areas.items()},
            "drug_minus_placebo_days": [g[2] - p[0], g[1] - p[1], g[0] - p[2]],
            "cumulative_risk": {arm: list(v[:, -1]) for arm, v in values.items()},
        }
    return out


def guidage(jpg):
    with Image.open(jpg) as im:
        if im.size != (2684, 1793):
            raise ValueError("Unexpected GuidAge figure dimensions")
        red, green, blue = np.asarray(im.convert("RGB")).astype(int).transpose(2, 0, 1)
    colors = {
        "ginkgo": (red > green + 55) & (red > blue + 18),
        "placebo": (blue > red + 48) & (green > red + 40),
    }
    # Pixel centers of x ticks 0/60 months and of y ticks 0/0.20 risk.
    x0, x60, y0, y20 = 554, 2582, 1402, 33
    x = np.arange(x0, x60 + 1)
    scale = 0.2 / (y0 - y20)
    lines = {}
    for arm, mask in colors.items():
        # Ignore the legend. Include the x-origin and a margin beyond 60 for bounds.
        xs = [x0]
        lo = [0.0]
        center = [0.0]
        hi = [0.0]
        for xx in range(x0 + 1, x60 + 6):
            yy = np.flatnonzero(mask[380 : y0 + 5, xx]) + 380
            if len(yy):
                xs.append(xx)
                lo.append(max(0, (y0 - max(yy) - 3) * scale))
                hi.append(max(0, (y0 - min(yy) + 3) * scale))
                center.append(max(0, (y0 - np.median(yy)) * scale))
        xs = np.array(xs)
        if np.diff(xs).max() > 25:
            raise ValueError("Large gap in visible curve")
        # Bound a hidden segment by neighboring visible steps. Allow ±2 px horizontally.
        before = np.clip(np.searchsorted(xs, x - 2, side="right") - 1, 0, len(xs) - 1)
        after = np.clip(np.searchsorted(xs, x + 2), 0, len(xs) - 1)
        central = np.interp(x, xs, center)
        lines[arm] = np.stack(
            [
                np.minimum(np.array(lo)[before], central),
                central,
                np.maximum(np.array(hi)[after], central),
            ]
        )
    return summarize(60 * (x - x0) / (x60 - x0), lines)


def step_risk(month, risk, times):
    index = np.clip(np.searchsorted(month, times, side="right") - 1, 0, len(risk) - 1)
    return risk[index]


def gem(pdf):
    with TemporaryDirectory() as tmp:
        svg = Path(tmp) / "page.svg"
        subprocess.run(
            ["pdftocairo", "-f", "7", "-l", "7", "-svg", str(pdf), str(svg)], check=True
        )
        paths = ET.parse(svg).findall(".//{*}path")
    # Figure 3: the legend uses the thicker 0.8-point stroke for ginkgo, 0.25 for placebo.
    lines = {}
    for arm, width in (("placebo", "0.25"), ("ginkgo", "0.8")):
        vertices = []
        for path in paths:
            d = path.get("d", "")
            if (
                path.get("stroke-width") != width
                or "M " not in d
                or any(c in d for c in "CZ")
            ):
                continue
            pts = np.array(re.findall(r"[ML]\s+([-\d.]+)\s+([-\d.]+)", d), float)
            if not vertices:
                if len(pts) < 10 or not np.allclose(
                    pts[0], [93.453125, 181.203125], atol=0.001
                ):
                    continue
            elif not np.allclose(vertices[-1], pts[0], atol=0.001):
                continue
            vertices.extend(pts)
        v = np.array(vertices)
        if (
            v.shape[0] < 400
            or abs(v[-1, 0] - 372.035156) > 0.01
            or np.min(np.diff(v[:, 0])) < -0.01
        ):
            raise ValueError("Incomplete GEM vector curve")
        month = (v[:, 0] - 93.453125) * 84 / (372.035156 - 93.453125)
        risk = (v[:, 1] - 181.203125) * 0.25 / (344.429688 - 181.1875)
        # Sample the right-continuous steps on a 0.001-month grid. At plot resolution
        # ±0.4 point in y covers half the wider line and ±0.4 in x covers the tick.
        grid = np.linspace(0, 60, 60001)
        dt = 0.4 * 84 / (372.035156 - 93.453125)
        dr = 0.4 * 0.25 / (344.429688 - 181.1875)
        lines[arm] = np.stack(
            [
                np.maximum(0, step_risk(month, risk, grid - dt) - dr),
                step_risk(month, risk, grid),
                step_risk(month, risk, grid + dt) + dr,
            ]
        )
    return summarize(grid, lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_dir", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    results = {}
    for trial, fn, name, digest in [
        ("gem", gem, "gem.pdf", GEM_PDF),
        ("guidage", guidage, "guid-gr2l.jpg", GUIDAGE_JPEG),
    ]:
        path = a.source_dir / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected source hash")
        results[trial] = {"source_sha256": digest, "months": fn(path)}
    record(ROOT / "curves.json", results, a.write)
