"""Read the calibrated published figure. Regenerate one numeric input at a time."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent


def trace(mask, times, design, segment):
    x0, x_end, axis_time = design["x_axis"]
    y_top, y_bottom, span = design["y_axis"]
    left = math.floor(x0)
    # An overlapping stroke is interpolated only from the available time window.
    right = math.ceil(x0 + (x_end - x0) * times[-1] / axis_time)
    y0, y1 = math.floor(y_top) - 3, math.ceil(y_bottom) + 3
    columns = np.arange(left, right + 1)
    y = np.full(len(columns), np.nan)
    for i, col in enumerate(columns):
        rows = np.flatnonzero(mask[y0:y1, col])
        if rows.size:
            y[i] = y0 + np.median(rows)
    known = np.isfinite(y)
    # Both randomized arms start at zero cumulative incidence.
    y[0] = y_bottom if design["incidence"] else y_top
    known[0] = True
    if known.sum() < 2:
        raise ValueError("Curve missing from calibrated region")
    x = x0 + (x_end - x0) * times / axis_time
    if design["weekly_steps"]:
        levels = []
        for t in times:
            week = int(t)
            col = round(x0 + (x_end - x0) * week / axis_time)
            if week == axis_time:
                rows = np.flatnonzero(mask[y0:y1, col + 1 : col + 4].any(axis=1))
                level = y0 + rows[-1] - 1
            else:
                # Read the plateau immediately after the event time; the control is dashed.
                rows, _ = np.where(mask[y0:y1, col + 3 : col + 35])
                if not rows.size:
                    raise ValueError(f"Missing weekly plateau at {week}")
                level = y0 + np.median(rows)
            levels.append(level)
        sampled = np.asarray(levels)
    else:
        sampled = np.interp(x, columns[known], y[known])
    if design["incidence"]:
        survival = 1 - span * (y_bottom - sampled) / (y_bottom - y_top)
    else:
        survival = 1 - span * (sampled - y_top) / (y_bottom - y_top)
    survival = np.minimum.accumulate(np.clip(survival, 0, 1))
    if segment == "early" and not design["weekly_steps"]:
        survival[0] = 1.0
    return survival


def color_masks(path):
    r, g, b = np.asarray(Image.open(path).convert("RGB"), dtype=int).transpose(2, 0, 1)
    return {
        "green": (g > r + 45) & (g > b + 18),
        "blue": (b > r + 50) & (b > g + 22),
        "teal": (b > r + 45) & (g > r + 32),
        "orange": (r > g + 40) & (g > b + 30),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("segment", choices=["early", "later"])
    args = parser.parse_args()
    design = json.loads((ROOT / "design.json").read_text())
    if hashlib.sha256(args.image.read_bytes()).hexdigest() != design["image_sha256"]:
        raise ValueError("Source image differs from the calibrated figure")
    masks = color_masks(args.image)
    grid = np.linspace(0, design["horizon"], 65)
    times = grid[:33] if args.segment == "early" else grid[33:]
    frame = pd.DataFrame({"time": times})
    for arm, color in design["colors"].items():
        frame[arm] = trace(masks[color], times, design, args.segment)
    if args.segment == "later":
        anchor = pd.read_csv(ROOT / "early_curve.csv").iloc[-1]
        for arm in design["colors"]:
            frame[arm] = np.minimum(frame[arm], anchor[arm])
    frame.to_csv(ROOT / f"{args.segment}_curve.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
